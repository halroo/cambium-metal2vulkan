use super::{
    update_offset, BindingStride, DrawBinding, DrawPlace, FieldValue, OffsetLayout, OffsetUse,
    FRAGMENT, VERTEX,
};
use crate::hazard::Access;

#[test]
fn indexes_offset_uses_by_stage_and_slot() {
    let layout = OffsetLayout::new(
        &[
            (
                DrawPlace::Push(4),
                FRAGMENT,
                FieldValue::BufferAddress { slot: 3, mask: 15 },
            ),
            (DrawPlace::Push(12), VERTEX, FieldValue::BufferBounds(3)),
            (DrawPlace::Push(20), FRAGMENT, FieldValue::BufferBounds(3)),
            (DrawPlace::Push(28), VERTEX, FieldValue::Word(42)),
        ],
        &[(7, 4), (1, 3)].map(|(binding, index)| DrawBinding {
            binding,
            index,
            stride: BindingStride::Static(16),
        }),
        &[(FRAGMENT, 3, Access::Read), (VERTEX, 4, Access::Write)],
    );
    assert!(matches!(layout.uses(VERTEX, 4), [OffsetUse::Vertex(0)]));
    let vertex = layout.uses(VERTEX, 3);
    assert_eq!(vertex.len(), 2);
    assert!(vertex
        .iter()
        .any(|used| matches!(used, OffsetUse::Vertex(1))));
    assert!(vertex
        .iter()
        .any(|used| matches!(used, OffsetUse::Bounds(12))));
    let fragment = layout.uses(FRAGMENT, 3);
    assert_eq!(fragment.len(), 2);
    assert!(fragment
        .iter()
        .any(|used| matches!(used, OffsetUse::Address { at: 4, mask: 15 })));
    assert!(fragment
        .iter()
        .any(|used| matches!(used, OffsetUse::Bounds(20))));
    assert!(layout.uses(FRAGMENT, 4).is_empty());
    assert!(!layout.writes([0, 1 << 4, 0, 0]));
    assert!(layout.writes([1 << 4, 0, 0, 0]));

    let mut offset = 0;
    let mut dirty = 0;
    update_offset(&mut offset, 0, &mut dirty, 3);
    assert_eq!(dirty, 0);
    update_offset(&mut offset, 16, &mut dirty, 3);
    update_offset(&mut offset, 32, &mut dirty, 3);
    assert_eq!(dirty, 1 << 3);
    assert_eq!(offset, 32);
}

#[cfg(any(m2v_gpu, m2v_cpu_icd))]
mod on_device {
    use super::super::{fill_push, RenderCommandEncoder, FRAGMENT};
    use crate::buffer::BufferObject;
    use crate::tests::command::on_device::each_device_in_both_forms;
    use crate::tests::draw::on_device::{
        descriptor, examples, library, pass, run, state, target, Buffers,
    };
    use crate::tests::labels::Label;
    use crate::{
        Buffer, BufferLayout, CommandBuffer, ComputePipelineDescriptor, Device, DispatchType,
        Error, IndexBuffer, IndexClass, MemoryClass, Refusal, TextureDescriptor, TexturePlace,
    };
    use metal2vulkan::library::{FunctionConstantValue, FunctionConstantValues, Library};
    use metal2vulkan::metal::{
        DataType, IndexType, PixelFormat, PrimitiveType, TextureType, TextureUsage, VertexFormat,
    };
    use metal2vulkan::pipeline::{
        FunctionDescriptor, StageSource, VertexAttributeDescriptor, VertexBufferLayoutDescriptor,
        VertexDescriptor,
    };
    use metal2vulkan_devtools::engine_dir;

    fn draw(encoder: &mut RenderCommandEncoder, count: u32) -> Result<(), Error> {
        encoder.draw_primitives(PrimitiveType::Triangle, 0, count, 1, 0)
    }

    fn compare_full_push(encoder: &RenderCommandEncoder) {
        let Some(state) = &encoder.pipeline else {
            unreachable!("a drawn pipeline");
        };
        let mut full = Vec::new();
        fill_push(
            (
                &mut full,
                &mut [Vec::new(), Vec::new(), Vec::new(), Vec::new()],
            ),
            (&encoder.tables, encoder.facts.nil, [0; 3]),
            [
                encoder.alpha_test,
                encoder.viewport_count as u32,
                (encoder.viewports[0].znear as f32).to_bits(),
                ((encoder.viewports[0].zfar - encoder.viewports[0].znear) as f32).to_bits(),
            ],
            (
                &encoder.moved,
                &encoder.shadow_slots,
                &encoder.in_place,
                &encoder.pass,
            ),
            state,
        );
        assert_eq!(encoder.push, full);
    }

    fn changed_words(before: &[u8], after: &[u8]) -> std::ops::Range<usize> {
        let mut bytes = before.iter().zip(after);
        let first = bytes.clone().position(|(old, new)| old != new).unwrap();
        let last = bytes.rposition(|(old, new)| old != new).unwrap();
        first / 4 * 4..(last + 1).next_multiple_of(4)
    }

    fn dispatch(
        device: &Device,
        commands: &CommandBuffer,
        library: &Library,
        data: &Buffer,
        output: &Buffer,
    ) -> Result<(), Box<dyn std::error::Error>> {
        let function = library.function("scale_and_offset")?;
        let desc = ComputePipelineDescriptor::new(StageSource::Function(FunctionDescriptor::new(
            function,
        )));
        let pipeline =
            device.new_compute_pipeline_state(&desc, crate::tests::no_constexpr_samplers)?;
        let mut encoder = commands.compute_command_encoder(DispatchType::Serial)?;
        encoder.set_compute_pipeline_state(&pipeline)?;
        encoder.set_buffer(Some(data), 0, 0)?;
        encoder.set_buffer(Some(output), 0, 1)?;
        encoder.set_buffer(Some(data), 16, 2)?;
        encoder.dispatch_threadgroups([1, 1, 1], [1, 1, 1])?;
        encoder.end_encoding();
        Ok(())
    }

    #[test]
    fn a_draw_word_restores_the_address_across_indirect_and_instanced_draws() {
        use crate::tests::draw::on_device::{floats, read};
        use metal2vulkan::pipeline::{ColorAttachmentDescriptor, RenderPipelineDescriptor};
        let Some(rect) = library(&engine_dir().join("tob_renders.ll")) else {
            return;
        };
        each_device_in_both_forms(Label::DrawOffsetWord, |name, _, device| {
            let exercise = || -> Result<(), Box<dyn std::error::Error>> {
                let format = PixelFormat::RGBA8Unorm;
                let function = |entry| {
                    StageSource::Function(FunctionDescriptor::new(
                        rect.function(entry).expect("rectangle fixture"),
                    ))
                };
                let mut desc = RenderPipelineDescriptor::new(function("tob_rect"));
                desc.fragment = Some(function("tob_solid"));
                desc.color_attachments[0] = Some(ColorAttachmentDescriptor::new(format));
                let pipeline = state(name, &device, &desc);
                assert!(pipeline.inner.compiled.draws.draw_word.is_some());
                // Cover four adjacent columns. A stale address redraws the wrong column.
                let mut buffers = Buffers::new(&device);
                let positions = buffers.of(
                    &device,
                    &floats(&[
                        -1., -1., -0.5, 1., -0.5, -1., 0., 1., 0., -1., 0.5, 1., 0.5, -1., 1., 1.,
                    ]),
                );
                let red = buffers.of(&device, &floats(&[1., 0., 0., 1.]));
                let green = buffers.of(&device, &floats(&[0., 1., 0., 1.]));
                let args = buffers.of(&device, &[6u32, 1, 0, 9].map(u32::to_le_bytes).concat());
                let color = target(&device, format, TextureUsage::RENDER_TARGET);
                let queue = device.new_command_queue(4)?;
                let commands = queue.command_buffer()?;
                let mut encoder = commands.render_command_encoder(&pass(&color, None))?;
                encoder.set_render_pipeline_state(&pipeline)?;
                encoder.set_fragment_buffer(Some(&red), 0, 0)?;
                encoder.set_vertex_buffer(Some(&positions), 0, 0)?;
                let triangle = PrimitiveType::Triangle;
                {
                    let mut group = encoder.vertex_draws();
                    assert!(group.draw_primitives_with_offsets(triangle, 0, 6, 0, 16, 4)?);
                    compare_full_push(group.encoder);
                }
                // Without rebinding the vertex buffer only the last column changes.
                encoder.set_fragment_buffer(Some(&green), 0, 0)?;
                draw(&mut encoder, 6)?;
                encoder.end_encoding();
                run(name, &commands);
                for (i, pixel) in read(&color, 4).chunks_exact(4).enumerate() {
                    let x = i % crate::tests::draw::on_device::SIDE as usize;
                    assert_eq!(
                        pixel,
                        if x < 6 {
                            [255, 0, 0, 255]
                        } else {
                            [0, 255, 0, 255]
                        }
                    );
                }

                let commands = queue.command_buffer()?;
                let mut encoder = commands.render_command_encoder(&pass(&color, None))?;
                encoder.set_render_pipeline_state(&pipeline)?;
                encoder.set_fragment_buffer(Some(&red), 0, 0)?;
                encoder.set_vertex_buffer(Some(&positions), 0, 0)?;
                for (index, stride, len) in [
                    (0, 0, 4),
                    (0, 1, 4),
                    (0, 16, 5),
                    (31, 16, 4),
                    (0, 16, u32::MAX),
                ] {
                    assert!(!encoder
                        .vertex_draws()
                        .draw_primitives_with_offsets(triangle, 0, 6, index, stride, len)?);
                    compare_full_push(&encoder);
                }
                {
                    let mut group = encoder.vertex_draws();
                    let triangle = PrimitiveType::Triangle;
                    group.set_vertex_buffer(Some(&positions), 0, 0)?;
                    group.draw_primitives(triangle, 0, 0)?;
                    assert!(group.ready.is_none());
                    group.draw_primitives(triangle, 0, 6)?;
                    assert_eq!(group.ready, Some(triangle));
                    group.set_vertex_buffer(Some(&positions), 16, 0)?;
                    group.draw_primitives(triangle, 0, 3)?;
                    group.draw_primitives(triangle, 3, 3)?;
                    assert_eq!(group.repeats, 2);
                    assert_eq!(group.encoder.building().last_draw_push, None);
                    compare_full_push(group.encoder);
                    group.set_vertex_buffer(Some(&positions), 1, 0)?;
                    assert!(matches!(
                        group.draw_primitives(triangle, 0, 6),
                        Err(Error::Refused(Refusal::BufferOffsetAlignment {
                            index: 0,
                            offset: 1,
                            ..
                        }))
                    ));
                    assert!(group.ready.is_none());
                    group.set_vertex_buffer(Some(&positions), 16, 0)?;
                    group.draw_primitives(triangle, 0, 3)?;
                    group.draw_primitives(PrimitiveType::Line, 0, 1)?;
                    assert_eq!(group.ready, Some(PrimitiveType::Line));
                    group.set_vertex_buffer(Some(&red), 0, 0)?;
                    group.draw_primitives(PrimitiveType::Line, 0, 1)?;
                    assert_eq!(group.repeats, 2);
                }
                compare_full_push(&encoder);
                encoder.set_vertex_buffer(Some(&positions), 32, 0)?;
                encoder.draw_primitives_indirect(PrimitiveType::Triangle, &args, 0)?;
                assert!(encoder.building().last_draw_push.is_some());
                encoder.set_vertex_buffer_offset(48, 0)?;
                encoder.draw_primitives(PrimitiveType::Triangle, 0, 6, 2, 7)?;
                compare_full_push(&encoder);
                draw(&mut encoder, 6)?;
                assert!(encoder.building().last_draw_push.is_some());
                compare_full_push(&encoder);
                encoder.end_encoding();
                run(name, &commands);
                assert!(read(&color, 4)
                    .chunks_exact(4)
                    .all(|pixel| pixel == [255, 0, 0, 255]));
                Ok(())
            };
            let result = exercise();
            assert!(result.is_ok(), "{name}: {result:?}");
        });
    }

    #[test]
    fn draws_from_the_same_buffers_with_new_offsets() {
        let (Some(examples), Some(colors), Some(attributes)) = (
            examples(),
            library(&engine_dir().join("a2c_coverage.ll")),
            library(&engine_dir().join("fca_vertex_unread_attribute.ll")),
        ) else {
            return;
        };
        each_device_in_both_forms(Label::DrawOffsets, |name, _, device| {
            let exercise = || -> Result<(), Box<dyn std::error::Error>> {
                let format = PixelFormat::RGBA8Unorm;
                let mut desc = descriptor(&examples, "colored_fragment", format);
                desc.fragment = Some(StageSource::Function(FunctionDescriptor::new(
                    colors.function("a2c_color")?,
                )));
                let addressed = state(name, &device, &desc);
                let mut attribute =
                    FunctionDescriptor::new(attributes.function("fca_vertex_unread_attribute")?);
                attribute.constants = FunctionConstantValues::defaults()
                    .with_index(0, FunctionConstantValue::new(DataType::Bool, [1]));
                attribute.specialized = true;
                desc.vertex = StageSource::Function(attribute);
                let mut vertex = VertexDescriptor::new();
                for a in 0..2 {
                    vertex.attributes.insert(
                        a,
                        VertexAttributeDescriptor::new(VertexFormat::Float4, 16 * a, 0),
                    );
                }
                vertex
                    .layouts
                    .insert(0, VertexBufferLayoutDescriptor::new(Some(32)));
                desc.vertex_descriptor = Some(vertex);
                let fixed = state(name, &device, &desc);
                assert!(fixed.inner.compiled.draws.draw_word.is_none());

                let mut buffers = Buffers::new(&device);
                let data = buffers.of(&device, &[0; 256]);
                let output = buffers.of(&device, &[0; 256]);
                let color = target(&device, format, TextureUsage::RENDER_TARGET);
                let pass = pass(&color, None);
                let queue = device.new_command_queue(4)?;
                let commands = queue.command_buffer()?;
                let mut encoder = commands.render_command_encoder(&pass)?;
                encoder.set_render_pipeline_state(&addressed)?;
                encoder.set_vertex_buffer(Some(&data), 0, 0)?;
                encoder.set_vertex_buffer(Some(&data), 0, 1)?;
                encoder.set_fragment_buffer(Some(&data), 0, 0)?;
                draw(&mut encoder, 3)?;
                let first = encoder.push.clone();
                let lends = encoder.building().buffer_lends;

                encoder.set_fragment_buffer_offset(16, 0)?;
                draw(&mut encoder, 3)?;
                compare_full_push(&encoder);
                let fragment = changed_words(&first, &encoder.push);
                assert!(fragment.start > 0 && fragment.len() < first.len());
                assert_eq!(encoder.building().last_draw_push, Some(fragment.clone()));
                let submitted = encoder.push.clone();

                encoder.set_fragment_buffer_offset(32, 0)?;
                draw(&mut encoder, 0)?;
                compare_full_push(&encoder);
                assert_eq!(encoder.building().last_draw_push, Some(fragment));
                let pending = encoder.push.clone();
                assert_ne!(pending, submitted);
                encoder.set_vertex_buffer_offset(16, 0)?;
                draw(&mut encoder, 3)?;
                compare_full_push(&encoder);
                let accumulated = changed_words(&submitted, &encoder.push);
                let vertex_only = changed_words(&pending, &encoder.push);
                assert!(accumulated.len() > vertex_only.len());
                println!("draw_offsets: {name}: push after empty draw {accumulated:?}");
                assert_eq!(encoder.building().last_draw_push, Some(accumulated));
                draw(&mut encoder, 3)?;
                assert_eq!(encoder.building().last_draw_push, None);

                for offset in [16, 32, 48] {
                    encoder.set_vertex_buffer(Some(&data), offset, 0)?;
                    encoder.set_vertex_buffer_offset(offset, 1)?;
                    encoder.set_fragment_buffer(Some(&data), offset, 0)?;
                    encoder.set_fragment_buffer_offset(offset + 16, 0)?;
                    assert!(encoder.facts.held && encoder.push_filled);
                    assert_eq!(encoder.building().buffer_lends, lends);
                    // A zero-count draw still checks its bindings, but cannot fill push bytes.
                    draw(&mut encoder, 0)?;
                    assert!(encoder.push_filled);
                    assert_ne!(encoder.push, first);
                    compare_full_push(&encoder);
                    draw(&mut encoder, 3)?;
                }
                encoder.set_fragment_buffer_offset(1, 0)?;
                assert!(matches!(
                    draw(&mut encoder, 0),
                    Err(Error::Refused(Refusal::BufferOffsetAlignment {
                        index: 0,
                        offset: 1,
                        alignment: 16
                    }))
                ));
                assert!(!encoder.facts.held && !encoder.push_filled);
                encoder.set_fragment_buffer(Some(&output), 0, 0)?;
                assert_eq!(encoder.building().buffer_lends, lends + 1);
                draw(&mut encoder, 3)?;
                compare_full_push(&encoder);

                // Inline constant bytes on the same ring buffer with unchanged length and stride
                // keep fast_state / facts.held / push_filled via dirty_offsets.
                encoder.set_fragment_bytes(&[1u8; 32], 0)?;
                assert!(!encoder.facts.held && !encoder.push_filled && encoder.fast_state.is_none());
                draw(&mut encoder, 3)?;
                assert!(encoder.facts.held && encoder.push_filled && encoder.fast_state.is_some());
                let bytes_first = encoder.push.clone();
                encoder.set_fragment_bytes(&[2u8; 32], 0)?;
                assert!(encoder.facts.held && encoder.push_filled && encoder.fast_state.is_some());
                assert_ne!(encoder.dirty_offsets[FRAGMENT], 0);
                draw(&mut encoder, 3)?;
                assert_eq!(encoder.dirty_offsets, [0; crate::render::TABLES]);
                assert_ne!(encoder.push, bytes_first);
                compare_full_push(&encoder);
                // Changing inline byte length invalidates cached state and takes the full path.
                encoder.set_fragment_bytes(&[3u8; 48], 0)?;
                assert!(!encoder.facts.held && !encoder.push_filled && encoder.fast_state.is_none());
                draw(&mut encoder, 3)?;
                compare_full_push(&encoder);

                encoder.set_vertex_buffer_offset(64, 0)?;
                encoder.set_render_pipeline_state(&fixed)?;
                assert!(!encoder.facts.held && !encoder.push_filled);
                assert_eq!(encoder.dirty_offsets, [0; crate::render::TABLES]);
                draw(&mut encoder, 3)?;
                assert_eq!(encoder.facts.vertex.len(), 1);
                let old = encoder.facts.vertex[0].2;
                encoder.set_vertex_buffer_offset(96, 0)?;
                draw(&mut encoder, 3)?;
                assert_eq!(encoder.facts.vertex[0].2, old + 32);

                encoder.set_vertex_bytes(&[0u8; 64], 0)?;
                assert!(!encoder.facts.held && !encoder.push_filled);
                draw(&mut encoder, 3)?;
                let old_bytes = encoder.facts.vertex[0].2;
                encoder.set_vertex_bytes(&[1u8; 64], 0)?;
                assert!(encoder.facts.held && encoder.push_filled && encoder.fast_state.is_some());
                draw(&mut encoder, 3)?;
                assert!(encoder.facts.vertex[0].2 > old_bytes);
                compare_full_push(&encoder);
                encoder.set_vertex_bytes_with_attribute_stride(&[2u8; 64], 32, 0)?;
                assert!(!encoder.facts.held && !encoder.push_filled);
                encoder.set_vertex_buffer(Some(&data), 64, 0)?;
                draw(&mut encoder, 3)?;
                encoder.set_vertex_buffer_offset(data.length(), 0)?;
                assert!(matches!(
                    draw(&mut encoder, 0),
                    Err(Error::Refused(Refusal::VertexBufferOffset {
                        index: 0,
                        offset: 256,
                        length: 256
                    }))
                ));
                encoder.end_encoding();

                dispatch(&device, &commands, &examples, &data, &output)?;
                let mut encoder = commands.render_command_encoder(&pass)?;
                encoder.set_render_pipeline_state(&addressed)?;
                encoder.set_vertex_buffer(Some(&data), 0, 0)?;
                encoder.set_vertex_buffer(Some(&data), 0, 1)?;
                encoder.set_fragment_buffer(Some(&output), 0, 0)?;
                encoder.set_vertex_buffer_offset(16, 0)?;
                draw(&mut encoder, 0)?;
                assert!(encoder.facts.held);
                assert!(!encoder.push_filled);
                draw(&mut encoder, 3)?;
                compare_full_push(&encoder);
                encoder.end_encoding();
                run(name, &commands);
                Ok(())
            };
            let result = exercise();
            assert!(result.is_ok(), "{name}: {result:?}");
            if !device.has_unified_memory() {
                let result = check_managed_indices(name, &device, &examples);
                assert!(result.is_ok(), "{name}: {result:?}");
            }
        });
    }

    fn check_managed_indices(name: &str, device: &Device, examples: &Library) -> Result<(), Error> {
        let format = PixelFormat::RGBA8Unorm;
        let pipeline = state(
            name,
            device,
            &descriptor(examples, "colored_fragment", format),
        );
        let mut buffers = Buffers::new(device);
        let data = buffers.of(device, &[0; 256]);
        let bytes = buffers.of(device, &[0; 512]);
        let backing = device.take_block(MemoryClass::Private, 512)?;
        let indices = device.new_managed_buffer(
            (bytes.block(), bytes.offset()),
            Some((backing.id, 0)),
            512,
            0,
        )?;
        let mut desc = TextureDescriptor::new(TextureType::Type2D, format, 16, 4);
        desc.usage = TextureUsage::SHADER_READ;
        let i = IndexClass::Texture.range().start;
        device.grant_indices(IndexClass::Texture, i, 1)?;
        let texture = indices.new_texture(&desc, Some(i), 0, 68)?;
        assert!(indices.managed_overs().is_some(), "{name}: separate image");

        let queue = device.new_command_queue(4)?;
        let commands = queue.command_buffer()?;
        let mut blit = commands.blit_command_encoder()?;
        blit.copy_from_buffer(
            &data,
            BufferLayout {
                offset: 0,
                bytes_per_row: 64,
                bytes_per_image: 0,
            },
            [16, 4, 1],
            &texture,
            TexturePlace {
                slice: 0,
                level: 0,
                origin: [0; 3],
            },
        )?;
        blit.end_encoding();
        let color = target(device, format, TextureUsage::RENDER_TARGET);
        let mut encoder = commands.render_command_encoder(&pass(&color, None))?;
        encoder.set_render_pipeline_state(&pipeline)?;
        encoder.set_vertex_buffer(Some(&data), 0, 0)?;
        encoder.set_vertex_buffer(Some(&data), 0, 1)?;
        draw(&mut encoder, 3)?;
        assert!(encoder.facts.held && encoder.push_filled && !encoder.facts.managed);
        let triangle = PrimitiveType::Triangle;
        let indexed = IndexBuffer {
            buffer: &indices,
            offset: 0,
            index_type: IndexType::UInt16,
        };
        encoder.set_vertex_buffer_offset(16, 0)?;
        encoder.draw_indexed_primitives(
            triangle,
            0,
            IndexBuffer {
                buffer: &data,
                ..indexed
            },
            1,
            0,
            0,
        )?;
        assert!(
            encoder.push_filled,
            "{name}: Shared index takes the fast path"
        );

        let counters = device.counters();
        let copies = counters.metrics().over_copies;
        encoder.set_vertex_buffer_offset(32, 0)?;
        encoder.draw_indexed_primitives(triangle, 0, indexed, 1, 0, 0)?;
        assert!(
            encoder.facts.held && !encoder.push_filled,
            "{name}: full path"
        );
        assert_eq!(counters.metrics().over_copies, copies);

        draw(&mut encoder, 3)?;
        assert!(encoder.push_filled);
        encoder.set_vertex_buffer_offset(48, 0)?;
        encoder.draw_indexed_primitives(triangle, 3, indexed, 1, 0, 0)?;
        assert_eq!(counters.metrics().over_copies, copies + 1);
        compare_full_push(&encoder);

        encoder.set_vertex_buffer(Some(&indices), 0, 0)?;
        draw(&mut encoder, 3)?;
        assert!(encoder.facts.managed && encoder.push_filled);
        encoder.set_vertex_buffer_offset(16, 0)?;
        draw(&mut encoder, 0)?;
        assert!(
            encoder.facts.held && !encoder.push_filled,
            "{name}: Managed slot"
        );
        println!("draw_managed_indices: {name}: full path for index and slot, one copy back");
        encoder.end_encoding();
        run(name, &commands);
        Ok(())
    }
}
