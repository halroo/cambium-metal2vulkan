//! A loaded, sampled render target over an imported buffer. The draw reads its own
//! attachment, then a blit reads the same bytes through the buffer in the same submission.

use crate::tests::command::on_device::each_device;
use crate::tests::draw::on_device::{descriptor, examples, floats, run, state, Buffers};
use crate::tests::import::on_device::{memfd, udmabuf};
use crate::tests::labels::Label;
use crate::texture::TextureObject;
use crate::{
    Device, Error, IndexClass, Limit, LoadAction, PixelFormat, PrimitiveType, RenderPassDescriptor,
    ScissorRect, StoreAction, TextureDescriptor, TextureType, TextureUsage,
};
use ash::vk;
use std::fs::File;
use std::os::unix::fs::FileExt;

const WIDTH: u32 = 64;
const HEIGHT: u32 = 64;
const HALF: usize = 65536;
const BLIT: usize = HALF / 2;
const LEN: u64 = (2 * HALF) as u64;

/// A DRM modifier has its own per-format features and memory plane count.
fn linear_modifier(device: &Device, format: vk::Format) -> Option<vk::FormatFeatureFlags2> {
    let core = device.core();
    let mut entries = Vec::new();
    for count in [true, false] {
        let mut list = vk::DrmFormatModifierPropertiesList2EXT::default();
        if !count {
            list = list.drm_format_modifier_properties(&mut entries);
        }
        let mut props = vk::FormatProperties2::default().push_next(&mut list);
        // SAFETY: the extension is enabled. First count the entries, then supply that many.
        unsafe {
            core.instance.vk().get_physical_device_format_properties2(
                core.physical,
                format,
                &mut props,
            );
        }
        let len = list.drm_format_modifier_count as usize;
        entries.resize(len, Default::default());
    }
    entries
        .iter()
        .find(|item| item.drm_format_modifier == 0 && item.drm_format_modifier_plane_count == 1)
        .map(|item| item.drm_format_modifier_tiling_features)
}

/// Ask Vulkan independently of the runtime's choice, first for its ordinary linear image
/// and then, if its row pitch differs, for DRM_FORMAT_MOD_LINEAR at the supplied pitch.
fn probe(
    device: &Device,
    [width, height]: [u32; 2],
    pitch: Option<u64>,
    imported: bool,
) -> Option<(vk::SubresourceLayout, vk::MemoryRequirements)> {
    let core = device.core();
    if (imported && (!core.feedback_loop || !core.exports.foreign))
        || (pitch.is_some() && !core.exports.modifiers)
    {
        return None;
    }
    let mut usage = vk::ImageUsageFlags::TRANSFER_SRC
        | vk::ImageUsageFlags::TRANSFER_DST
        | vk::ImageUsageFlags::COLOR_ATTACHMENT
        | vk::ImageUsageFlags::SAMPLED;
    if imported {
        usage |= vk::ImageUsageFlags::ATTACHMENT_FEEDBACK_LOOP_EXT;
    }
    let formats = [vk::Format::B8G8R8A8_UNORM, vk::Format::B8G8R8A8_SRGB];
    let (linear, optimal) = core.format_features(formats[0]);
    let tiling = if pitch.is_some() {
        for format in formats {
            let features = linear_modifier(device, format)?;
            let optimal = core.format_features(format).1;
            if !features.contains(optimal & crate::texture::kept_features(format, usage)) {
                return None;
            }
        }
        vk::ImageTiling::DRM_FORMAT_MODIFIER_EXT
    } else {
        if !linear.contains(optimal & crate::texture::kept_features(formats[0], usage)) {
            return None;
        }
        vk::ImageTiling::LINEAR
    };
    let handle = vk::ExternalMemoryHandleTypeFlags::DMA_BUF_EXT;
    let mut external = vk::PhysicalDeviceExternalImageFormatInfo::default().handle_type(handle);
    let mut list = vk::ImageFormatListCreateInfo::default().view_formats(&formats);
    let mut query = vk::PhysicalDeviceImageFormatInfo2::default()
        .format(formats[0])
        .ty(vk::ImageType::TYPE_2D)
        .tiling(tiling)
        .flags(vk::ImageCreateFlags::MUTABLE_FORMAT)
        .usage(usage)
        .push_next(&mut list);
    if imported {
        query = query.push_next(&mut external);
    }
    let mut modifier = vk::PhysicalDeviceImageDrmFormatModifierInfoEXT::default()
        .drm_format_modifier(0)
        .sharing_mode(vk::SharingMode::EXCLUSIVE);
    if pitch.is_some() {
        query = query.push_next(&mut modifier);
    }
    let mut answer = vk::ExternalImageFormatProperties::default();
    let mut properties = vk::ImageFormatProperties2::default();
    if imported {
        properties = properties.push_next(&mut answer);
    }
    // SAFETY: only the external query requires the DMA-BUF and feedback extensions.
    let result = unsafe {
        core.instance
            .vk()
            .get_physical_device_image_format_properties2(core.physical, &query, &mut properties)
    };
    if result == Err(vk::Result::ERROR_FORMAT_NOT_SUPPORTED) {
        return None;
    }
    result.expect("linear image query");
    let max = properties.image_format_properties.max_extent;
    let memory = answer.external_memory_properties;
    let features = memory.external_memory_features;
    if max.width < width
        || max.height < height
        || (imported
            && (!memory.compatible_handle_types.contains(handle)
                || !features.contains(vk::ExternalMemoryFeatureFlags::IMPORTABLE)
                || features.contains(vk::ExternalMemoryFeatureFlags::DEDICATED_ONLY)))
    {
        return None;
    }
    let mut external = vk::ExternalMemoryImageCreateInfo::default().handle_types(handle);
    let mut list = vk::ImageFormatListCreateInfo::default().view_formats(&formats);
    let mut info = vk::ImageCreateInfo::default()
        .format(formats[0])
        .image_type(vk::ImageType::TYPE_2D)
        .tiling(tiling)
        .flags(vk::ImageCreateFlags::MUTABLE_FORMAT)
        .usage(usage)
        .extent(vk::Extent3D {
            width,
            height,
            depth: 1,
        })
        .mip_levels(1)
        .array_layers(1)
        .samples(vk::SampleCountFlags::TYPE_1)
        .push_next(&mut list);
    if imported {
        info = info.push_next(&mut external);
    } else {
        info = info.initial_layout(vk::ImageLayout::PREINITIALIZED);
    }
    let layouts = [vk::SubresourceLayout::default().row_pitch(pitch.unwrap_or_default())];
    let mut explicit = vk::ImageDrmFormatModifierExplicitCreateInfoEXT::default()
        .drm_format_modifier(0)
        .plane_layouts(&layouts);
    let aspect = if pitch.is_some() {
        info = info.push_next(&mut explicit);
        vk::ImageAspectFlags::MEMORY_PLANE_0_EXT
    } else {
        vk::ImageAspectFlags::COLOR
    };
    let mut dedicated = vk::MemoryDedicatedRequirements::default();
    let mut needs = vk::MemoryRequirements2::default().push_next(&mut dedicated);
    let color = vk::ImageSubresource::default().aspect_mask(aspect);
    // SAFETY: the query accepts this image. Only its requirements and layout are read,
    // then the unbound image is destroyed on the device that made it.
    let layout = unsafe {
        let vk = &core.device;
        let image = match vk.create_image(&info, None) {
            Err(vk::Result::ERROR_INVALID_DRM_FORMAT_MODIFIER_PLANE_LAYOUT_EXT)
                if pitch.is_some() =>
            {
                return None;
            }
            result => result.expect("linear image"),
        };
        let of = vk::ImageMemoryRequirementsInfo2::default().image(image);
        vk.get_image_memory_requirements2(&of, &mut needs);
        let layout = vk.get_image_subresource_layout(image, color);
        vk.destroy_image(image, None);
        layout
    };
    let requirements = needs.memory_requirements;
    (dedicated.requires_dedicated_allocation == vk::FALSE).then_some((layout, requirements))
}

/// Sufficient conditions for an ordinary Shared BGRA8 window, including the optional
/// colour attachment use for resolves. No external memory or feedback feature is required.
pub(in crate::tests) fn shared_rows_fit(
    device: &Device,
    size: [u32; 2],
    pitch: u64,
    block: &crate::Block,
    at: u64,
) -> bool {
    let memory_type = device.core().memory_type(crate::MemoryClass::Shared);
    probe(device, size, Some(pitch), false).is_some_and(|(layout, req)| {
        layout.offset == 0
            && layout.row_pitch == pitch
            && req.memory_type_bits & (1 << memory_type) != 0
            && (block.offset + at).is_multiple_of(req.alignment)
            && req.size.max(layout.size) <= block.len - at
    })
}

#[test]
fn a_loaded_dma_buf_reads_its_own_pixels_and_writes_through_the_buffer() {
    let Some(library) = examples() else { return };
    let format = PixelFormat::BGRA8Unorm;
    let draw = descriptor(&library, "own_pixel_fragment", format);
    each_device(Label::DmaBufFeedback, |name, _, device| {
        if !device.core().feedback_loop {
            println!("{name}: no attachment feedback loop, not run");
            return;
        }
        let first = IndexClass::Texture.range().start;
        device
            .grant_indices(IndexClass::Texture, first, 9)
            .expect("a grant");
        let state = state(name, &device, &draw);
        let mut buffers = Buffers::new(&device);
        let positions = buffers.of(&device, &floats(&[-1., -1., 3., -1., -1., 3.]));
        let colors = buffers.of(&device, &floats(&[0., 1., 0., 0.].repeat(3)));
        let queue = device.new_command_queue(4).expect("a queue");
        let mut desc = TextureDescriptor::new(TextureType::Type2D, format, WIDTH, HEIGHT);
        desc.usage = TextureUsage::RENDER_TARGET | TextureUsage::SHADER_READ;
        // The tail case has every texel but no padding after the last row. A driver
        // requiring that last padding for binding must use a copy even if it accepts the pitch.
        let mut last_pair = None;
        let cases = [(256_u64, false), (320, false), (320, true)];
        for (index, (pitch, tail)) in (first..).step_by(3).zip(cases) {
            let rows = pitch * u64::from(HEIGHT);
            let span = if tail {
                rows - pitch + u64::from(WIDTH) * 4
            } else {
                rows
            };
            let offset = if tail { LEN - span } else { 0 };
            let start = offset as usize;
            let pages = memfd(LEN);
            let Some(fd) = udmabuf(&pages, 0, LEN) else {
                println!("{name}: no /dev/udmabuf, not run");
                return;
            };
            let file = File::from(pages);
            let mut expected = vec![0xc3; LEN as usize];
            for y in 0..HEIGHT as usize {
                for x in 0..WIDTH as usize {
                    let at = start + y * pitch as usize + 4 * x;
                    expected[at..at + 4].copy_from_slice(&[x as u8, 0, y as u8, 255]);
                }
            }
            file.write_all_at(&expected, 0).expect("CPU seed");
            let (block, memory_type) = match device.import_scanout_dma_buf(fd, LEN, None) {
                Ok(import) => import,
                Err(Error::Limit(
                    Limit::NoImport { .. }
                    | Limit::ImportType { .. }
                    | Limit::ImportCoherence { .. },
                )) => {
                    println!("{name}: no compatible DMA-BUF import, not run");
                    return;
                }
                Err(error) => panic!("{name}: import: {error}"),
            };
            let buffer = device.new_buffer(block.id, 0, LEN, None).expect("a buffer");
            let native = probe(&device, [WIDTH, HEIGHT], None, true);
            let explicit =
                native.is_some_and(|(layout, _)| layout.offset != 0 || layout.row_pitch != pitch);
            let image = if explicit {
                probe(&device, [WIDTH, HEIGHT], Some(pitch), true)
            } else {
                native
            };
            let fits = |at: u64| {
                image.is_some_and(|(layout, req)| {
                    req.memory_type_bits & (1 << memory_type) != 0
                        && at.is_multiple_of(req.alignment)
                        && req.size <= LEN - at
                        && layout.offset == 0
                        && layout.row_pitch == pitch
                        && layout.size <= span
                })
            };
            let direct = fits(offset);
            let counters = device.counters();
            let before = counters.metrics();
            let target = buffer
                .new_texture(&desc, Some(index), offset, pitch)
                .expect("the plane");
            let alias = (direct && !tail && fits(HALF as u64)).then(|| {
                let other = device
                    .new_buffer(block.id, HALF as u64, HALF as u64, None)
                    .expect("another buffer over the second half")
                    .new_texture(&desc, Some(index + 1), 0, pitch)
                    .expect("the disjoint plane");
                assert!(
                    other.copied_over().is_none(),
                    "{name}: in-place second plane"
                );
                assert_ne!(target.hazard_id(), other.hazard_id());
                assert!(!target.aliases_rows(&other));
                assert_ne!(target.id(), other.id());
                other
            });
            let mut pass = RenderPassDescriptor::default();
            let color = &mut pass.color_attachments[0];
            color.texture = Some(target.clone());
            color.load_action = LoadAction::Load;
            color.store_action = StoreAction::Store;
            let cb = queue.command_buffer().expect("a command buffer");
            let mut render = cb.render_command_encoder(&pass).expect("render");
            render.set_render_pipeline_state(&state).expect("state");
            render
                .set_vertex_buffer(Some(&positions), 0, 0)
                .expect("positions");
            render
                .set_vertex_buffer(Some(&colors), 0, 1)
                .expect("green");
            render
                .set_fragment_texture(Some(&target), 0)
                .expect("own texture");
            render
                .draw_primitives(PrimitiveType::Triangle, 0, 3, 1, 0)
                .expect("read and add");
            if let Some(other) = &alias {
                // The first draw moved only the target into the feedback layout. A distinct
                // image sharing its buffer must still be sampled in GENERAL.
                render.set_scissor_rect(ScissorRect {
                    x: 0,
                    y: u64::from(HEIGHT / 2),
                    width: u64::from(WIDTH),
                    height: u64::from(HEIGHT / 2),
                });
                render
                    .set_fragment_texture(Some(other), 0)
                    .expect("disjoint plane");
                render
                    .draw_primitives(PrimitiveType::Triangle, 0, 3, 1, 0)
                    .expect("sample the other plane");
            }
            render.end_encoding();
            let mut blit = cb.blit_command_encoder().expect("blit");
            blit.copy_from_buffer_to_buffer(&buffer, offset, &buffer, BLIT as u64, span)
                .expect("the buffer under the plane into a disjoint range");
            blit.end_encoding();
            run(name, &cb);
            let after = counters.metrics();
            let copies = after.over_copies - before.over_copies;
            let loops = after.attachment_loop_reads - before.attachment_loop_reads;
            let reads = after.attachment_read_copies - before.attachment_read_copies;
            let acquired = after.external_acquires - before.external_acquires;
            let label = format!("{name}: pitch {pitch}, offset {offset}, explicit query {explicit}, fits {direct}, over copies {copies}, loop {loops}, shadow copies {reads}, acquires {acquired}");
            println!(
                "{label}, cause {:?}",
                target.copied_over().map(|(_, c)| c.kind.cause)
            );
            for y in 0..HEIGHT as usize {
                for x in 0..WIDTH as usize {
                    let at = start + y * pitch as usize + 4 * x;
                    if alias.is_some() && y >= HEIGHT as usize / 2 {
                        expected.copy_within(HALF + at..HALF + at + 4, at);
                    }
                    expected[at + 1] = 255;
                }
            }
            expected.copy_within(start..start + span as usize, BLIT);
            let mut actual = vec![0; LEN as usize];
            file.read_exact_at(&mut actual, 0).expect("CPU read");
            if let Some(at) = actual.iter().zip(&expected).position(|(a, b)| a != b) {
                panic!(
                    "{label}: byte {at}: got {}, wanted {}",
                    actual[at], expected[at]
                );
            }
            let copied = target.copied_over().is_some();
            // The driver's dedicated-only modifier route can import a second time where
            // the original allocation cannot bind the image.
            assert_eq!(
                !copied,
                direct || crate::texture::over_imported(&target),
                "{label}: image placement"
            );
            assert_eq!(copies > 0, copied, "{label}");
            assert_eq!(
                after.over_copies_imported - before.over_copies_imported,
                copies,
                "{label}"
            );
            assert_eq!(
                acquired,
                u64::from(!copied) + u64::from(alias.is_some()),
                "{label}"
            );
            assert_eq!(
                (loops, reads),
                if target.looped() { (1, 0) } else { (0, 1) },
                "{label}"
            );
            assert_eq!(counters.gauges().shadows > 0, !target.looped(), "{label}");
            // The driver may accept the same linear plane only without the loop usage.
            // In that case an in-place image reads through a shadow as well.
            assert!(target.attachment_reads(), "{label}");
            if alias.is_some() {
                last_pair = Some((block, target, index, pitch));
            }
        }
        // Check a second Buffer over the same bytes only after all submissions. No
        // subsequent upload can acquire these overlapping rows a second time.
        if let Some((block, target, index, pitch)) = last_pair {
            let overlap = device
                .new_buffer(block.id, 0, HALF as u64, None)
                .expect("another buffer over the first half")
                .new_texture(&desc, Some(index + 2), 0, pitch)
                .expect("overlapping plane");
            assert_ne!(target.hazard_id(), overlap.hazard_id());
            assert!(target.aliases_rows(&overlap), "{name}: shared rows");
        }
    });
}
