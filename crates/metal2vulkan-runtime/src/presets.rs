//! Device-wide immutable `VkSampler` bindings in set 0 for canonical Metal `constexpr sampler`
//! states, avoiding dynamic bindless sampler indirection (`Header Present` sampler message headers)
//! on shaders that sample through standard compile-time constant samplers.

use crate::error::Error;
use crate::sampler::canonical;
use ash::vk;
use metal2vulkan::bind::SamplerDescriptor;
use metal2vulkan::device::{DeviceProfile, KERNEL_BUFFER_BINDINGS};
use metal2vulkan::metal::sampler::{vk_sampler, SamplerUse};
use metal2vulkan::metal::{
    SamplerAddressMode as MetalAddress, SamplerMinMagFilter, SamplerMipFilter,
};
use metal2vulkan::pipeline::{CombinedSampler, PlacedField, PushField, PushLoc};
use metal2vulkan::vk::SamplerDesc;

/// First binding index in set 0 reserved for immutable preset `constexpr sampler`s, right past the
/// kernel storage and uniform buffer bindings (`0..2 * KERNEL_BUFFER_BINDINGS`).
pub(crate) const PRESET_SAMPLER_FIRST: u32 = 2 * KERNEL_BUFFER_BINDINGS;

/// Number of canonical immutable `constexpr sampler`s baked into set 0's layout (well within
/// Vulkan's guaranteed minimum `maxPerStageDescriptorSamplers` of 16).
pub(crate) const PRESET_SAMPLER_COUNT: usize = 10;

/// Canonical `SamplerDescriptor`s covering common `constexpr sampler` states in Metal compute and
/// fragment shaders (both `NotMipmapped` and `Linear` mipmap modes, normalized and pixel coords).
fn descriptors() -> [SamplerDescriptor; PRESET_SAMPLER_COUNT] {
    let make = |filter, mip, addr, normalized| {
        let mut d = SamplerDescriptor::new();
        d.min_filter = filter;
        d.mag_filter = filter;
        d.mip_filter = mip;
        d.s_address_mode = addr;
        d.t_address_mode = addr;
        d.r_address_mode = addr;
        d.normalized_coordinates = normalized;
        d.lod_min_clamp = 0.0;
        d.lod_max_clamp = 65504.0;
        d
    };
    use MetalAddress::{ClampToEdge, ClampToZero, Repeat};
    use SamplerMinMagFilter::{Linear, Nearest};
    use SamplerMipFilter::{Linear as MipLinear, NotMipmapped};
    [
        make(Nearest, NotMipmapped, ClampToEdge, true),
        make(Linear, NotMipmapped, ClampToEdge, true),
        make(Nearest, NotMipmapped, Repeat, true),
        make(Linear, NotMipmapped, Repeat, true),
        make(Nearest, NotMipmapped, ClampToZero, true),
        make(Linear, NotMipmapped, ClampToZero, true),
        make(Nearest, NotMipmapped, ClampToEdge, false),
        make(Linear, NotMipmapped, ClampToEdge, false),
        make(Linear, MipLinear, ClampToEdge, true),
        make(Linear, MipLinear, Repeat, true),
    ]
}

/// Canonical `SamplerDesc` table for `profile`; `None` for any slot a portability subset refuses.
pub(crate) fn preset_descs(profile: &DeviceProfile) -> [Option<SamplerDesc>; PRESET_SAMPLER_COUNT] {
    descriptors().map(|d| vk_sampler(&d, SamplerUse::default(), profile).map(canonical).ok())
}

/// Creates the `PRESET_SAMPLER_COUNT` immutable `VkSampler`s for set 0's layout (`plain` fills any
/// slot `profile` withheld).
///
/// # Safety
///
/// `device` is live, with `profile`'s enabled features, and `plain` is a live sampler of `device`.
pub(crate) unsafe fn create_preset_samplers(
    device: &ash::Device,
    profile: &DeviceProfile,
    plain: vk::Sampler,
) -> Result<[vk::Sampler; PRESET_SAMPLER_COUNT], Error> {
    let descs = preset_descs(profile);
    let mut out = [vk::Sampler::null(); PRESET_SAMPLER_COUNT];
    let mut created = 0usize;
    for (i, slot) in descs.iter().enumerate() {
        let sampler = match slot {
            Some(desc) => {
                let mut reduction = vk::SamplerReductionModeCreateInfo::default();
                let mut border = vk::SamplerBorderColorComponentMappingCreateInfoEXT::default();
                let info =
                    metal2vulkan::ash_interop::sampler_create_info(desc, &mut reduction, &mut border);
                // SAFETY: caller's contract.
                match unsafe { device.create_sampler(&info, None) } {
                    Ok(s) => s,
                    Err(result) => {
                        for &prev in &out[..created] {
                            if prev != plain && prev != vk::Sampler::null() {
                                // SAFETY: created just above and unused.
                                unsafe { device.destroy_sampler(prev, None) };
                            }
                        }
                        return Err(Error::Vulkan {
                            call: "vkCreateSampler",
                            result,
                        });
                    }
                }
            }
            None => plain,
        };
        out[i] = sampler;
        created = i + 1;
    }
    Ok(out)
}

/// Matches `sampler` against the device's canonical set-0 immutable `VkSampler` bindings, returning
/// its set-0 binding index (`PRESET_SAMPLER_FIRST + idx`) when exact.
pub(crate) fn match_preset(profile: &DeviceProfile, sampler: CombinedSampler) -> Option<u32> {
    if sampler.compare || sampler.integer {
        return None;
    }
    let target = canonical(sampler.constexpr_sampler(profile).ok().flatten()?);
    let table = preset_descs(profile);
    let idx = table
        .iter()
        .position(|entry| entry.as_ref() == Some(&target))?;
    Some(PRESET_SAMPLER_FIRST + idx as u32)
}

/// Collects `(push_byte_offset, set0_binding)` pairs for a stage's pushed `ConstexprSampler` fields.
pub(crate) fn stage_push_presets(
    profile: &DeviceProfile,
    fields: &[PlacedField],
) -> Vec<(u32, u32)> {
    let mut out = Vec::new();
    for field in fields {
        let (PushLoc::Push { offset }, PushField::ConstexprSampler(sampler)) =
            (field.loc, field.field)
        else {
            continue;
        };
        if let Some(binding) = match_preset(profile, sampler) {
            out.push((offset, binding));
        }
    }
    out
}

/// Rewrites SPIR-V loads from set 1's bindless sampler array indexed by a pushed `ConstexprSampler`
/// offset in `presets` (`(push_byte_offset, set0_binding)`) to load directly from an immutable
/// `UniformConstant` `OpVariable` in set 0 (`DescriptorSet = 0, Binding = set0_binding`).
///
/// Falls back to returning `words` unchanged if no match is found or any unexpected form appears.
pub(crate) fn promote_spirv_samplers(words: Vec<u32>, presets: &[(u32, u32)]) -> Vec<u32> {
    if presets.is_empty() || words.len() < 6 {
        return words;
    }

    const OP_ENTRY_POINT: u32 = 15;
    const OP_TYPE_SAMPLER: u32 = 26;
    const OP_TYPE_POINTER: u32 = 32;
    const OP_CONSTANT: u32 = 43;
    const OP_FUNCTION: u32 = 54;
    const OP_VARIABLE: u32 = 59;
    const OP_LOAD: u32 = 61;
    const OP_ACCESS_CHAIN: u32 = 65;
    const OP_IN_BOUNDS_ACCESS_CHAIN: u32 = 66;
    const OP_DECORATE: u32 = 71;
    const OP_MEMBER_DECORATE: u32 = 72;
    const OP_DECORATION_GROUP: u32 = 73;
    const OP_GROUP_DECORATE: u32 = 74;
    const OP_GROUP_MEMBER_DECORATE: u32 = 75;
    const OP_SELECT: u32 = 169;

    const SC_UNIFORM_CONSTANT: u32 = 0;
    const SC_PUSH_CONSTANT: u32 = 9;
    const DEC_BINDING: u32 = 33;
    const DEC_DESCRIPTOR_SET: u32 = 34;
    const DEC_OFFSET: u32 = 35;

    let mut bound = words[3];
    let mut entry_point_pc: Option<usize> = None;
    let mut last_annotation_end: Option<usize> = None;
    let mut first_type_or_var_pc: Option<usize> = None;
    let mut first_function_pc: Option<usize> = None;

    let mut member_offsets: Vec<(u32, u32, u32)> = Vec::new();
    let mut sampler_types: Vec<u32> = Vec::new();
    let mut sampler_ptr_types: Vec<u32> = Vec::new();
    let mut push_ptr_struct: Vec<(u32, u32)> = Vec::new();
    let mut push_vars: Vec<(u32, u32)> = Vec::new();
    let mut u32_consts: Vec<(u32, u32)> = Vec::new();

    // Pass 1: module header, annotations, types, constants, globals, and SSA flow inside functions.
    let mut push_member_ptrs: Vec<(u32, u32)> = Vec::new();
    let mut elem_bindings: Vec<(u32, u32)> = Vec::new();
    let mut new_vars: Vec<(u32, u32, u32)> = Vec::new(); // (ptr_ty, var_id, set0_binding)
    let mut ac_to_var: Vec<(u32, u32)> = Vec::new();
    let mut load_patches: Vec<usize> = Vec::new(); // word index of pointer operand in OpLoad

    let mut pc = 5usize;
    while pc < words.len() {
        let header = words[pc];
        let wc = (header >> 16) as usize;
        let op = header & 0xffff;
        if wc == 0 || pc + wc > words.len() {
            return words;
        }

        match op {
            OP_ENTRY_POINT => {
                if entry_point_pc.is_some() {
                    // Multiple entry points in one module: leave untouched.
                    return words;
                }
                entry_point_pc = Some(pc);
            }
            OP_DECORATE
            | OP_MEMBER_DECORATE
            | OP_DECORATION_GROUP
            | OP_GROUP_DECORATE
            | OP_GROUP_MEMBER_DECORATE => {
                last_annotation_end = Some(pc + wc);
                if op == OP_MEMBER_DECORATE && wc == 5 && words[pc + 3] == DEC_OFFSET {
                    let struct_ty = words[pc + 1];
                    let member = words[pc + 2];
                    let byte_offset = words[pc + 4];
                    if let Some(&(_, binding)) =
                        presets.iter().find(|&&(off, _)| off == byte_offset)
                    {
                        member_offsets.push((struct_ty, member, binding));
                    }
                }
            }
            19..=39 | OP_CONSTANT | OP_VARIABLE if first_function_pc.is_none() => {
                if first_type_or_var_pc.is_none() {
                    first_type_or_var_pc = Some(pc);
                }
                if op == OP_TYPE_SAMPLER && wc == 2 {
                    sampler_types.push(words[pc + 1]);
                } else if op == OP_TYPE_POINTER && wc == 4 {
                    let ptr_ty = words[pc + 1];
                    let sc = words[pc + 2];
                    let pointee = words[pc + 3];
                    if sc == SC_UNIFORM_CONSTANT && sampler_types.contains(&pointee) {
                        sampler_ptr_types.push(ptr_ty);
                    } else if sc == SC_PUSH_CONSTANT {
                        push_ptr_struct.push((ptr_ty, pointee));
                    }
                } else if op == OP_CONSTANT && wc == 4 {
                    u32_consts.push((words[pc + 2], words[pc + 3]));
                } else if op == OP_VARIABLE && wc >= 4 && words[pc + 3] == SC_PUSH_CONSTANT {
                    let ptr_ty = words[pc + 1];
                    let var_id = words[pc + 2];
                    if let Some(&(_, struct_ty)) =
                        push_ptr_struct.iter().find(|&&(p, _)| p == ptr_ty)
                    {
                        push_vars.push((var_id, struct_ty));
                    }
                }
            }
            OP_FUNCTION => {
                if first_function_pc.is_none() {
                    first_function_pc = Some(pc);
                }
            }
            OP_ACCESS_CHAIN | OP_IN_BOUNDS_ACCESS_CHAIN if first_function_pc.is_some() => {
                if wc == 5 {
                    let res_ty = words[pc + 1];
                    let res_id = words[pc + 2];
                    let base = words[pc + 3];
                    let idx_id = words[pc + 4];
                    if let Some(&(_, struct_ty)) = push_vars.iter().find(|&&(v, _)| v == base) {
                        if let Some(&(_, member_idx)) =
                            u32_consts.iter().find(|&&(cid, _)| cid == idx_id)
                        {
                            if let Some(&(_, _, binding)) = member_offsets
                                .iter()
                                .find(|&&(st, m, _)| st == struct_ty && m == member_idx)
                            {
                                push_member_ptrs.push((res_id, binding));
                            }
                        }
                    } else if sampler_ptr_types.contains(&res_ty) {
                        if let Some(&(_, binding)) =
                            elem_bindings.iter().find(|&&(eid, _)| eid == idx_id)
                        {
                            let var_id = match new_vars
                                .iter()
                                .find(|&&(pt, _, b)| pt == res_ty && b == binding)
                            {
                                Some(&(_, existing, _)) => existing,
                                None => {
                                    let id = bound;
                                    bound += 1;
                                    new_vars.push((res_ty, id, binding));
                                    id
                                }
                            };
                            ac_to_var.push((res_id, var_id));
                        }
                    }
                }
            }
            OP_LOAD if first_function_pc.is_some() && wc >= 4 => {
                let res_id = words[pc + 2];
                let ptr_id = words[pc + 3];
                if let Some(&(_, binding)) = push_member_ptrs.iter().find(|&&(p, _)| p == ptr_id) {
                    elem_bindings.push((res_id, binding));
                } else if ac_to_var.iter().any(|&(ac, _)| ac == ptr_id) {
                    load_patches.push(pc);
                }
            }
            OP_SELECT if first_function_pc.is_some() && wc == 6 => {
                let res_id = words[pc + 2];
                let false_val = words[pc + 5];
                if let Some(&(_, binding)) = elem_bindings.iter().find(|&&(e, _)| e == false_val) {
                    elem_bindings.push((res_id, binding));
                }
            }
            _ => {}
        }
        pc += wc;
    }

    if load_patches.is_empty() || new_vars.is_empty() {
        return words;
    }
    let (Some(ep_pc), Some(fn_pc)) = (entry_point_pc, first_function_pc) else {
        return words;
    };
    let Some(annot_insert_pc) = last_annotation_end.or(first_type_or_var_pc) else {
        return words;
    };

    let mut patched = words;
    patched[3] = bound;
    for &lpc in &load_patches {
        let old_ptr = patched[lpc + 3];
        if let Some(&(_, var_id)) = ac_to_var.iter().find(|&&(ac, _)| ac == old_ptr) {
            patched[lpc + 3] = var_id;
        }
    }

    let extra_words = new_vars.len() * (1 + 8 + 4);
    let mut out = Vec::with_capacity(patched.len() + extra_words);
    out.extend_from_slice(&patched[..5]);

    let mut cursor = 5usize;
    let mut emitted_annots = false;
    let mut emitted_vars = false;
    while cursor < patched.len() {
        if !emitted_annots && cursor == annot_insert_pc {
            for &(_, var_id, binding) in &new_vars {
                out.extend_from_slice(&[(4 << 16) | OP_DECORATE, var_id, DEC_DESCRIPTOR_SET, 0]);
                out.extend_from_slice(&[(4 << 16) | OP_DECORATE, var_id, DEC_BINDING, binding]);
            }
            emitted_annots = true;
        }
        if !emitted_vars && cursor == fn_pc {
            for &(ptr_ty, var_id, _) in &new_vars {
                out.extend_from_slice(&[
                    (4 << 16) | OP_VARIABLE,
                    ptr_ty,
                    var_id,
                    SC_UNIFORM_CONSTANT,
                ]);
            }
            emitted_vars = true;
        }
        let wc = (patched[cursor] >> 16) as usize;
        if cursor == ep_pc {
            let new_wc = wc + new_vars.len();
            out.push(((new_wc as u32) << 16) | (patched[cursor] & 0xffff));
            out.extend_from_slice(&patched[cursor + 1..cursor + wc]);
            for &(_, var_id, _) in &new_vars {
                out.push(var_id);
            }
        } else {
            out.extend_from_slice(&patched[cursor..cursor + wc]);
        }
        cursor += wc;
    }
    out
}
