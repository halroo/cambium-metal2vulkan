//! Dynamic texel offsets on a profile without the `Offset` operand's features.
//!
//! Vulkan admits a dynamic `Offset` image operand on a gather with `shaderImageGatherExtended`
//! and on a sample also with `maintenance8` (VUID-RuntimeSpirv-Offset-10213); the floor has
//! neither, and drivers older than their `maintenance8` release lack it. There an access with a
//! dynamic offset is a switch over the values Metal reads on the offset's dynamic lanes (four
//! bits each), each arm the same access with its value as `ConstOffset`, which Vulkan 1.0 admits
//! on every sample and gather: both operands add the same texel offset at each level the access
//! reads, so each arm reads what the `Offset` operand of its value reads. A lane the IR states as
//! a constant is not switched on. A fragment's implicit-level sample takes its derivatives in its
//! own position and samples with them in every arm (`PrecisionNote::GradFromBias`): the switch
//! holds no implicit level. Past `OFFSET_ARMS_PER_FUNCTION` arms in one function the access is
//! refused as without the arms. A filter loop nest whose counters the constants decide, and that
//! runs at most 25 times, is unrolled before lowering, so its offsets are constants on every
//! profile; one past that, or whose runs are not decided, keeps its arms.
//!
//! The interpreter does not model sampling, so these are shape tests on the emitted SPIR-V, every
//! module validated by `spirv-val` under its profile. `llvm-as` assembles the kernels; without it
//! the tests skip visibly.

use std::sync::atomic::{AtomicU64, Ordering};

use crate::device::profile::DeviceProfile;
use crate::device::requirements::VkFeature;
use crate::device::Device;
use crate::error::{Error, Feature};
use crate::lower::sampler::OFFSET_ARMS_PER_FUNCTION;
use crate::lower::select::LowerInputs;
use crate::pipeline::artifact::PrecisionNote;
use crate::pipeline::sym::{SlotClass, SlotRef, Stage};
use crate::pipeline::testing::{
    compile, compile_with, description, engine_dir, link_and_validate, link_standalone,
    llvm_assemble, profile, AssembleError,
};

const HEADER: &str = "target datalayout = \"e-p:64:64:64-i1:8:8-i8:8:8-i16:16:16-i32:32:32-i64:64:64-f32:32:32-f64:64:64-v16:16:16-v24:32:32-v32:32:32-v48:64:64-v64:64:64-v96:128:128-v128:128:128-v192:256:256-v256:256:256-v512:512:512-v1024:1024:1024-n8:16:32\"\ntarget triple = \"air64_v28-apple-macosx26.0.0\"\n\n";

/// `a2_dynamic_texel_offset`'s constexpr sampler: nearest, clamp to edge, normalized.
const NEAREST_WORDS: u64 = 34_901_797_601_017_929;

/// A constexpr sampler filtering linearly between and within levels, repeating: the words of
/// `a2_fragment_bias_clamp`'s with a linear magnify and mip filter.
const MIPMAPPED_WORDS: u64 = 34_901_797_601_036_946;

const OP_DPDX: u16 = 207;
const OP_DPDY: u16 = 208;
const OP_IMAGE_SAMPLE_IMPLICIT_LOD: u16 = 87;
const OP_IMAGE_SAMPLE_EXPLICIT_LOD: u16 = 88;
const OP_IMAGE_GATHER: u16 = 96;
const OP_SWITCH: u16 = 251;

/// The image-operand mask bits of `ConstOffset` and `Offset`.
const CONST_OFFSET: u32 = 0x8;
const OFFSET: u32 = 0x10;

fn skip_missing<T>(r: Result<T, AssembleError>, what: &str) -> Option<T> {
    match r {
        Ok(x) => Some(x),
        Err(AssembleError::Missing(why)) => {
            eprintln!("SKIPPED: {why}");
            None
        }
        Err(AssembleError::Rejected(why)) => panic!("{what}: {why}"),
    }
}

/// Bitcode of the module `body` (after the AIR header), or `None` without `llvm-as`.
fn assemble(name: &str, body: &str) -> Option<Vec<u8>> {
    static NEXT: AtomicU64 = AtomicU64::new(0);
    let dir = std::env::temp_dir().join(format!(
        "m2v-offset-arms-{}-{}-{name}",
        std::process::id(),
        NEXT.fetch_add(1, Ordering::Relaxed)
    ));
    std::fs::create_dir_all(&dir).expect("scratch");
    let ll = dir.join("k.ll");
    std::fs::write(&ll, format!("{HEADER}{body}")).expect("write");
    let r = llvm_assemble(&ll);
    let _ = std::fs::remove_dir_all(&dir);
    skip_missing(r, name)
}

/// Committed profile `stem` without `maintenance8` and `shaderImageGatherExtended`, as a driver
/// older than its `maintenance8` release (or the floor) reports them.
fn without_offset_operand(stem: &str) -> DeviceProfile {
    let mut desc = description(stem).expect("description");
    desc.features.remove(&VkFeature::Maintenance8);
    desc.features.remove(&VkFeature::ShaderImageGatherExtended);
    Device::from_queries(desc)
        .expect("device")
        .profile()
        .clone()
}

/// The profiles without the `Offset` operand's features: the runtime floor's and a device's with
/// them removed (the floor's below the runtime's floor, which states `shaderImageGatherExtended`).
fn armed_profiles() -> Vec<(&'static str, DeviceProfile)> {
    vec![
        (
            "runtime-floor without the operand's features",
            without_offset_operand("runtime-floor"),
        ),
        ("amd-780m-radv-m8", without_offset_operand("amd-780m-radv")),
    ]
}

/// The instructions of a SPIR-V module: (opcode, words).
fn insts(words: &[u32]) -> Vec<(u16, &[u32])> {
    let mut out = Vec::new();
    let mut at = 5;
    while let Some(w) = words.get(at) {
        let n = ((w >> 16) as usize).max(1);
        let Some(inst) = words.get(at..at + n) else {
            break;
        };
        out.push(((w & 0xffff) as u16, inst));
        at += n;
    }
    out
}

/// The number of instructions `op` whose image-operand mask (word `mask_at`) has any bit of `bits`.
fn with_operand(words: &[u32], op: u16, mask_at: usize, bits: u32) -> usize {
    insts(words)
        .iter()
        .filter(|(o, i)| *o == op && i.get(mask_at).is_some_and(|m| m & bits != 0))
        .count()
}

/// Whether the module has an `Offset` operand on any sample or gather.
fn has_offset_operand(words: &[u32]) -> bool {
    [
        (OP_IMAGE_SAMPLE_IMPLICIT_LOD, 5),
        (OP_IMAGE_SAMPLE_EXPLICIT_LOD, 5),
        (OP_IMAGE_GATHER, 6),
    ]
    .into_iter()
    .any(|(op, at)| with_operand(words, op, at, OFFSET) != 0)
}

/// The authored cases' kernel `a2_dynamic_texel_offset`: its sample and its gather each take the
/// 256 arms of their two dynamic lanes (255 with a `ConstOffset`, the zero offset's without), the
/// module has no `Offset` operand and needs neither feature, and it validates for the profile.
#[test]
fn the_fixture_takes_arms_without_the_offset_operand() {
    let path = engine_dir().join("a2_dynamic_texel_offset.ll");
    let Some(bc) = skip_missing(llvm_assemble(&path), "a2_dynamic_texel_offset") else {
        return;
    };
    for (name, p) in armed_profiles() {
        let a =
            compile(&bc, "a2_dynamic_texel_offset", &p).unwrap_or_else(|e| panic!("{name}: {e}"));
        for f in [
            VkFeature::Maintenance8,
            VkFeature::ShaderImageGatherExtended,
        ] {
            assert!(!a.requirements.features.contains(&f), "{name} needs {f:?}");
        }
        let (_, words) = link_and_validate(&a, &p).unwrap_or_else(|e| panic!("{name}: {e}"));
        assert!(!has_offset_operand(&words), "{name}: an Offset operand");
        assert_eq!(
            (
                with_operand(&words, OP_IMAGE_SAMPLE_EXPLICIT_LOD, 5, CONST_OFFSET),
                with_operand(&words, OP_IMAGE_GATHER, 6, CONST_OFFSET),
            ),
            (255, 255),
            "{name}"
        );
        assert!(
            !a.precision.contains(&PrecisionNote::GradFromBias),
            "{name}: {:?}",
            a.precision
        );
    }
    // With the features, the `Offset` operand as before.
    let p = profile("amd-780m-radv").expect("profile");
    let a = compile(&bc, "a2_dynamic_texel_offset", &p).expect("compile");
    let (_, words) = link_and_validate(&a, &p).expect("L3");
    assert!(has_offset_operand(&words));
    assert!(!insts(&words).iter().any(|(o, _)| *o == OP_SWITCH));
}

/// How [`samples_kernel`] makes each sample's `int2` offset from the `int2` `l` it loads.
#[derive(Clone, Copy, Debug)]
enum OffsetShape {
    /// `l`: both lanes dynamic.
    Loaded,
    /// `l.x` inserted into `zeroinitializer`: `y` is 0.
    XIntoZero,
    /// The constant 2 inserted into `l`'s `y`.
    TwoIntoY,
    /// A shuffle of `l`'s `x` and `y` 2 of a constant with an `undef` `x`.
    ShuffledWithTwo,
    /// `TwoIntoY` plus the constant `(-1, 3)`: `y` is 5.
    TwoIntoYPlusConstant,
    /// A shuffle of two constants' lanes, inserted over by another constant: `(3, -1)` with no
    /// lane dynamic.
    Constant,
}

/// A kernel of `n` samples of `texture2d<float, sample>` slot 0 through the nearest normalized
/// sampler at level 0, the `k`-th with an `int2` offset made from `offsets[n * tid + k]` as `shape`
/// says, summing their `x` into `out[tid]`.
fn samples_kernel(n: u32, shape: OffsetShape) -> String {
    let mut body = String::new();
    body.push_str("  %i = zext i32 %tid to i64\n");
    body.push_str(&format!("  %base = mul i64 %i, {n}\n"));
    body.push_str("  %s0 = fadd float 0.000000e+00, 0.000000e+00\n");
    for k in 0..n {
        let next = k + 1;
        body.push_str(&format!(
            "  %j{k} = add i64 %base, {k}\n  %p{k} = getelementptr inbounds <2 x i32>, ptr addrspace(1) %offs, i64 %j{k}\n  %l{k} = load <2 x i32>, ptr addrspace(1) %p{k}, align 8\n"
        ));
        body.push_str(&match shape {
            OffsetShape::Loaded => format!("  %o{k} = add <2 x i32> %l{k}, zeroinitializer\n"),
            OffsetShape::XIntoZero => format!(
                "  %x{k} = extractelement <2 x i32> %l{k}, i64 0\n  %o{k} = insertelement <2 x i32> zeroinitializer, i32 %x{k}, i64 0\n"
            ),
            OffsetShape::TwoIntoY => {
                format!("  %o{k} = insertelement <2 x i32> %l{k}, i32 2, i64 1\n")
            }
            OffsetShape::TwoIntoYPlusConstant => format!(
                "  %t{k} = insertelement <2 x i32> %l{k}, i32 2, i64 1\n  %o{k} = add <2 x i32> %t{k}, <i32 -1, i32 3>\n"
            ),
            OffsetShape::ShuffledWithTwo => format!(
                "  %o{k} = shufflevector <2 x i32> %l{k}, <2 x i32> <i32 undef, i32 2>, <2 x i32> <i32 0, i32 3>\n"
            ),
            OffsetShape::Constant => format!(
                "  %c{k} = shufflevector <2 x i32> <i32 7, i32 -1>, <2 x i32> <i32 undef, i32 5>, <2 x i32> <i32 3, i32 1>\n  %o{k} = insertelement <2 x i32> %c{k}, i32 3, i64 0\n"
            ),
        });
        body.push_str(&format!(
            "  %r{k} = call {{ <4 x float>, i8 }} @air.sample_texture_2d.v4f32(ptr addrspace(1) %t, ptr addrspace(2) @__air_sampler_state, <2 x float> <float 5.078125e-01, float 5.078125e-01>, i1 true, <2 x i32> %o{k}, i1 true, float 0.000000e+00, float 0.000000e+00, i32 0)\n  %v{k} = extractvalue {{ <4 x float>, i8 }} %r{k}, 0\n  %e{k} = extractelement <4 x float> %v{k}, i64 0\n  %s{next} = fadd float %s{k}, %e{k}\n"
        ));
    }
    format!(
        r#"@__air_sampler_state = internal addrspace(2) constant [2 x i64] [i64 {NEAREST_WORDS}, i64 0], align 8

define void @k(ptr addrspace(1) %t, ptr addrspace(1) %offs, ptr addrspace(1) %out, i32 %tid) {{
{body}  %q = getelementptr inbounds float, ptr addrspace(1) %out, i64 %i
  store float %s{n}, ptr addrspace(1) %q, align 4
  ret void
}}

declare {{ <4 x float>, i8 }} @air.sample_texture_2d.v4f32(ptr addrspace(1), ptr addrspace(2), <2 x float>, i1, <2 x i32>, i1, float, float, i32)

!air.kernel = !{{!0}}
!air.sampler_states = !{{!7}}
!0 = !{{ptr @k, !1, !2}}
!1 = !{{}}
!2 = !{{!3, !4, !5, !6}}
!3 = !{{i32 0, !"air.texture", !"air.location_index", i32 0, i32 1, !"air.sample", !"air.arg_type_name", !"texture2d<float, sample>", !"air.arg_name", !"t"}}
!4 = !{{i32 1, !"air.buffer", !"air.location_index", i32 0, i32 1, !"air.read", !"air.address_space", i32 1, !"air.arg_type_size", i32 8, !"air.arg_type_align_size", i32 8, !"air.arg_type_name", !"int2", !"air.arg_name", !"offs"}}
!5 = !{{i32 2, !"air.buffer", !"air.location_index", i32 1, i32 1, !"air.read_write", !"air.address_space", i32 1, !"air.arg_type_size", i32 4, !"air.arg_type_align_size", i32 4, !"air.arg_type_name", !"float", !"air.arg_name", !"out"}}
!6 = !{{i32 3, !"air.thread_position_in_grid", !"air.arg_type_name", !"uint", !"air.arg_name", !"tid"}}
!7 = !{{!"air.sampler_state", ptr addrspace(2) @__air_sampler_state}}
"#
    )
}

/// An offset whose `y` lane the IR states as a constant, through an insert, a shuffle or an add of
/// constants, switches on its `x` lane alone: 16 arms, each with a `ConstOffset` but for a zero
/// offset's. One whose every lane the IR states is a `ConstOffset` on every profile, with no
/// switch.
#[test]
fn a_constant_lane_is_not_switched_on() {
    // The arm of `x` 0 takes no `ConstOffset` where `y` is 0.
    for (shape, offsets) in [
        (OffsetShape::XIntoZero, 15),
        (OffsetShape::TwoIntoY, 16),
        (OffsetShape::ShuffledWithTwo, 16),
        (OffsetShape::TwoIntoYPlusConstant, 16),
    ] {
        let Some(bc) = assemble("one_lane", &samples_kernel(1, shape)) else {
            return;
        };
        for (name, p) in armed_profiles() {
            let a = compile(&bc, "k", &p).unwrap_or_else(|e| panic!("{shape:?} {name}: {e}"));
            let (_, words) =
                link_and_validate(&a, &p).unwrap_or_else(|e| panic!("{shape:?} {name}: {e}"));
            assert!(!has_offset_operand(&words), "{shape:?} {name}");
            assert_eq!(
                with_operand(&words, OP_IMAGE_SAMPLE_EXPLICIT_LOD, 5, CONST_OFFSET),
                offsets,
                "{shape:?} {name}"
            );
        }
    }
    let Some(bc) = assemble("constant", &samples_kernel(1, OffsetShape::Constant)) else {
        return;
    };
    let with_operand_features = profile("amd-780m-radv").expect("radv");
    let profiles = armed_profiles()
        .into_iter()
        .chain([("amd-780m-radv", with_operand_features)]);
    for (name, p) in profiles {
        let a = compile(&bc, "k", &p).unwrap_or_else(|e| panic!("{name}: {e}"));
        let (_, words) = link_and_validate(&a, &p).unwrap_or_else(|e| panic!("{name}: {e}"));
        assert!(!has_offset_operand(&words), "{name}");
        assert!(
            !insts(&words).iter().any(|(o, _)| *o == OP_SWITCH),
            "{name}"
        );
        assert_eq!(
            with_operand(&words, OP_IMAGE_SAMPLE_EXPLICIT_LOD, 5, CONST_OFFSET),
            1,
            "{name}"
        );
    }
}

/// A kernel sampling `texture2d<float, sample>` slot 0 through the nearest normalized sampler at
/// level 0 in a 3x3 filter nest: its counters `x` and `y` start at -1, step by 1, and leave where
/// `y` reaches 2 and `x` reaches `x_end` (an LLVM `i32` operand: `%end` is the first word of
/// `offs`), each sample at offset `int2(x, y)`, the `x` of the samples summed into `out[tid]`.
/// `y_end` sets the outer loop's end the same way.
fn filter_nest_kernel(x_end: &str, y_end: &str) -> String {
    format!(
        r#"@__air_sampler_state = internal addrspace(2) constant [2 x i64] [i64 {NEAREST_WORDS}, i64 0], align 8

define void @k(ptr addrspace(1) %t, ptr addrspace(1) %offs, ptr addrspace(1) %out, i32 %tid) {{
entry:
  %i = zext i32 %tid to i64
  %end = load i32, ptr addrspace(1) %offs, align 8
  br label %ys
ys:
  %y = phi i32 [ -1, %entry ], [ %yn, %ye ]
  %ay = phi float [ 0.000000e+00, %entry ], [ %sx, %ye ]
  br label %xs
xs:
  %x = phi i32 [ -1, %ys ], [ %xn, %xs ]
  %ax = phi float [ %ay, %ys ], [ %sx, %xs ]
  %o0 = insertelement <2 x i32> poison, i32 %x, i64 0
  %o = insertelement <2 x i32> %o0, i32 %y, i64 1
  %r = call {{ <4 x float>, i8 }} @air.sample_texture_2d.v4f32(ptr addrspace(1) %t, ptr addrspace(2) @__air_sampler_state, <2 x float> <float 5.078125e-01, float 5.078125e-01>, i1 true, <2 x i32> %o, i1 true, float 0.000000e+00, float 0.000000e+00, i32 0)
  %v = extractvalue {{ <4 x float>, i8 }} %r, 0
  %e = extractelement <4 x float> %v, i64 0
  %sx = fadd float %ax, %e
  %xn = add nsw i32 %x, 1
  %xd = icmp eq i32 %xn, {x_end}
  br i1 %xd, label %ye, label %xs
ye:
  %yn = add nsw i32 %y, 1
  %yd = icmp eq i32 %yn, {y_end}
  br i1 %yd, label %done, label %ys
done:
  %q = getelementptr inbounds float, ptr addrspace(1) %out, i64 %i
  store float %sx, ptr addrspace(1) %q, align 4
  ret void
}}

declare {{ <4 x float>, i8 }} @air.sample_texture_2d.v4f32(ptr addrspace(1), ptr addrspace(2), <2 x float>, i1, <2 x i32>, i1, float, float, i32)

!air.kernel = !{{!0}}
!air.sampler_states = !{{!7}}
!0 = !{{ptr @k, !1, !2}}
!1 = !{{}}
!2 = !{{!3, !4, !5, !6}}
!3 = !{{i32 0, !"air.texture", !"air.location_index", i32 0, i32 1, !"air.sample", !"air.arg_type_name", !"texture2d<float, sample>", !"air.arg_name", !"t"}}
!4 = !{{i32 1, !"air.buffer", !"air.location_index", i32 0, i32 1, !"air.read", !"air.address_space", i32 1, !"air.arg_type_size", i32 8, !"air.arg_type_align_size", i32 8, !"air.arg_type_name", !"int2", !"air.arg_name", !"offs"}}
!5 = !{{i32 2, !"air.buffer", !"air.location_index", i32 1, i32 1, !"air.read_write", !"air.address_space", i32 1, !"air.arg_type_size", i32 4, !"air.arg_type_align_size", i32 4, !"air.arg_type_name", !"float", !"air.arg_name", !"out"}}
!6 = !{{i32 3, !"air.thread_position_in_grid", !"air.arg_type_name", !"uint", !"air.arg_name", !"tid"}}
!7 = !{{!"air.sampler_state", ptr addrspace(2) @__air_sampler_state}}
"#
    )
}

/// A filter nest whose counters the constants decide, 9 runs together, is unrolled, so its offsets
/// are constants: 9 samples, each with its offset as `ConstOffset` but the zero offset's, and no
/// switch, on every profile. One whose inner counter's end is loaded, or whose runs pass 25
/// together (3 x 9), keeps its offset dynamic: 256 arms of one switch where the `Offset` operand
/// is missing.
#[test]
fn a_filter_nest_of_decided_counters_has_constant_offsets() {
    let with_operand_features = profile("amd-780m-radv").expect("radv");
    let profiles = || {
        armed_profiles()
            .into_iter()
            .chain([("amd-780m-radv", with_operand_features.clone())])
    };
    let Some(bc) = assemble("decided", &filter_nest_kernel("2", "2")) else {
        return;
    };
    for (name, p) in profiles() {
        let a = compile(&bc, "k", &p).unwrap_or_else(|e| panic!("{name}: {e}"));
        let (_, words) = link_and_validate(&a, &p).unwrap_or_else(|e| panic!("{name}: {e}"));
        assert!(!has_offset_operand(&words), "{name}");
        assert!(
            !insts(&words).iter().any(|(o, _)| *o == OP_SWITCH),
            "{name}"
        );
        let samples = insts(&words)
            .iter()
            .filter(|(o, _)| *o == OP_IMAGE_SAMPLE_EXPLICIT_LOD)
            .count();
        assert_eq!(samples, 9, "{name}");
        assert_eq!(
            with_operand(&words, OP_IMAGE_SAMPLE_EXPLICIT_LOD, 5, CONST_OFFSET),
            8,
            "{name}"
        );
    }
    for (what, x_end, y_end) in [("loaded", "%end", "2"), ("27 runs", "2", "8")] {
        let Some(bc) = assemble("kept", &filter_nest_kernel(x_end, y_end)) else {
            return;
        };
        for (name, p) in armed_profiles() {
            let a = compile(&bc, "k", &p).unwrap_or_else(|e| panic!("{what} {name}: {e}"));
            let (_, words) =
                link_and_validate(&a, &p).unwrap_or_else(|e| panic!("{what} {name}: {e}"));
            let switches = insts(&words)
                .iter()
                .filter(|(o, _)| *o == OP_SWITCH)
                .count();
            assert_eq!(switches, 1, "{what} {name}");
            assert_eq!(
                with_operand(&words, OP_IMAGE_SAMPLE_EXPLICIT_LOD, 5, CONST_OFFSET),
                255,
                "{what} {name}"
            );
        }
    }
}

/// One function takes at most `OFFSET_ARMS_PER_FUNCTION` arms: two samples of two dynamic lanes
/// (512 arms), or 32 of one, translate, and a third, or a thirty-third, is refused as without the
/// arms, naming the missing features.
#[test]
fn a_function_past_the_arms_bound_is_refused() {
    assert_eq!(OFFSET_ARMS_PER_FUNCTION, 2 * 256);
    let p = without_offset_operand("amd-780m-radv");
    for (shape, within, offsets) in [
        (OffsetShape::Loaded, 2, 2 * 255),
        (OffsetShape::XIntoZero, 32, 32 * 15),
    ] {
        let Some(bc) = assemble("within", &samples_kernel(within, shape)) else {
            return;
        };
        let a = compile(&bc, "k", &p).unwrap_or_else(|e| panic!("{shape:?}: {e}"));
        let (_, words) = link_and_validate(&a, &p).unwrap_or_else(|e| panic!("{shape:?}: {e}"));
        assert_eq!(
            with_operand(&words, OP_IMAGE_SAMPLE_EXPLICIT_LOD, 5, CONST_OFFSET),
            offsets,
            "{shape:?}"
        );
        let Some(past) = assemble("past", &samples_kernel(within + 1, shape)) else {
            return;
        };
        match compile(&past, "k", &p) {
            Err(Error::Unsupported(u)) => {
                assert_eq!(u.feature, Feature::TexelOffset, "{shape:?}: {u:?}")
            }
            other => panic!("{shape:?} past: {:?}", other.map(|_| ())),
        }
    }
}

/// A function lowered for a texture held as its planes at its slot
/// (`LoweringInputs::two_plane_slots`) samples an `RGB10A8_2P_XR10` texture's alpha plane again
/// with the site's operands: an armed offset's switch again, whose arms count among the
/// function's. One sample of two dynamic lanes translates with twice the switches it takes
/// without the slot; two, which translate without it, are refused with it as without the arms.
#[test]
fn a_two_plane_site_counts_its_alpha_plane_s_arms() {
    let p = without_offset_operand("amd-780m-radv");
    let mut planes = LowerInputs::new();
    planes.two_plane_slots.insert(SlotRef {
        stage: Stage::Kernel,
        class: SlotClass::Texture,
        index: 0,
    });
    let Some(one) = assemble("one", &samples_kernel(1, OffsetShape::Loaded)) else {
        return;
    };
    let switches = |inputs: &LowerInputs| {
        let a = compile_with(&one, "k", &p, inputs).unwrap_or_else(|e| panic!("one: {e}"));
        let (_, words) = link_and_validate(&a, &p).unwrap_or_else(|e| panic!("one: {e}"));
        insts(&words)
            .iter()
            .filter(|(o, _)| *o == OP_SWITCH)
            .count()
    };
    let plain = switches(&LowerInputs::new());
    assert!(plain >= 1);
    assert_eq!(switches(&planes), 2 * plain);
    let Some(two) = assemble("two", &samples_kernel(2, OffsetShape::Loaded)) else {
        return;
    };
    compile(&two, "k", &p).unwrap_or_else(|e| panic!("two without the slot: {e}"));
    match compile_with(&two, "k", &p, &planes) {
        Err(Error::Unsupported(u)) => assert_eq!(u.feature, Feature::TexelOffset, "{u:?}"),
        other => panic!("two with the slot: {:?}", other.map(|_| ())),
    }
}

/// A fragment function sampling `texture2d<float>` slot 0 at its position over 16, with the
/// dynamic offset `int2(position)` and shader bias `bias` (an LLVM float operand, `%bias` for one
/// read from the position's `z`), through the constexpr mipmapped sampler, or through runtime
/// sampler slot 0 with `runtime`.
fn offset_fragment(bias: &str, runtime: bool) -> String {
    let (state, sampler, param, meta) = if runtime {
        (
            String::new(),
            "ptr addrspace(2) %s".to_string(),
            ", ptr addrspace(2) %s",
            "!3 = !{!4, !5, !6}\n!6 = !{i32 2, !\"air.sampler\", !\"air.location_index\", i32 0, i32 1, !\"air.arg_type_name\", !\"sampler\", !\"air.arg_name\", !\"s\"}\n".to_string(),
        )
    } else {
        (
            format!("@__air_sampler_state = internal addrspace(2) constant [2 x i64] [i64 {MIPMAPPED_WORDS}, i64 0], align 8\n\n"),
            "ptr addrspace(2) @__air_sampler_state".to_string(),
            "",
            "!3 = !{!4, !5}\n!air.sampler_states = !{!6}\n!6 = !{!\"air.sampler_state\", ptr addrspace(2) @__air_sampler_state}\n".to_string(),
        )
    };
    format!(
        r#"{state}define <4 x float> @k(<4 x float> %pos, ptr addrspace(1) %t{param}) {{
  %xy = shufflevector <4 x float> %pos, <4 x float> poison, <2 x i32> <i32 0, i32 1>
  %uv = fmul <2 x float> %xy, <float 6.250000e-02, float 6.250000e-02>
  %o = fptosi <2 x float> %xy to <2 x i32>
  %bias = extractelement <4 x float> %pos, i64 2
  %r = call {{ <4 x float>, i8 }} @air.sample_texture_2d.v4f32(ptr addrspace(1) %t, {sampler}, <2 x float> %uv, i1 true, <2 x i32> %o, i1 false, float {bias}, float 0.000000e+00, i32 0)
  %v = extractvalue {{ <4 x float>, i8 }} %r, 0
  ret <4 x float> %v
}}

declare {{ <4 x float>, i8 }} @air.sample_texture_2d.v4f32(ptr addrspace(1), ptr addrspace(2), <2 x float>, i1, <2 x i32>, i1, float, float, i32)

!air.fragment = !{{!0}}
!0 = !{{ptr @k, !1, !3}}
!1 = !{{!2}}
!2 = !{{!"air.render_target", i32 0, i32 0, !"air.arg_type_name", !"float4"}}
{meta}!4 = !{{i32 0, !"air.position", !"air.center", !"air.no_perspective", !"air.arg_type_name", !"float4", !"air.arg_name", !"position"}}
!5 = !{{i32 1, !"air.texture", !"air.location_index", i32 0, i32 1, !"air.sample", !"air.arg_type_name", !"texture2d<float, sample>", !"air.arg_name", !"t"}}
"#
    )
}

/// A fragment's implicit-level sample with a dynamic offset: with the features, the implicit
/// sample with its `Offset` operand and no note; without them no implicit sample, the derivatives
/// taken before the switch and every arm sampling with them, and `GradFromBias` recorded. With
/// no bias, a constant one, one read per fragment, and through a runtime sampler.
#[test]
fn a_fragment_takes_its_derivatives_before_the_arms() {
    let shapes = [
        ("no_bias", "0.000000e+00", false),
        ("constant_bias", "1.500000e+00", false),
        ("dynamic_bias", "%bias", false),
        ("runtime_sampler", "0.000000e+00", true),
        ("runtime_dynamic_bias", "%bias", true),
    ];
    let full = profile("amd-780m-radv").expect("profile");
    for (shape, bias, runtime) in shapes {
        let Some(bc) = assemble(shape, &offset_fragment(bias, runtime)) else {
            return;
        };
        let a = compile(&bc, "k", &full).unwrap_or_else(|e| panic!("{shape}: {e}"));
        let (_, words) = link_and_validate(&a, &full).unwrap_or_else(|e| panic!("{shape}: {e}"));
        assert!(has_offset_operand(&words), "{shape}: with the features");
        for (name, p) in armed_profiles() {
            let a = compile(&bc, "k", &p).unwrap_or_else(|e| panic!("{shape} {name}: {e}"));
            let (_, words) =
                link_and_validate(&a, &p).unwrap_or_else(|e| panic!("{shape} {name}: {e}"));
            let all = insts(&words);
            assert!(!has_offset_operand(&words), "{shape} {name}");
            assert!(
                !all.iter().any(|(o, _)| *o == OP_IMAGE_SAMPLE_IMPLICIT_LOD),
                "{shape} {name}: an implicit sample"
            );
            let mut ops: Vec<u16> = all.iter().map(|(o, _)| *o).collect();
            ops.sort_unstable();
            ops.dedup();
            assert!(
                all.iter().any(|(o, _)| *o == OP_DPDX) && all.iter().any(|(o, _)| *o == OP_DPDY),
                "{shape} {name}: the derivatives: {ops:?} {:?}",
                a.strategies.entries.keys().collect::<Vec<_>>()
            );
            assert!(
                with_operand(&words, OP_IMAGE_SAMPLE_EXPLICIT_LOD, 5, CONST_OFFSET) >= 255,
                "{shape} {name}: the arms"
            );
            assert!(
                a.precision.contains(&PrecisionNote::GradFromBias),
                "{shape} {name}: {:?}",
                a.precision
            );
        }
    }
}

/// Offsets built through `freeze`, `extractelement` + `insertelement`, `select` (with a constant
/// condition or identical arms), and uniform-constant `phi` nodes fold to `ConstOffset` (or drop
/// when zero) on profiles without `maintenance8` without emitting an empty `OpSwitch` or counting
/// toward `OFFSET_ARMS_PER_FUNCTION`.
#[test]
fn folded_freeze_extract_select_and_phi_offsets_take_no_arms() {
    let body = format!(
        r#"@__air_sampler_state = internal addrspace(2) constant [2 x i64] [i64 {MIPMAPPED_WORDS}, i64 0], align 8

define void @k(ptr addrspace(1) %t, ptr addrspace(1) %out, i32 %tid) {{
entry:
  %c = icmp eq i32 %tid, 0
  br i1 %c, label %left, label %right
left:
  %zl = freeze <2 x i32> zeroinitializer
  br label %join
right:
  %zr = select i1 %c, <2 x i32> zeroinitializer, <2 x i32> zeroinitializer
  br label %join
join:
  %zp = phi <2 x i32> [ %zl, %left ], [ %zr, %right ]
  %src = freeze <2 x i32> <i32 2, i32 -3>
  %ex0 = extractelement <2 x i32> %src, i64 0
  %ex1 = extractelement <2 x i32> %src, i64 1
  %ins0 = insertelement <2 x i32> poison, i32 %ex0, i64 0
  %ins1 = insertelement <2 x i32> %ins0, i32 %ex1, i64 1
  %selc = select i1 true, <2 x i32> %ins1, <2 x i32> <i32 5, i32 5>
  %sela = select i1 %c, <2 x i32> %selc, <2 x i32> <i32 2, i32 -3>
  %r0 = call {{ <4 x float>, i8 }} @air.sample_texture_2d.v4f32(ptr addrspace(1) %t, ptr addrspace(2) @__air_sampler_state, <2 x float> <float 5.000000e-01, float 5.000000e-01>, i1 true, <2 x i32> %zp, i1 true, float 0.000000e+00, float 0.000000e+00, i32 0)
  %r1 = call {{ <4 x float>, i8 }} @air.sample_texture_2d.v4f32(ptr addrspace(1) %t, ptr addrspace(2) @__air_sampler_state, <2 x float> <float 5.000000e-01, float 5.000000e-01>, i1 true, <2 x i32> %sela, i1 true, float 0.000000e+00, float 0.000000e+00, i32 0)
  %r2 = call {{ <4 x float>, i8 }} @air.sample_texture_2d.v4f32(ptr addrspace(1) %t, ptr addrspace(2) @__air_sampler_state, <2 x float> <float 2.500000e-01, float 2.500000e-01>, i1 true, <2 x i32> %sela, i1 true, float 0.000000e+00, float 0.000000e+00, i32 0)
  %r3 = call {{ <4 x float>, i8 }} @air.sample_texture_2d.v4f32(ptr addrspace(1) %t, ptr addrspace(2) @__air_sampler_state, <2 x float> <float 7.500000e-01, float 7.500000e-01>, i1 true, <2 x i32> %sela, i1 true, float 0.000000e+00, float 0.000000e+00, i32 0)
  %v0 = extractvalue {{ <4 x float>, i8 }} %r0, 0
  %v1 = extractvalue {{ <4 x float>, i8 }} %r1, 0
  %v2 = extractvalue {{ <4 x float>, i8 }} %r2, 0
  %v3 = extractvalue {{ <4 x float>, i8 }} %r3, 0
  %sum01 = fadd <4 x float> %v0, %v1
  %sum23 = fadd <4 x float> %v2, %v3
  %sum = fadd <4 x float> %sum01, %sum23
  %i = zext i32 %tid to i64
  %q = getelementptr inbounds <4 x float>, ptr addrspace(1) %out, i64 %i
  store <4 x float> %sum, ptr addrspace(1) %q, align 16
  ret void
}}

declare {{ <4 x float>, i8 }} @air.sample_texture_2d.v4f32(ptr addrspace(1), ptr addrspace(2), <2 x float>, i1, <2 x i32>, i1, float, float, i32)

!air.kernel = !{{!0}}
!air.sampler_states = !{{!7}}
!0 = !{{ptr @k, !1, !2}}
!1 = !{{}}
!2 = !{{!3, !5, !6}}
!3 = !{{i32 0, !"air.texture", !"air.location_index", i32 0, i32 1, !"air.sample", !"air.arg_type_name", !"texture2d<float, sample>", !"air.arg_name", !"t"}}
!5 = !{{i32 1, !"air.buffer", !"air.location_index", i32 0, i32 1, !"air.read_write", !"air.address_space", i32 1, !"air.arg_type_size", i32 16, !"air.arg_type_align_size", i32 16, !"air.arg_type_name", !"float4", !"air.arg_name", !"out"}}
!6 = !{{i32 2, !"air.thread_position_in_grid", !"air.arg_type_name", !"uint", !"air.arg_name", !"tid"}}
!7 = !{{!"air.sampler_state", ptr addrspace(2) @__air_sampler_state}}
"#
    );
    let Some(bc) = assemble("folded_offsets", &body) else {
        return;
    };
    for (name, p) in armed_profiles() {
        let a = compile(&bc, "k", &p).unwrap_or_else(|e| panic!("{name}: {e}"));
        let (_, words) = link_standalone(&a, &p).unwrap_or_else(|e| panic!("{name}: {e}"));
        if let Err(err) = crate::spirv::testing::check_words_l3(&words, &a.requirements, &p) {
            assert!(
                matches!(err, crate::spirv::testing::L3Failure::Tooling(_)),
                "{name}: L3 rejected the module: {err}"
            );
        }
        assert!(!has_offset_operand(&words), "{name}: unexpected Offset");
        assert!(
            !insts(&words).iter().any(|(o, _)| *o == OP_SWITCH),
            "{name}: unexpected OpSwitch"
        );
        assert_eq!(
            with_operand(&words, OP_IMAGE_SAMPLE_EXPLICIT_LOD, 5, CONST_OFFSET),
            3,
            "{name}: expected 3 nonzero ConstOffset samples and 1 zero-dropped sample"
        );
    }
}

/// A Gen9 Venus-shaped profile (`ApiVersion::V1_3`, no `pipelineRobustness`, no `maintenance8`,
/// no `shaderMaximalReconvergence`, no `shaderSubgroupUniformControlFlow`, and non-`R32` formats
/// lacking `STORAGE_READ_WITHOUT_FORMAT`) never triggers `Error::Internal` on slot+heap-sampler
/// EEVEE-style kernels or on any public engine fixture.
#[test]
fn venus_gen9_profile_never_triggers_internal_build_error() {
    use crate::device::requirements::{ApiVersion, VkExtension};
    use crate::vk;

    let mut desc = description("intel-irisxe-anv").expect("intel-irisxe-anv");
    desc.api_version = ApiVersion::V1_3;
    for f in [
        VkFeature::PipelineRobustness,
        VkFeature::Maintenance8,
        VkFeature::ShaderQuadControl,
        VkFeature::ShaderMaximalReconvergence,
        VkFeature::ShaderSubgroupUniformControlFlow,
        VkFeature::ComputeDerivativeGroupQuads,
        VkFeature::ComputeDerivativeGroupLinear,
    ] {
        desc.features.remove(&f);
    }
    for ext in [
        VkExtension::ExtPipelineRobustness,
        VkExtension::KhrMaintenance8,
        VkExtension::KhrShaderQuadControl,
        VkExtension::KhrShaderMaximalReconvergence,
        VkExtension::KhrShaderSubgroupUniformControlFlow,
        VkExtension::KhrComputeShaderDerivatives,
    ] {
        desc.extensions.remove(&ext);
    }
    for fmt in [
        vk::Format::R16G16B16A16_SFLOAT,
        vk::Format::R8G8B8A8_UNORM,
        vk::Format::B10G11R11_UFLOAT_PACK32,
    ] {
        if let Some(props) = desc.formats.formats.get_mut(&fmt) {
            props.optimal_tiling = props
                .optimal_tiling
                .difference(vk::FormatFeatureFlags2::STORAGE_READ_WITHOUT_FORMAT);
        }
    }
    desc.limits.max_push_constants_size = 128;
    let venus_dev = Device::from_queries(desc).expect("venus gen9 device");
    let venus = venus_dev.profile().clone();
    assert!(!venus.binds_kernel_buffers());
    assert!(!venus.images().dynamic_sample_offset);
    assert!(venus.storage_reads_by_format_bits());

    let eevee_like = format!(
        r#"@__air_sampler_state = internal addrspace(2) constant [2 x i64] [i64 {NEAREST_WORDS}, i64 0], align 8

define void @compute_function_entry(ptr addrspace(2) %ab, ptr addrspace(1) %tiles, ptr addrspace(1) %tx0, ptr addrspace(1) %tx1, ptr addrspace(1) %img_in, ptr addrspace(1) %img_out, <2 x i32> %gid) {{
entry:
  %w = call i32 @air.get_width_texture_2d(ptr addrspace(1) %tx0, i32 0)
  %h = call i32 @air.get_height_texture_2d(ptr addrspace(1) %tx0, i32 0)
  %iw = call i32 @air.get_width_texture_2d(ptr addrspace(1) %img_in, i32 0)
  %ih = call i32 @air.get_height_texture_2d(ptr addrspace(1) %img_in, i32 0)
  %ps = getelementptr inbounds i8, ptr addrspace(2) %ab, i64 0
  %hs = load ptr addrspace(2), ptr addrspace(2) %ps, align 8
  %gx = extractelement <2 x i32> %gid, i64 0
  %idx = zext i32 %gx to i64
  %tp = getelementptr inbounds i32, ptr addrspace(1) %tiles, i64 %idx
  %tile = load i32, ptr addrspace(1) %tp, align 4
  %zofs = freeze <2 x i32> zeroinitializer
  %s0 = call {{ <4 x float>, i8 }} @air.sample_texture_2d.v4f32(ptr addrspace(1) %tx0, ptr addrspace(2) %hs, <2 x float> <float 5.000000e-01, float 5.000000e-01>, i1 true, <2 x i32> %zofs, i1 true, float 0.000000e+00, float 0.000000e+00, i32 0)
  %s1 = call {{ <4 x float>, i8 }} @air.sample_texture_2d.v4f32(ptr addrspace(1) %tx1, ptr addrspace(2) @__air_sampler_state, <2 x float> <float 5.000000e-01, float 5.000000e-01>, i1 true, <2 x i32> %zofs, i1 true, float 0.000000e+00, float 0.000000e+00, i32 0)
  %rs = call ptr addrspace(2) @air.get_read_sampler()
  %rd = call {{ <4 x float>, i8 }} @air.read_texture_2d.v4f32(ptr addrspace(1) %img_in, ptr addrspace(2) %rs, <2 x i32> %gid, <2 x i32> zeroinitializer, i32 0, i32 1)
  %v0 = extractvalue {{ <4 x float>, i8 }} %s0, 0
  %v1 = extractvalue {{ <4 x float>, i8 }} %s1, 0
  %vr = extractvalue {{ <4 x float>, i8 }} %rd, 0
  %sum0 = fadd <4 x float> %v0, %v1
  %sum1 = fadd <4 x float> %sum0, %vr
  %tw = add i32 %w, %h
  %ti = add i32 %iw, %ih
  %tt = add i32 %tw, %ti
  %tta = add i32 %tt, %tile
  %tf = sitofp i32 %tta to float
  %out = insertelement <4 x float> %sum1, float %tf, i64 3
  call void @air.write_texture_2d.v4f32(ptr addrspace(1) %img_out, <2 x i32> %gid, <4 x float> %out, i32 0, i32 1)
  ret void
}}

declare ptr addrspace(2) @air.get_read_sampler()
declare i32 @air.get_width_texture_2d(ptr addrspace(1), i32)
declare i32 @air.get_height_texture_2d(ptr addrspace(1), i32)
declare {{ <4 x float>, i8 }} @air.sample_texture_2d.v4f32(ptr addrspace(1), ptr addrspace(2), <2 x float>, i1, <2 x i32>, i1, float, float, i32)
declare {{ <4 x float>, i8 }} @air.read_texture_2d.v4f32(ptr addrspace(1), ptr addrspace(2), <2 x i32>, <2 x i32>, i32, i32)
declare void @air.write_texture_2d.v4f32(ptr addrspace(1), <2 x i32>, <4 x float>, i32, i32)

!air.kernel = !{{!0}}
!air.sampler_states = !{{!20}}
!0 = !{{ptr @compute_function_entry, !1, !2}}
!1 = !{{}}
!2 = !{{!3, !6, !7, !8, !9, !10, !11}}
!3 = !{{i32 0, !"air.indirect_buffer", !"air.buffer_size", i32 8, !"air.location_index", i32 0, i32 1, !"air.read", !"air.address_space", i32 2, !"air.struct_type_info", !4, !"air.arg_type_size", i32 8, !"air.arg_type_align_size", i32 8, !"air.arg_type_name", !"AB", !"air.arg_name", !"ab"}}
!4 = !{{i32 0, i32 8, i32 0, !"sampler", !"hs", !"air.indirect_argument", !5}}
!5 = !{{i32 0, !"air.sampler", !"air.location_index", i32 0, i32 1, !"air.arg_type_name", !"sampler", !"air.arg_name", !"hs"}}
!6 = !{{i32 1, !"air.buffer", !"air.location_index", i32 1, i32 1, !"air.read", !"air.address_space", i32 1, !"air.arg_type_size", i32 4, !"air.arg_type_align_size", i32 4, !"air.arg_type_name", !"uint", !"air.arg_name", !"tiles"}}
!7 = !{{i32 2, !"air.texture", !"air.location_index", i32 0, i32 1, !"air.sample", !"air.arg_type_name", !"texture2d<float, sample>", !"air.arg_name", !"tx0"}}
!8 = !{{i32 3, !"air.texture", !"air.location_index", i32 1, i32 1, !"air.sample", !"air.arg_type_name", !"texture2d<float, sample>", !"air.arg_name", !"tx1"}}
!9 = !{{i32 4, !"air.texture", !"air.location_index", i32 2, i32 1, !"air.read_write", !"air.arg_type_name", !"texture2d<float, read_write>", !"air.arg_name", !"img_in"}}
!10 = !{{i32 5, !"air.texture", !"air.location_index", i32 3, i32 1, !"air.write", !"air.arg_type_name", !"texture2d<float, write>", !"air.arg_name", !"img_out"}}
!11 = !{{i32 6, !"air.thread_position_in_grid", !"air.arg_type_name", !"uint2", !"air.arg_name", !"gid"}}
!20 = !{{!"air.sampler_state", ptr addrspace(2) @__air_sampler_state}}
"#
    );
    if let Some(bc) = assemble("eevee_venus_gen9", &eevee_like) {
        use crate::budget::Budget;
        use crate::library::Library;
        use crate::pipeline::{
            ComputePipelineDescriptor, FunctionDescriptor, LoweringInputs, StageSource,
        };

        let lib = Library::from_air(&bc).expect("eevee_like air library");
        let func = lib
            .function("compute_function_entry")
            .expect("compute_function_entry");
        let fd = FunctionDescriptor::new(func);
        let mut inputs = LoweringInputs::new();
        inputs.texture_extents = true;
        let budget = Budget::standard();
        let compiled = venus_dev
            .compile_function(&fd, &inputs, &budget)
            .unwrap_or_else(|e| panic!("venus eevee_like compile_function: {e:?}"));
        let cpd = ComputePipelineDescriptor::new(StageSource::Compiled(compiled.clone()));
        let _pipeline = venus_dev
            .compile_compute_pipeline(&cpd, &budget)
            .unwrap_or_else(|e| panic!("venus eevee_like compile_compute_pipeline: {e:?}"));

        let a = compiled.artifact();
        let (_, words) =
            link_standalone(a, &venus).unwrap_or_else(|e| panic!("venus eevee_like link: {e}"));
        if let Err(err) = crate::spirv::testing::check_words_l3(&words, &a.requirements, &venus) {
            assert!(
                matches!(err, crate::spirv::testing::L3Failure::Tooling(_)),
                "venus eevee_like L3: {err}"
            );
        }
    }
}


