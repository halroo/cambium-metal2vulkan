//! Convert GPU-written dispatches into Vulkan arguments and exact Metal grid regions.
//! One invocation owns one output. A range outside the batch never addresses a record
//! outside the batch. No count written to an indirect command exceeds the profile's limits.

use super::{k32, word};
use crate::lower::dispatch::{NOMINAL_AXIS_BITS, NONUNIFORM};
use crate::memory::roots::k64;
use crate::pipeline::{IndirectDispatchLayout as Layout, PushField};
use crate::spirv::builder::constructs::{ArmEnd, ArmFn};
use crate::spirv::builder::{FunctionBuilder, ModuleBuilder};
use crate::spirv::error::BResult;
use crate::spirv::ids::{TypeId, Value};
use crate::spirv::ir::{
    BinOp, ConvOp, ExecMode, ExecModel, IoDir, MemAccess, Scope, Semantics, Type, TypedModule,
};

/// Parameter block of [`OwnKernel::DispatchExecution`](super::OwnKernel::DispatchExecution).
/// Dispatch `count.div_ceil(WIDTH)` workgroups along x, one along y and z. The block starts
/// at a multiple of 16 and holds the header followed by one output per input. After a barrier
/// from compute writes to indirect and shader reads, output i starts with the three words of
/// `VkDispatchIndirectCommand`, a status word, then the 32-byte Metal dispatch region.
/// Grid dimensions count threads in the region even for a dispatch of threadgroups.
#[derive(Clone, Copy, Debug)]
pub struct DispatchExecution;

impl DispatchExecution {
    /// A u32 in the header, initially zero. The kernel sets it to one on any fault.
    /// Read it only after execution completes, with compute writes visible to the host.
    pub const FAULT_AT: u32 = 28;
    /// Commands processed per workgroup.
    pub const WIDTH: u32 = 64;
    /// Byte offset of the status within one output. Zero for success, reset, empty and excluded
    /// commands. One means an invalid local size or a grid outside the representable limits.
    /// Report such an execution as failed. Its indirect arguments and region are zero.
    pub const STATUS_AT: u32 = 12;
    /// Byte offset of the dispatch region within one output.
    pub const REGION_AT: u32 = 16;
    /// Bytes per output record.
    pub const STRIDE: u32 = 48;
    /// Offset of output `i`, or the block size for `i == count`.
    pub fn output(i: u32) -> u64 {
        32 + u64::from(i) * u64::from(Self::STRIDE)
    }

    /// Make a header for `count` records starting at `first` in the compute ICB at `records`
    /// (its header address). The batch must lie entirely within the ICB. A nonzero `range`
    /// addresses two four-byte aligned u32s (location, length) selecting commands by their
    /// absolute indices. Zero selects the whole batch. `maximum` is the executing pipeline's
    /// maximum total threads per threadgroup.
    pub fn header(records: u64, range: u64, first: u32, count: u32, maximum: u32) -> [u8; 32] {
        let mut bytes = [0; 32];
        bytes[..8].copy_from_slice(&records.to_le_bytes());
        bytes[8..16].copy_from_slice(&range.to_le_bytes());
        bytes[16..20].copy_from_slice(&first.to_le_bytes());
        bytes[20..24].copy_from_slice(&count.to_le_bytes());
        bytes[24..28].copy_from_slice(&maximum.to_le_bytes());
        bytes
    }
}

fn address(fb: &mut FunctionBuilder<'_>, ty: TypeId, base: Value, offset: u64) -> BResult<Value> {
    let offset = k64(fb, offset)?;
    let at = fb.binary(BinOp::IAdd, base, offset)?;
    let place = fb.device_place_read_only(at, ty)?;
    fb.load(
        place,
        MemAccess {
            aligned: Some(8),
            ..MemAccess::default()
        },
    )
}

/// Address arithmetic stays wide even for a batch starting beyond the first 4 GiB.
fn record(
    fb: &mut FunctionBuilder<'_>,
    ty: TypeId,
    base: Value,
    index: Value,
    start: u64,
    stride: u32,
) -> BResult<Value> {
    let index = fb.convert(ConvOp::UConvert, index, ty)?;
    let stride = k64(fb, u64::from(stride))?;
    let offset = fb.binary(BinOp::IMul, index, stride)?;
    let start = k64(fb, start)?;
    let head = fb.binary(BinOp::IAdd, base, start)?;
    fb.binary(BinOp::IAdd, head, offset)
}

pub(super) fn prepare(limits: [u32; 3]) -> BResult<TypedModule> {
    use BinOp::*;
    let mut mb = ModuleBuilder::new();
    let u32_ = mb.ty(Type::Int {
        width: 32,
        signed: false,
    })?;
    let u64_ = mb.ty(Type::Int {
        width: 64,
        signed: false,
    })?;
    let uvec3 = mb.ty(Type::Vector { elem: u32_, len: 3 })?;
    let void = mb.ty(Type::Void)?;
    let field = mb.push_member(PushField::ArgumentTableAddress, u64_, 0)?;
    let push = mb.push_global()?;
    let invocation = mb.builtin(crate::spv::BuiltIn::GlobalInvocationId, IoDir::Input, uvec3)?;
    let mut fb = mb.function(void)?;
    let base = fb.module().global_value(push)?;
    let member = k32(&mut fb, field.index)?;
    let at = fb.access_chain(base, &[member])?;
    let block = fb.load(at, MemAccess::default())?;
    let id = fb.module().global_value(invocation)?;
    let id = fb.load(id, MemAccess::default())?;
    let i = fb.composite_extract(id, &[0])?;
    let count = word(&mut fb, u32_, block, 20)?;
    let past = fb.binary(UGreaterThanEqual, i, count)?;
    let leave: ArmFn<'_, ()> = Box::new(|fb, _| {
        fb.ret(None)?;
        Ok(ArmEnd::Exits)
    });
    fb.if_(&mut (), past, leave, None)?;

    let records = address(&mut fb, u64_, block, 0)?;
    let range = address(&mut fb, u64_, block, 8)?;
    let first = word(&mut fb, u32_, block, 16)?;
    let maximum = word(&mut fb, u32_, block, 24)?;
    let index = fb.binary(IAdd, first, i)?;
    // The header's first and count double as the direct range. The subtraction test
    // handles a GPU range whose exclusive end would overflow a u32.
    let nil = k64(&mut fb, 0)?;
    let direct = fb.binary(IEqual, range, nil)?;
    let offset = k64(&mut fb, 16)?;
    let batch = fb.binary(IAdd, block, offset)?;
    let range = fb.select(direct, batch, range)?;
    let location = word(&mut fb, u32_, range, 0)?;
    let length = word(&mut fb, u32_, range, 4)?;
    let after = fb.binary(UGreaterThanEqual, index, location)?;
    let relative = fb.binary(ISub, index, location)?;
    let inside = fb.binary(ULessThan, relative, length)?;
    let mut active = fb.binary(LogicalAnd, after, inside)?;
    let src = record(
        &mut fb,
        u64_,
        records,
        index,
        Layout::command(0),
        Layout::STRIDE,
    )?;
    let dst = record(
        &mut fb,
        u64_,
        block,
        i,
        DispatchExecution::output(0),
        DispatchExecution::STRIDE,
    )?;
    let zero = k32(&mut fb, 0)?;
    let one = k32(&mut fb, 1)?;
    let unit = word(&mut fb, u32_, src, Layout::EXACT_AT)?;
    let exact = fb.binary(IEqual, unit, one)?;
    let mut valid = fb.binary(ULessThanEqual, unit, one)?;
    let mut output = [zero; (DispatchExecution::STRIDE / 4) as usize];
    let mut packed = zero;
    let mut volume = one;
    let bound = k32(&mut fb, 1 << NOMINAL_AXIS_BITS)?;
    for (axis, limit) in limits.into_iter().enumerate() {
        let k = axis as u32;
        let size = word(&mut fb, u32_, src, 4 * k)?;
        let local = word(&mut fb, u32_, src, Layout::LOCAL_AT + 4 * k)?;
        let nonempty = fb.binary(INotEqual, size, zero)?;
        active = fb.binary(LogicalAnd, active, nonempty)?;
        let encoded = fb.binary(ISub, local, one)?;
        let fits = fb.binary(ULessThan, encoded, bound)?;
        valid = fb.binary(LogicalAnd, valid, fits)?;
        // Select a safe divisor even for reset records. The three bounded factors
        // also make the product fit in 30 bits of magnitude.
        let local = fb.select(fits, local, one)?;
        volume = fb.binary(IMul, volume, local)?;
        let shift = k32(&mut fb, k * NOMINAL_AXIS_BITS)?;
        let bits = fb.binary(ShiftLeftLogical, encoded, shift)?;
        packed = fb.binary(BitwiseOr, packed, bits)?;
        let last = fb.binary(ISub, size, one)?;
        let quotient = fb.binary(UDiv, last, local)?;
        let rounded = fb.binary(IAdd, quotient, one)?;
        let groups = fb.select(exact, rounded, size)?;
        let limit = k32(&mut fb, limit)?;
        let fits = fb.binary(ULessThanEqual, groups, limit)?;
        valid = fb.binary(LogicalAnd, valid, fits)?;
        let product = fb.binary(IMul, size, local)?;
        let largest = k32(&mut fb, u32::MAX)?;
        let room = fb.binary(UDiv, largest, local)?;
        let fits = fb.binary(ULessThanEqual, size, room)?;
        let representable = fb.binary(LogicalOr, exact, fits)?;
        valid = fb.binary(LogicalAnd, valid, representable)?;
        output[axis] = groups;
        output[8 + axis] = fb.select(exact, size, product)?;
    }
    let fits = fb.binary(ULessThanEqual, volume, maximum)?;
    let valid = fb.binary(LogicalAnd, valid, fits)?;
    let run = fb.binary(LogicalAnd, active, valid)?;
    let fault = fb.select(valid, zero, one)?;
    let status = fb.select(active, fault, zero)?;
    // A single completion check per batch. Only faults contend for this word.
    let failed = fb.binary(INotEqual, status, zero)?;
    let mark: ArmFn<'_, ()> = Box::new(move |fb, _| {
        let offset = k64(fb, u64::from(DispatchExecution::FAULT_AT))?;
        let at = fb.binary(IAdd, block, offset)?;
        let place = fb.device_place(at, u32_)?;
        fb.atomic_store(place, Scope::Device, Semantics::RELAXED, one)?;
        Ok(ArmEnd::FallThrough(Vec::new()))
    });
    fb.if_(&mut (), failed, mark, None)?;
    output[7] = packed;
    let flag = k32(&mut fb, NONUNIFORM)?;
    output[11] = fb.select(exact, flag, zero)?;
    for (n, value) in output.into_iter().enumerate() {
        let offset = n as u32 * 4;
        let value = if offset == DispatchExecution::STATUS_AT {
            status
        } else {
            fb.select(run, value, zero)?
        };
        let offset = k64(&mut fb, u64::from(offset))?;
        let to = fb.binary(IAdd, dst, offset)?;
        let place = fb.device_place(to, u32_)?;
        fb.store(
            place,
            value,
            MemAccess {
                aligned: Some(4),
                ..MemAccess::default()
            },
        )?;
    }
    fb.ret(None)?;
    let f = fb.finish()?;
    mb.entry(
        ExecModel::GLCompute,
        f,
        vec![ExecMode::LocalSize {
            x: DispatchExecution::WIDTH,
            y: 1,
            z: 1,
        }],
    )?;
    mb.finalize()
}

#[cfg(test)]
mod tests {
    use super::{prepare, DispatchExecution as D, Layout};
    use crate::lower::dispatch::{nonuniform_region_bytes, region_bytes};
    use crate::pipeline::{own_kernel, OwnKernel};
    use crate::spirv::interp::{run, Buffer, Config, Resources};

    fn words(values: &[u32]) -> Vec<u8> {
        values.iter().flat_map(|v| v.to_le_bytes()).collect()
    }

    /// The whole block including poisoned tail bytes, an unaligned (modulo 8) GPU
    /// range, a nonzero batch start and the last partial workgroup.
    #[test]
    fn dispatch_arguments_and_regions_follow_the_selected_records() {
        let module = prepare([65535, 17, u32::MAX]).expect("dispatch preparation");
        const BLOCK: u64 = 0x1000_0000;
        const RECORDS: u64 = 0x2000_0000;
        const RANGE: u64 = 0x3000_0004;
        let count = D::WIDTH + 3;
        let mut commands = Layout::header(count + 2).to_vec();
        let mut results = Vec::new();
        for i in 0..count + 2 {
            let mut output = vec![0; D::STRIDE as usize];
            let (grid, local, unit, groups, threads) = match i % 10 {
                0 => ([3, 4, 2], [7, 5, 3], 0, [3, 4, 2], [21, 20, 6]),
                1 => ([16, 7, 2], [7, 5, 3], 1, [3, 2, 1], [16, 7, 2]),
                2 => ([0; 3], [0; 3], 0, [0; 3], [0; 3]),
                3 => (
                    [1, 1, u32::MAX],
                    [1, 1, 2],
                    1,
                    [1, 1, 1 << 31],
                    [1, 1, u32::MAX],
                ),
                4 => ([1, 18, 1], [1; 3], 0, [0; 3], [0; 3]),
                5 => ([1; 3], [1024, 1, 2], 0, [0; 3], [0; 3]),
                6 => ([1; 3], [1, 0, 1], 1, [0; 3], [0; 3]),
                7 => ([1, 1, u32::MAX], [1, 1, 2], 0, [0; 3], [0; 3]),
                8 => ([1; 3], [1; 3], 2, [0; 3], [0; 3]),
                _ => ([1; 3], [1024, 1, 1], 0, [1; 3], [1024, 1, 1]),
            };
            commands.extend(words(&grid));
            commands.extend(words(&local));
            commands.extend(words(&[unit, 0]));
            if groups != [0; 3] {
                output[..12].copy_from_slice(&words(&groups));
                let region = if unit == 1 {
                    nonuniform_region_bytes([0; 3], threads, local)
                } else {
                    region_bytes([0; 3], threads, local)
                };
                output[D::REGION_AT as usize..].copy_from_slice(&region.unwrap());
            } else if grid != [0; 3] {
                output[D::STATUS_AT as usize] = 1;
            }
            results.push(output);
        }
        for range in [
            None,
            Some((4, 12)),
            Some((63, u32::MAX)),
            Some((9, 0)),
            Some((u32::MAX, 9)),
        ] {
            let header = D::header(RECORDS, range.map_or(0, |_| RANGE), 2, count, 1024);
            let mut block = header.to_vec();
            block.resize(D::output(count + 1) as usize, 0xa5);
            let mut expected = block.clone();
            for i in 0..count {
                let at = D::output(i) as usize;
                let selected = range
                    .is_none_or(|(start, len)| (i + 2).checked_sub(start).is_some_and(|p| p < len));
                let dst = &mut expected[at..at + D::STRIDE as usize];
                if selected {
                    dst.copy_from_slice(&results[(i + 2) as usize]);
                } else {
                    dst.fill(0);
                }
            }
            if expected[32..D::output(count) as usize]
                .as_chunks::<{ D::STRIDE as usize }>()
                .0
                .iter()
                .any(|r| r[D::STATUS_AT as usize] != 0)
            {
                expected[D::FAULT_AT as usize] = 1;
            }
            let buffer = |address, bytes| Buffer {
                slot: None,
                address: Some(address),
                bytes,
            };
            let mut buffers = vec![buffer(BLOCK, block), buffer(RECORDS, commands.clone())];
            if let Some((start, len)) = range {
                buffers.push(buffer(RANGE, words(&[start, len])));
            }
            let resources = Resources {
                buffers,
                push: BLOCK.to_le_bytes().to_vec(),
                spec: Default::default(),
            };
            let config = Config {
                workgroups: [count.div_ceil(D::WIDTH), 1, 1],
                ..Config::default()
            };
            let out = run(&module, &config, resources).expect("the preparation");
            assert_eq!(out.buffers[1], commands);
            assert_eq!(out.buffers[0], expected, "range {range:?}");
        }
    }

    #[test]
    fn dispatch_preparation_is_valid_on_every_committed_profile() {
        let profiles = crate::spirv::testing::committed_profiles().expect("the profiles");
        assert!(!profiles.is_empty());
        for (stem, profile) in &profiles {
            let module =
                prepare(profile.limits().max_compute_work_group_count).expect("the kernel");
            if let Err(e) = crate::spirv::testing::check_valid(module, profile) {
                panic!("{stem}: {e}");
            }
            own_kernel(OwnKernel::DispatchExecution, profile)
                .unwrap_or_else(|e| panic!("{stem}: {e}"));
        }
    }
}
