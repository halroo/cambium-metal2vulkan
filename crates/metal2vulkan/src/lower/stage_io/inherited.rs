//! Inherited indirect triangle draws. A command in the plain stream keeps the
//! instance arguments. An indexed command runs one vertex per list element,
//! fetching its index here before the shader or its attribute fetches run.

use super::{ArmEnd, ArmFn, BResult, BinOp::*, ConvOp, FunctionBuilder, MemAccess, SType, SValue};
use crate::memory::{leaf::k32, roots::k64};
use crate::pipeline::IndirectDrawLayout as Layout;
use crate::spirv::error::{BuildError, ControlRule};

fn read(fb: &mut FunctionBuilder<'_>, at: SValue, offset: u32, width: u8) -> BResult<SValue> {
    let off = k64(fb, u64::from(offset))?;
    let address = fb.binary(IAdd, at, off)?;
    let ty = fb.module().ty(SType::Int {
        width,
        signed: false,
    })?;
    let place = fb.device_place_read_only(address, ty)?;
    fb.load(
        place,
        MemAccess {
            aligned: Some(u32::from(width) / 8),
            ..MemAccess::default()
        },
    )
}

/// A generated sequence or direct draw reads only the original range. The
/// inherited marker instead names a pair of addresses, and DrawIndex selects
/// the command within this multi-draw.
pub(super) fn arguments(
    fb: &mut FunctionBuilder<'_>,
    range: SValue,
    sequence: SValue,
    draw: SValue,
) -> BResult<(SValue, SValue, SValue)> {
    let marker = k32(fb, Layout::INHERITED_SEQUENCE)?;
    let inherited = fb.binary(IEqual, sequence, marker)?;
    let params: ArmFn<'_, ()> = Box::new(move |fb, _| {
        Ok(ArmEnd::FallThrough(vec![
            read(fb, range, 0, 64)?,
            draw,
            read(fb, range, 8, 64)?,
        ]))
    });
    let ordinary: ArmFn<'_, ()> =
        Box::new(move |fb, _| Ok(ArmEnd::FallThrough(vec![range, sequence, k64(fb, 0)?])));
    let out = fb.if_(&mut (), inherited, params, Some(ordinary))?.0;
    let [range, sequence, records] = out.as_slice() else {
        return Err(BuildError::Control(ControlRule::ArmValues));
    };
    Ok((*range, *sequence, *records))
}

pub(super) fn vertex(
    fb: &mut FunctionBuilder<'_>,
    records: SValue,
    command: SValue,
    vertex: SValue,
    base: SValue,
) -> BResult<[SValue; 2]> {
    let nil = k64(fb, 0)?;
    let inherited = fb.binary(INotEqual, records, nil)?;
    let ordinary = || -> ArmFn<'static, ()> {
        Box::new(move |_, _| Ok(ArmEnd::FallThrough(vec![vertex, base])))
    };
    let get: ArmFn<'_, ()> = Box::new(move |fb, _| {
        let layout = Layout::new(0, 0).expect("zero slots");
        let wide = fb.module().ty(SType::Int {
            width: 64,
            signed: false,
        })?;
        let id = fb.convert(ConvOp::UConvert, command, wide)?;
        let stride = k64(fb, u64::from(layout.stride()))?;
        let offset = fb.binary(IMul, id, stride)?;
        let head = k64(fb, layout.command(0))?;
        let start = fb.binary(IAdd, records, head)?;
        let record = fb.binary(IAdd, start, offset)?;
        let indices = read(fb, record, layout.index(), 64)?;
        let indexed = fb.binary(INotEqual, indices, nil)?;
        let fetch: ArmFn<'_, ()> = Box::new(move |fb, _| {
            let kind = read(fb, record, layout.index() + 12, 32)?;
            let base = read(fb, record, layout.draw() + 12, 32)?;
            let ty = k32(fb, Layout::INDEX_UINT16)?;
            let short = fb.binary(IEqual, kind, ty)?;
            let two = k64(fb, 2)?;
            let four = k64(fb, 4)?;
            let size = fb.select(short, two, four)?;
            let pos = fb.convert(ConvOp::UConvert, vertex, wide)?;
            let offset = fb.binary(IMul, pos, size)?;
            let at = fb.binary(IAdd, indices, offset)?;
            let mask = k64(fb, !3)?;
            let word_at = fb.binary(BitwiseAnd, at, mask)?;
            let word = read(fb, word_at, 0, 32)?;
            let narrow = fb.module().ty(SType::Int {
                width: 32,
                signed: false,
            })?;
            let lo = fb.convert(ConvOp::UConvert, at, narrow)?;
            let two = k32(fb, 2)?;
            let half = fb.binary(BitwiseAnd, lo, two)?;
            let three = k32(fb, 3)?;
            let shift = fb.binary(ShiftLeftLogical, half, three)?;
            let bits = fb.binary(ShiftRightLogical, word, shift)?;
            let mask = k32(fb, 0xffff)?;
            let raw16 = fb.binary(BitwiseAnd, bits, mask)?;
            let raw = fb.select(short, raw16, word)?;
            let id = fb.binary(IAdd, raw, base)?;
            Ok(ArmEnd::FallThrough(vec![id, base]))
        });
        let values = fb.if_(&mut (), indexed, fetch, Some(ordinary()))?.0;
        Ok(ArmEnd::FallThrough(values))
    });
    let values = fb.if_(&mut (), inherited, get, Some(ordinary()))?.0;
    values
        .try_into()
        .map_err(|_| BuildError::Control(ControlRule::ArmValues))
}
