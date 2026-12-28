//! Group iterations of short, pure floating-point recurrences with a runtime trip count.
//! The scalar loop stays as the tail, so all uses outside it still see their original
//! definitions. An entered do-while with a zero bound runs 2^32 iterations (wrapping i32).
//! For every bound, `(bound - 1) & -FACTOR` leaves `1..=FACTOR` trips for that tail.
//! No floating-point operation is reassociated, speculated or duplicated on an executed path.

use super::rewrite::invariant;
use crate::budget::Meter;
use crate::error::Error;
use crate::intrinsics::{AirIntrinsic, LlvmFloatOp, LlvmIntrinsic, Math, MathFn};
use crate::ir::{
    BinOp, Block, BlockId, Body, Callee, Const, Constant, FastMath, Idx, Inst, InstId, InstKind,
    IntFlags, IntPredicate, ModuleParts, Type, TypeId, Unroll, Value,
};

// Bound both the per-loop operand remap and the combined code growth of an entry.
const MAX_BLOCK: usize = 36;
const MAX_ADDED: usize = 256;

fn factor_for(width: usize) -> u32 {
    if width <= 4 {
        16
    } else if width <= 8 {
        8
    } else {
        4
    }
}

pub(super) fn expand(body: &mut Body, parts: &mut ModuleParts, m: &mut Meter) -> Result<(), Error> {
    let original = body.insts.len();
    for index in 1..body.blocks.len() {
        m.tick(1)?;
        let header = BlockId::from_index(index).ok_or_else(|| invariant("loop header"))?;
        if let Some(plan) = recognize(body, header, parts) {
            let factor = factor_for(plan.width) as usize;
            let (added, added_blocks) = if plan.zero_tail {
                (
                    9 + plan.phis + factor * plan.width + plan.live_outs.len(),
                    4,
                )
            } else {
                (4 + plan.phis + factor * plan.width + 3, 2)
            };
            if body.insts.len() - original + added <= MAX_ADDED {
                m.tick(added as u32)?;
                body.insts.reserve_exact(added, m)?;
                body.blocks.reserve_exact(added_blocks, m)?;
                plan.emit(body, parts, m)?;
            }
        }
    }
    Ok(())
}

struct Plan {
    header: BlockId,
    pre: BlockId,
    exit: BlockId,
    start: InstId,
    phis: usize,
    width: usize,
    bound: Value,
    counter: InstId,
    one: Value,
    zero: Value,
    int: TypeId,
    boolean: TypeId,
    void: TypeId,
    zero_tail: bool,
    live_outs: Vec<InstId>,
}

fn arithmetic(kind: &InstKind) -> bool {
    match kind {
        InstKind::BinOp {
            op: BinOp::FMul | BinOp::FAdd | BinOp::FSub,
            ..
        }
        | InstKind::FNeg { .. }
        | InstKind::ExtractElement { .. }
        | InstKind::InsertElement { .. }
        | InstKind::ShuffleVector { .. } => true,
        InstKind::Call(call) => {
            matches!(
                call.callee,
                Callee::Air {
                    op: AirIntrinsic::Math(Math { f: MathFn::Fma, .. }),
                    ..
                } | Callee::Llvm {
                    op: LlvmIntrinsic::Float {
                        op: LlvmFloatOp::FMulAdd | LlvmFloatOp::Fma,
                        ..
                    },
                    ..
                }
            ) && call.heap_bytes() <= 1024
        }
        _ => false,
    }
}

fn incoming_pair(kind: &InstKind, header: BlockId) -> Option<((Value, BlockId), Value)> {
    let InstKind::Phi { incoming, .. } = kind else {
        return None;
    };
    let &[a, b] = incoming.as_ref() else {
        return None;
    };
    match (a.1 == header, b.1 == header) {
        (true, false) => Some((b, a.0)),
        (false, true) => Some((a, b.0)),
        _ => None,
    }
}

/// One block, PHIs followed by arithmetic, then a zero-based unit increment and an
/// equality exit. Every accumulator must take its back edge from the arithmetic itself.
/// This excludes swaps through other PHIs, memory traffic and cross-lane operations.
fn recognize(body: &Body, header: BlockId, parts: &ModuleParts) -> Option<Plan> {
    let block = body.blocks.get(header)?;
    if !(7..=MAX_BLOCK).contains(&block.len()) {
        return None;
    }
    let mut ids = block.inst_ids().rev();
    let branch = body.insts.get(ids.next()?)?;
    let InstKind::CondBr {
        c: Value::Inst(test),
        t,
        f,
        hints,
    } = branch.kind
    else {
        return None;
    };
    if hints.is_some_and(|h| h.unroll != Unroll::Default) || test != ids.next()? {
        return None;
    }
    let compare = body.insts.get(test)?;
    let step = ids.next()?;
    let InstKind::ICmp { pred, a, b } = compare.kind else {
        return None;
    };
    let bound = if a == Value::Inst(step) {
        b
    } else if b == Value::Inst(step) {
        a
    } else {
        return None;
    };
    let exit = match pred {
        IntPredicate::Eq if f == header && t != header => t,
        IntPredicate::Ne if t == header && f != header => f,
        _ => return None,
    };
    if matches!(bound, Value::Const(_))
        || matches!(bound, Value::Inst(i) if (block.start..block.end).contains(&i))
    {
        return None;
    }
    let add = body.insts.get(step)?;
    let InstKind::BinOp {
        op: BinOp::Add,
        a: Value::Inst(counter),
        b: one,
        ..
    } = add.kind
    else {
        return None;
    };
    let Value::Const(unit) = one else { return None };
    if !matches!(parts.types.get(add.ty), Some(Type::Int(32)))
        || parts.consts.get(unit)?.value != Const::Int(1)
    {
        return None;
    }
    let ((zero, pre), back) = incoming_pair(&body.insts.get(counter)?.kind, header)?;
    let Value::Const(init) = zero else {
        return None;
    };
    if back != Value::Inst(step)
        || !matches!(parts.consts.get(init)?.value, Const::Int(0) | Const::Null)
    {
        return None;
    }
    let entry = body.insts.get(body.blocks.get(pre)?.last()?)?;
    match entry.kind {
        InstKind::Br { dest, .. } if dest == header => (),
        InstKind::CondBr { t, f, .. } if (t == header) != (f == header) => (),
        _ => return None,
    }
    let phis = body
        .block_insts(header)
        .take_while(|(_, i)| matches!(i.kind, InstKind::Phi { .. }))
        .count();
    let first = block.start.index() + phis;
    let width = step.index().checked_sub(first)?;
    if phis < 2
        || !(2..=24).contains(&width)
        || !(block.start.index()..first).contains(&counter.index())
    {
        return None;
    }
    for (id, inst) in body.block_insts(header).take(phis + width) {
        if id.index() < first {
            let ((_, from), value) = incoming_pair(&inst.kind, header)?;
            if from != pre
                || (id != counter
                    && !matches!(value, Value::Inst(i) if (first..step.index()).contains(&i.index())))
            {
                return None;
            }
        } else if !arithmetic(&inst.kind) {
            return None;
        }
    }
    let mut zero_tail = phis <= 3;
    let mut live_outs: Vec<InstId> = Vec::new();
    for (b, blk) in body.blocks.iter() {
        if b == header {
            continue;
        }
        for i in blk.inst_ids() {
            let ext = body.insts.get(i)?;
            ext.kind.for_each_value(|v| {
                let Value::Inst(u) = v else { return };
                if (block.start..block.end).contains(&u) {
                    if (first..first + width).contains(&u.index()) {
                        if !live_outs.contains(&u) {
                            live_outs.push(u);
                        }
                    } else {
                        zero_tail = false;
                    }
                }
            });
        }
    }
    Some(Plan {
        header,
        pre,
        exit,
        start: block.start,
        phis,
        width,
        bound,
        counter,
        one,
        zero,
        int: add.ty,
        boolean: compare.ty,
        void: branch.ty,
        zero_tail,
        live_outs,
    })
}

fn inst(body: &Body, id: InstId) -> Result<&Inst, Error> {
    body.insts
        .get(id)
        .ok_or_else(|| invariant("loop instruction"))
}

fn bin(op: BinOp, a: Value, b: Value) -> InstKind {
    InstKind::BinOp {
        op,
        flags: IntFlags::NONE,
        fmf: FastMath::NONE,
        a,
        b,
    }
}

impl Plan {
    fn emit(&self, body: &mut Body, parts: &mut ModuleParts, m: &mut Meter) -> Result<(), Error> {
        if self.zero_tail {
            return self.emit_zero_tail(body, parts, m);
        }
        let factor_u32 = factor_for(self.width);
        let factor_usize = factor_u32 as usize;
        let mut literal = |n: u32| {
            parts
                .consts
                .intern(
                    Constant {
                        ty: self.int,
                        value: Const::Int(u64::from(n)),
                    },
                    m,
                )
                .map(Value::Const)
        };
        let mask = literal(factor_u32.wrapping_neg())?;
        let factor = literal(factor_u32)?;
        let dispatch =
            BlockId::from_index(body.blocks.len()).ok_or_else(|| invariant("dispatch"))?;
        let bulk = BlockId::from_index(body.blocks.len() + 1).ok_or_else(|| invariant("bulk"))?;
        let base = body.insts.len();
        let end = base + 4 + self.phis + self.width * factor_usize + 3;
        if InstId::from_index(end).is_none() {
            return Err(invariant("loop copies"));
        }
        let at = |i: usize| InstId::new(i as u32);
        let first = base + 4;
        let increment = at(end - 3);
        // Both blocks enter the scalar loop when their counters reach the target.
        let finish = |body: &mut Body, start, a, b, m: &mut Meter| -> Result<(), Error> {
            let kind = InstKind::ICmp {
                pred: IntPredicate::Eq,
                a,
                b,
            };
            let test = body.push_inst(
                Inst {
                    ty: self.boolean,
                    kind,
                },
                m,
            )?;
            let kind = InstKind::CondBr {
                c: Value::Inst(test),
                t: self.header,
                f: bulk,
                hints: None,
            };
            body.push_inst(
                Inst {
                    ty: self.void,
                    kind,
                },
                m,
            )?;
            body.blocks.push(
                Block {
                    start,
                    end: at(body.insts.len()),
                    name: None,
                },
                m,
            )?;
            Ok(())
        };
        let integer = |kind| Inst { ty: self.int, kind };
        let sub = body.push_inst(integer(bin(BinOp::Sub, self.bound, self.one)), m)?;
        let stop = body.push_inst(integer(bin(BinOp::And, Value::Inst(sub), mask)), m)?;
        finish(body, at(base), Value::Inst(stop), self.zero, m)?;

        // Each copy reads the preceding copy's results. Only the first reads the group PHIs.
        let start = self.start.index();
        let ops = start + self.phis;
        let copied = |id: InstId, k: usize| {
            Value::Inst(at(first + self.phis + k * self.width + (id.index() - ops)))
        };
        let mut carry = [None; MAX_BLOCK];
        for (i, slot) in carry.iter_mut().enumerate().take(self.phis) {
            let id = at(start + i);
            let old = inst(body, id)?;
            let Some(((initial, _), Value::Inst(back))) = incoming_pair(&old.kind, self.header)
            else {
                return Err(invariant("loop incoming"));
            };
            let InstKind::Phi { fmf, .. } = old.kind else {
                return Err(invariant("loop phi"));
            };
            let next = if id == self.counter {
                Value::Inst(increment)
            } else {
                copied(back, factor_usize - 1)
            };
            *slot = Some(back);
            let phi = Inst {
                ty: old.ty,
                kind: InstKind::Phi {
                    fmf,
                    incoming: Box::new([(initial, dispatch), (next, bulk)]),
                },
            };
            body.push_inst(phi, m)?;
            let tail = body
                .insts
                .get_mut(id)
                .ok_or_else(|| invariant("tail phi"))?;
            m.charge(std::mem::size_of::<(Value, BlockId)>())?;
            tail.kind = InstKind::Phi {
                fmf,
                incoming: Box::new([
                    (initial, dispatch),
                    (next, bulk),
                    (Value::Inst(back), self.header),
                ]),
            };
        }
        for k in 0..factor_usize {
            for j in 0..self.width {
                let mut op = inst(body, at(ops + j))?.clone();
                let mut invalid = false;
                op.kind.for_each_value_mut(|v| {
                    let Value::Inst(id) = *v else { return };
                    if (ops..ops + self.width).contains(&id.index()) {
                        *v = copied(id, k);
                    } else if (start..ops).contains(&id.index()) {
                        let i = id.index() - start;
                        if k == 0 {
                            *v = Value::Inst(at(first + i));
                        } else if let Some(&Some(back)) = carry.get(i) {
                            *v = copied(back, k - 1);
                        } else {
                            invalid = true;
                        }
                    }
                });
                if invalid {
                    return Err(invariant("missing loop-carried value"));
                }
                body.push_inst(op, m)?;
            }
        }
        let i = Value::Inst(at(first + self.counter.index() - start));
        let next = body.push_inst(integer(bin(BinOp::Add, i, factor)), m)?;
        finish(body, at(first), Value::Inst(next), Value::Inst(stop), m)?;
        if next != increment || body.insts.len() != end {
            return Err(invariant("wrong loop group size"));
        }
        let term = body
            .blocks
            .get(self.pre)
            .and_then(Block::last)
            .and_then(|i| body.insts.get_mut(i))
            .ok_or_else(|| invariant("loop entry"))?;
        match &mut term.kind {
            InstKind::Br { dest, .. } => *dest = dispatch,
            InstKind::CondBr { t, f, .. } => {
                if *t == self.header {
                    *t = dispatch
                } else {
                    *f = dispatch
                }
            }
            _ => return Err(invariant("loop entry edge")),
        }
        Ok(())
    }

    fn emit_zero_tail(
        &self,
        body: &mut Body,
        parts: &mut ModuleParts,
        m: &mut Meter,
    ) -> Result<(), Error> {
        let factor_u32 = factor_for(self.width);
        let factor_usize = factor_u32 as usize;
        let mut literal = |n: u32| {
            parts
                .consts
                .intern(
                    Constant {
                        ty: self.int,
                        value: Const::Int(u64::from(n)),
                    },
                    m,
                )
                .map(Value::Const)
        };
        let mask = literal(factor_u32.wrapping_neg())?;
        let factor = literal(factor_u32)?;
        let orig_blocks = body.blocks.len();
        let dispatch = BlockId::from_index(orig_blocks).ok_or_else(|| invariant("dispatch"))?;
        let bulk = BlockId::from_index(orig_blocks + 1).ok_or_else(|| invariant("bulk"))?;
        let tail_check =
            BlockId::from_index(orig_blocks + 2).ok_or_else(|| invariant("tail_check"))?;
        let join = BlockId::from_index(orig_blocks + 3).ok_or_else(|| invariant("join"))?;
        let base = body.insts.len();
        let end = base + 9 + self.phis + self.width * factor_usize + self.live_outs.len();
        if InstId::from_index(end).is_none() {
            return Err(invariant("loop copies"));
        }
        let at = |i: usize| InstId::new(i as u32);
        let first = base + 3;
        let increment = at(first + self.phis + self.width * factor_usize);
        let push_cond_block = |body: &mut Body,
                               start: InstId,
                               a: Value,
                               b: Value,
                               on_true: BlockId,
                               on_false: BlockId,
                               m: &mut Meter|
         -> Result<(), Error> {
            let test = body.push_inst(
                Inst {
                    ty: self.boolean,
                    kind: InstKind::ICmp {
                        pred: IntPredicate::Eq,
                        a,
                        b,
                    },
                },
                m,
            )?;
            body.push_inst(
                Inst {
                    ty: self.void,
                    kind: InstKind::CondBr {
                        c: Value::Inst(test),
                        t: on_true,
                        f: on_false,
                        hints: None,
                    },
                },
                m,
            )?;
            body.blocks.push(
                Block {
                    start,
                    end: at(body.insts.len()),
                    name: None,
                },
                m,
            )?;
            Ok(())
        };
        let integer = |kind| Inst { ty: self.int, kind };
        // `bound & -FACTOR` is 0 for `bound == 0` (preserving 2^32 wraparound in `header`) and
        // for `bound < FACTOR`; for `bound >= FACTOR` it runs all full groups in `bulk`, skipping
        // `header` altogether when `bound` is an exact multiple of `FACTOR`.
        let stop = body.push_inst(integer(bin(BinOp::And, self.bound, mask)), m)?;
        push_cond_block(
            body,
            at(base),
            Value::Inst(stop),
            self.zero,
            self.header,
            bulk,
            m,
        )?;

        let start = self.start.index();
        let ops = start + self.phis;
        let copied = |id: InstId, k: usize| {
            Value::Inst(at(first + self.phis + k * self.width + (id.index() - ops)))
        };
        let mut carry = [None; MAX_BLOCK];
        for (i, slot) in carry.iter_mut().enumerate().take(self.phis) {
            let id = at(start + i);
            let old = inst(body, id)?;
            let Some(((initial, _), Value::Inst(back))) = incoming_pair(&old.kind, self.header)
            else {
                return Err(invariant("loop incoming"));
            };
            let InstKind::Phi { fmf, .. } = old.kind else {
                return Err(invariant("loop phi"));
            };
            let next = if id == self.counter {
                Value::Inst(increment)
            } else {
                copied(back, factor_usize - 1)
            };
            *slot = Some(back);
            body.push_inst(
                Inst {
                    ty: old.ty,
                    kind: InstKind::Phi {
                        fmf,
                        incoming: Box::new([(initial, dispatch), (next, bulk)]),
                    },
                },
                m,
            )?;
            let tail = body
                .insts
                .get_mut(id)
                .ok_or_else(|| invariant("tail phi"))?;
            m.charge(std::mem::size_of::<(Value, BlockId)>())?;
            tail.kind = InstKind::Phi {
                fmf,
                incoming: Box::new([
                    (initial, dispatch),
                    (next, tail_check),
                    (Value::Inst(back), self.header),
                ]),
            };
        }
        for k in 0..factor_usize {
            for j in 0..self.width {
                let mut op = inst(body, at(ops + j))?.clone();
                let mut invalid = false;
                op.kind.for_each_value_mut(|v| {
                    let Value::Inst(id) = *v else { return };
                    if (ops..ops + self.width).contains(&id.index()) {
                        *v = copied(id, k);
                    } else if (start..ops).contains(&id.index()) {
                        let i = id.index() - start;
                        if k == 0 {
                            *v = Value::Inst(at(first + i));
                        } else if let Some(&Some(back)) = carry.get(i) {
                            *v = copied(back, k - 1);
                        } else {
                            invalid = true;
                        }
                    }
                });
                if invalid {
                    return Err(invariant("missing loop-carried value"));
                }
                body.push_inst(op, m)?;
            }
        }
        let i = Value::Inst(at(first + self.counter.index() - start));
        let next = body.push_inst(integer(bin(BinOp::Add, i, factor)), m)?;
        push_cond_block(
            body,
            at(first),
            Value::Inst(next),
            Value::Inst(stop),
            tail_check,
            bulk,
            m,
        )?;
        if next != increment {
            return Err(invariant("wrong loop group size"));
        }

        let tail_check_start = at(body.insts.len());
        push_cond_block(
            body,
            tail_check_start,
            Value::Inst(stop),
            self.bound,
            join,
            self.header,
            m,
        )?;

        let join_start = at(body.insts.len());
        let mut join_phis: Vec<(InstId, InstId)> = Vec::with_capacity(self.live_outs.len());
        for &u in &self.live_outs {
            let ty = inst(body, u)?.ty;
            let from_bulk = copied(u, factor_usize - 1);
            let jp = body.push_inst(
                Inst {
                    ty,
                    kind: InstKind::Phi {
                        fmf: FastMath::NONE,
                        incoming: Box::new([(from_bulk, tail_check), (Value::Inst(u), self.header)]),
                    },
                },
                m,
            )?;
            join_phis.push((u, jp));
        }
        body.push_inst(
            Inst {
                ty: self.void,
                kind: InstKind::Br {
                    dest: self.exit,
                    hints: None,
                },
            },
            m,
        )?;
        body.blocks.push(
            Block {
                start: join_start,
                end: at(body.insts.len()),
                name: None,
            },
            m,
        )?;
        if body.insts.len() != end {
            return Err(invariant("wrong zero-tail loop group size"));
        }

        let header_term = body
            .blocks
            .get(self.header)
            .and_then(Block::last)
            .and_then(|id| body.insts.get_mut(id))
            .ok_or_else(|| invariant("header terminator"))?;
        match &mut header_term.kind {
            InstKind::CondBr { t, f, .. } => {
                if *t == self.exit {
                    *t = join;
                } else if *f == self.exit {
                    *f = join;
                } else {
                    return Err(invariant("header exit edge"));
                }
            }
            _ => return Err(invariant("header exit kind")),
        }

        let pre_term = body
            .blocks
            .get(self.pre)
            .and_then(Block::last)
            .and_then(|id| body.insts.get_mut(id))
            .ok_or_else(|| invariant("loop entry"))?;
        match &mut pre_term.kind {
            InstKind::Br { dest, .. } => *dest = dispatch,
            InstKind::CondBr { t, f, .. } => {
                if *t == self.header {
                    *t = dispatch;
                } else {
                    *f = dispatch;
                }
            }
            _ => return Err(invariant("loop entry edge")),
        }

        let mapped = |u: InstId| {
            join_phis
                .iter()
                .find_map(|&(orig, jp)| (orig == u).then_some(jp))
        };
        for bi in 0..orig_blocks {
            let Some(b) = BlockId::from_index(bi) else {
                continue;
            };
            if b == self.header {
                continue;
            }
            let Some(blk) = body.blocks.get(b).cloned() else {
                continue;
            };
            for id in blk.inst_ids() {
                let Some(ext) = body.insts.get_mut(id) else {
                    continue;
                };
                if let InstKind::Phi { incoming, .. } = &mut ext.kind {
                    for (val, pred_blk) in incoming.iter_mut() {
                        if b == self.exit && *pred_blk == self.header {
                            *pred_blk = join;
                        }
                        if let Value::Inst(u) = *val {
                            if let Some(jp) = mapped(u) {
                                *val = Value::Inst(jp);
                            }
                        }
                    }
                } else {
                    ext.kind.for_each_value_mut(|v| {
                        if let Value::Inst(u) = *v {
                            if let Some(jp) = mapped(u) {
                                *v = Value::Inst(jp);
                            }
                        }
                    });
                }
            }
        }
        Ok(())
    }
}
