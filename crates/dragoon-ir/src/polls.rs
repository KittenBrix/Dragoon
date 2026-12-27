//! Merges polls.
//!
//! A guest polls at every branch, but events are rare. So one [`Op::CheckCycles`] at the region's entry asks whether any of
//! the polls that follow could find the deadline passed. If not, they do nothing and can go. The cycles that are counted
//! between them then move on, to where the region ends.
//!
//! Polls in loops stay, and so do those after a loop or a helper call, because nobody knows how many cycles these take.
//!
//! A check that fails leaves the region with nothing done. The emulator must then go on with a region that has not been
//! through this pass. It has one more promise to keep (`docs/ir.md`, "Merged polls"): a slow path that adds cycles or
//! brings the deadline nearer leaves instead.
//!
//! A region with several entries stays as it is. It would need a check for each of them.

use crate::cfg::Cfg;
use crate::ir::*;

/// A good value for `least` in [`merge`].
pub const LEAST: f64 = 2.0;

/// Merges what can be merged, if a run through the region would otherwise look at the deadline at least this often, with
/// every branch going either way half of the time. Gives false if it does not.
pub fn merge(f: &mut Function, least: f64) -> bool {
    if matches!(f.blocks[0].term, Term::Enter(_)) {
        return false;
    }
    let cfg = Cfg::new(f).expect("the region is broken");
    // Whether the check speaks for the start of each block, and for its end.
    let (mut starts, mut ends) = (vec![false; f.blocks.len()], vec![false; f.blocks.len()]);
    let call = |v: &Value, f: &Function| matches!(f.inst(*v).op, Op::Call { .. });
    for (rank, &b) in cfg.order.iter().enumerate() {
        starts[b] = cfg.preds[b].iter().all(|&p| cfg.rank[p] < rank && ends[p]);
        ends[b] = starts[b] && !f.blocks[b].insts.iter().any(|v| call(v, f));
    }

    // From the start of each block: the most cycles until the last of these polls, if there is one, and how many there are,
    // if every branch goes either way as often.
    let mut ahead: Vec<(Option<u64>, f64)> = vec![(None, 0.0); f.blocks.len()];
    for &b in cfg.order.iter().rev().filter(|&&b| starts[b]) {
        let (mut cycles, mut last, mut count) = (0, None, 0.0);
        for v in f.blocks[b].insts.iter().take_while(|v| !call(v, f)) {
            match f.inst(*v).op {
                Op::Tick(n) => cycles += u64::from(n),
                Op::Poll { .. } => {
                    last = Some(cycles);
                    count += 1.0;
                }
                _ => {}
            }
        }
        if ends[b] {
            let next = || f.blocks[b].term.edges().map(|e| ahead[e.to.0 as usize]);
            last = last.max(next().filter_map(|n| n.0).max().map(|n| cycles + n));
            count += next().map(|n| n.1).sum::<f64>() / next().count().max(1) as f64;
        }
        ahead[b] = (last, count);
    }
    let (Some(cycles), count) = ahead[0] else { return false };
    if count < least {
        return false;
    }

    for (b, block) in f.blocks.iter_mut().enumerate().filter(|b| starts[b.0]) {
        let calls = block.insts.iter().position(|v| matches!(f.insts[v.0 as usize].op, Op::Call { .. }));
        let mut at = 0;
        block.insts.retain(|v| {
            at += 1;
            calls.is_some_and(|c| at > c) || !matches!(f.insts[v.0 as usize].op, Op::Poll { .. })
        });
        debug_assert!(ends[b] || calls.is_some());
    }
    late(f, &cfg);
    f.maps.push(vec![]);
    f.snaps.push(Snapshot { pc: Pc::Const(f.entry), next: None, cycles: 0, map: f.maps.len() as u32 - 1 });
    let op = Op::CheckCycles { cycles: cycles.try_into().unwrap(), exit: Snap(f.snaps.len() as u32 - 1) };
    f.insts.push(Inst { op, ty: None });
    f.blocks[0].insts.insert(0, Value(f.insts.len() as u32 - 1));
    true
}

/// Takes all counting of cycles out of a region, for emulators that have no use for it. Its polls are only there for other
/// threads then, so whoever runs it must never let the deadline pass. `ends` says that the backend looks for them itself when it
/// leaves a region: polls right before that and polls not needed to break any loop go as well.
pub fn uncount(f: &mut Function, ends: bool) {
    for b in &mut f.blocks {
        b.insts.retain(|v| !matches!(f.insts[v.0 as usize].op, Op::Tick(_)));
        let last = b.insts.last().map(|v| f.insts[v.0 as usize].op);
        if let (true, Term::Leave(Leave::Jump | Leave::Call(_) | Leave::Return, _), Some(Op::Poll { .. })) =
            (ends, &b.term, last)
        {
            b.insts.pop();
        }
    }
    if ends && f.blocks.iter().any(|b| b.insts.iter().any(|v| matches!(f.insts[v.0 as usize].op, Op::Poll { .. }))) {
        let n = f.blocks.len();
        let has_poll: Vec<bool> = f
            .blocks
            .iter()
            .map(|b| b.insts.iter().any(|v| matches!(f.insts[v.0 as usize].op, Op::Poll { .. })))
            .collect();
        // Identify blocks with a DFS back-edge (loop latches).
        let mut state = vec![0u8; n];
        let mut keep = vec![false; n];
        for root in 0..n {
            if state[root] != 0 {
                continue;
            }
            let mut stack = vec![(root, 0usize)];
            state[root] = 1;
            while let Some((b, i)) = stack.pop() {
                let Some(e) = f.blocks[b].term.edge(i) else {
                    state[b] = 2;
                    continue;
                };
                stack.push((b, i + 1));
                let to = e.to.0 as usize;
                if state[to] == 1 {
                    if has_poll[b] {
                        keep[b] = true;
                    } else if has_poll[to] {
                        keep[to] = true;
                    }
                } else if state[to] == 0 {
                    state[to] = 1;
                    stack.push((to, 0));
                }
            }
        }
        // Verify in O(V + E) that keeping only `keep` breaks every cycle (exact same check as `verify::polls`).
        state.fill(0);
        let mut cyclic = false;
        'check: for root in 0..n {
            if state[root] != 0 || keep[root] {
                continue;
            }
            let mut stack = vec![(root, 0usize)];
            state[root] = 1;
            while let Some((b, i)) = stack.pop() {
                let Some(e) = f.blocks[b].term.edge(i) else {
                    state[b] = 2;
                    continue;
                };
                stack.push((b, i + 1));
                let to = e.to.0 as usize;
                if state[to] == 1 {
                    cyclic = true;
                    break 'check;
                }
                if state[to] == 0 && !keep[to] {
                    state[to] = 1;
                    stack.push((to, 0));
                }
            }
        }
        if !cyclic {
            for (i, b) in f.blocks.iter_mut().enumerate() {
                if !keep[i] {
                    b.insts.retain(|v| !matches!(f.insts[v.0 as usize].op, Op::Poll { .. }));
                }
            }
        }
    }
    f.snaps.iter_mut().for_each(|s| s.cycles = 0);
}

/// Counts cycles as late as possible: before a poll, where paths join, or when the region ends. Exits on the way have them
/// pending.
fn late(f: &mut Function, cfg: &Cfg) {
    let mut pending = vec![0; f.blocks.len()];
    for &b in &cfg.order {
        let mut cycles = pending[b];
        let mut insts = vec![];
        for v in std::mem::take(&mut f.blocks[b].insts) {
            let op = f.inst(v).op;
            match op {
                Op::Tick(n) => {
                    cycles += n;
                    continue;
                }
                Op::Poll { .. } => tick(f, &mut insts, &mut cycles),
                _ => {}
            }
            if let Some(s) = op.exit() {
                f.snaps[s.0 as usize].cycles += cycles;
            }
            insts.push(v);
        }
        let next: Vec<usize> = f.blocks[b].term.edges().map(|e| e.to.0 as usize).collect();
        if let Term::Leave(_, s) = f.blocks[b].term {
            f.snaps[s.0 as usize].cycles += cycles;
        } else if next.iter().all(|&to| cfg.preds[to].len() == 1) {
            next.iter().for_each(|&to| pending[to] = cycles);
        } else {
            tick(f, &mut insts, &mut cycles);
        }
        f.blocks[b].insts = insts;
    }
}

fn tick(f: &mut Function, insts: &mut Vec<Value>, cycles: &mut u32) {
    if *cycles != 0 {
        f.insts.push(Inst { op: Op::Tick(std::mem::take(cycles)), ty: None });
        insts.push(Value(f.insts.len() as u32 - 1));
    }
}
