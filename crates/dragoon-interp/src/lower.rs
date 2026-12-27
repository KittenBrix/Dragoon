//! Lowers Dragoon IR (`Function`) to 8-byte threaded bytecode + cold exit tables.
//!
//! Runs in linear time in the size of the IR:
//! 1. Dead-value elimination (omits unused values and dead snapshots of infallible accesses).
//! 2. Constant and pinned-register (`pin0`, `pin1`) analysis.
//! 3. Linear-time loop-aware virtual register slot allocation (`0..249` scalar, `0..62` vector).
//! 4. Single-pass bytecode emission with `acc_i`/`acc_f` register forwarding, built-in
//!    guest-agnostic superinstruction fusion, and custom emulator superinstruction hooks.

use crate::ops::{BASE_OP_COUNT, Op, enc, enc_abcd, enc_lohi, enc_raw};
use crate::tables::{
    CColdEval, CColdExit, CRegWrite, LOC_ACC_I, LOC_CONST, LOC_EVAL, LOC_NONE, LOC_PIN0, LOC_PIN1, LOC_VEC, LOC_VREG,
    OwnedSetup, RegionTables,
};
use dragoon_ir::guest::{NanRule, Reg};
use dragoon_ir::ir::{
    Access, Ask, Bin, Cast, Cmp, Edge, Function, Known, Leave, Op as IrOp, Pc, Snap, Term, Type, Un, VBin, VShift, VUn,
    Value,
};
use dragoon_runtime::{Exit, NO_NEXT, Why};
use std::collections::HashMap;
use std::sync::Arc;

/// Reserved scratch scalar vreg slots (for parallel edge copies & constant materialization).
const MAX_SCALAR_SLOTS: usize = 250;
const SCRATCH_S0: u8 = 250;
const SCRATCH_S1: u8 = 251;
const SCRATCH_S2: u8 = 252;
const SCRATCH_S3: u8 = 253;

/// Reserved scratch vector slot.
const MAX_VEC_SLOTS: usize = 63;
const SCRATCH_V0: u8 = 63;

/// Where an SSA value lives at runtime.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum VLoc {
    Dead,
    ColdOnly,
    Const(u64),
    VecConst(u32),
    Pin0,
    Pin1,
    VReg(u8),
    Vec(u8),
}

/// Output of lowering a single region, ready to be copied into `Memory`.
pub struct Lowered {
    pub code: Vec<u64>,
    pub entries: Vec<(u64, usize)>,
    pub jumps: Vec<(u64, usize, usize)>,
    pub tables: RegionTables,
    pub inst_count: usize,
}

/// Jump/branch/cold-stub fixup kind.
enum Fixup {
    /// Patch `imm32` of `code[at]` with `target_word - (at + 1)`.
    Imm32(usize, Target),
    /// Patch `hi16` of `code[at]` with `target_word - (at + 1)`.
    Hi16(usize, Target),
    /// Patch `hi16` of 2-word `code[at]` with `target_word - (at + 2)`.
    Hi16W2(usize, Target),
    /// Patch `lo16` of `code[at]` with `target_word - (at + 1)`.
    Lo16(usize, Target),
    /// Patch upper 32 bits of `code[at]` (second word of `CheckAddr32Fast`) with `target_word - (at + 1)`.
    Upper32(usize, Target),
    /// Patch lower 32 bits of `code[at]` (second word of `CheckTablesFast`) with `target_word - (at + 1)`.
    Lower32(usize, Target),
}

#[derive(Clone, Copy)]
enum Target {
    Block(usize),
    ColdStub(usize),
    Label(usize),
}

/// Cold stub emitted at the end of the region (`DI_OP_LEAVE_COLD` + `ColdExit*`).
struct ColdStub {
    cold_idx: usize,
    word_pos: usize,
}

/// Reusable scratch buffers for lowering.
#[derive(Default)]
pub struct Scratch {
    order: Vec<usize>,
    pos: Vec<usize>,
    hot_needed: Vec<bool>,
    needed: Vec<bool>,
    cold_only: Vec<bool>,
    elided_cast: Vec<bool>,
    uses: Vec<u32>,
    snap_or_edge_uses: Vec<u32>,
    locs: Vec<VLoc>,
}

/// Lowers `f` into bytecode and cold tables.
pub fn lower(setup: &Arc<OwnedSetup>, f: &Function, scratch: &mut Scratch) -> Lowered {
    let mut ctx = Lowerer::new(setup, f, scratch);
    ctx.run()
}

struct Lowerer<'a> {
    setup: &'a Arc<OwnedSetup>,
    f: &'a Function,
    scratch: &'a mut Scratch,

    code: Vec<u64>,
    inst_count: usize,
    entries: Vec<(u64, usize)>,
    jumps: Vec<(u64, usize, usize)>,

    exits: Vec<Exit>,
    cold: Vec<CColdExit>,
    writes: Vec<CRegWrite>,
    evals: Vec<CColdEval>,
    consts: Vec<u64>,
    const_map: HashMap<u64, u16>,
    vec_consts: Vec<u8>,
    vec_const_map: HashMap<u32, usize>,

    cold_patches: Vec<(usize, usize)>,
    vec_const_patches: Vec<(usize, usize)>,
    fixups: Vec<Fixup>,
    cold_stubs: Vec<ColdStub>,
    block_pos: Vec<usize>,
    labels: Vec<usize>,

    /// Values currently mirrored in `acc_i` / `acc_f` inside the active basic block.
    live_acc_i: Option<Value>,
    live_acc_f: Option<Value>,
    /// Set when the last emitted op wrote ONLY to `acc_i` / `acc_f` (skipped `vregs[dst]`),
    /// so the very next op must go directly to `emit_inst_acc` (not intercepted by a fusion).
    acc_only_pending: bool,

    /// Set of blocks that are entry targets (need `setup_ptr` word before first instruction).
    is_entry_block: Vec<bool>,
    /// Predecessor count per block (for safe tick hoisting / latch fusion).
    pred_count: Vec<u32>,
    /// Amount of tick hoisted out of each block into its unique predecessor.
    hoisted_tick: Vec<u32>,
}

impl<'a> Lowerer<'a> {
    fn new(setup: &'a Arc<OwnedSetup>, f: &'a Function, scratch: &'a mut Scratch) -> Self {
        let nb = f.blocks.len();
        Self {
            setup,
            f,
            scratch,
            code: Vec::with_capacity(f.insts.len() * 2 + 16),
            inst_count: 0,
            entries: Vec::new(),
            jumps: Vec::new(),
            exits: Vec::new(),
            cold: Vec::new(),
            writes: Vec::new(),
            evals: Vec::new(),
            consts: Vec::new(),
            const_map: HashMap::new(),
            vec_consts: Vec::new(),
            vec_const_map: HashMap::new(),
            cold_patches: Vec::new(),
            vec_const_patches: Vec::new(),
            fixups: Vec::new(),
            cold_stubs: Vec::new(),
            block_pos: vec![usize::MAX; nb],
            labels: Vec::new(),
            live_acc_i: None,
            live_acc_f: None,
            acc_only_pending: false,
            is_entry_block: vec![false; nb],
            pred_count: vec![0; nb],
            hoisted_tick: vec![0; nb],
        }
    }

    fn run(&mut self) -> Lowered {
        self.compute_order();
        self.compute_needed_and_uses();
        self.allocate_locs();

        // Mark entry blocks and count block predecessors.
        match &self.f.blocks[0].term {
            Term::Enter(all) => {
                for (_, e) in all {
                    self.is_entry_block[e.to.0 as usize] = true;
                }
            }
            _ => {
                self.is_entry_block[0] = true;
            }
        }
        for data in &self.f.blocks {
            for e in data.term.edges() {
                self.pred_count[e.to.0 as usize] += 1;
            }
        }

        // Emit blocks in layout order (hot blocks first, blocks with notes last).
        let order = self.scratch.order.clone();
        let start_idx = if matches!(self.f.blocks[0].term, Term::Enter(_)) { 1 } else { 0 };
        for idx in start_idx..order.len() {
            let b = order[idx];
            let next_b = order.get(idx + 1).copied();
            self.emit_block(b, next_b);
        }

        // Emit cold exit stubs at the end of the region.
        for i in 0..self.cold_stubs.len() {
            let stub_pos = self.code.len();
            self.cold_stubs[i].word_pos = stub_pos;
            let cold_idx = self.cold_stubs[i].cold_idx;
            self.push_op(enc(Op::LeaveCold, 0, 0, 0));
            let patch_pos = self.code.len();
            self.code.push(0);
            self.cold_patches.push((patch_pos, cold_idx));
        }

        // Record entry points.
        match &self.f.blocks[0].term {
            Term::Enter(all) => {
                for &(pc, ref e) in all {
                    self.entries.push((pc, self.block_pos[e.to.0 as usize]));
                }
            }
            _ => {
                self.entries.push((self.f.entry, self.block_pos[0]));
            }
        }

        // Resolve all relative branch/jump/cold fixups.
        for fixup in &self.fixups {
            match *fixup {
                Fixup::Imm32(at, target) => {
                    let to = self.resolve_target(target);
                    let delta = (to as isize - (at as isize + 1)) as i32;
                    self.code[at] = (self.code[at] & 0xffff_ffff) | ((delta as u32 as u64) << 32);
                }
                Fixup::Hi16(at, target) => {
                    let to = self.resolve_target(target);
                    let delta = i16::try_from(to as isize - (at as isize + 1)).expect("branch delta exceeds i16");
                    self.code[at] = (self.code[at] & 0x0000_ffff_ffff_ffff) | ((delta as u16 as u64) << 48);
                }
                Fixup::Hi16W2(at, target) => {
                    let to = self.resolve_target(target);
                    let delta = i16::try_from(to as isize - (at as isize + 2)).expect("branch delta exceeds i16");
                    self.code[at] = (self.code[at] & 0x0000_ffff_ffff_ffff) | ((delta as u16 as u64) << 48);
                }
                Fixup::Lo16(at, target) => {
                    let to = self.resolve_target(target);
                    let delta = i16::try_from(to as isize - (at as isize + 1)).expect("jump delta exceeds i16");
                    self.code[at] = (self.code[at] & 0xffff_0000_ffff_ffff) | ((delta as u16 as u64) << 32);
                }
                Fixup::Upper32(at, target) => {
                    let to = self.resolve_target(target);
                    let delta = (to as isize - (at as isize + 1)) as i32;
                    self.code[at] = (self.code[at] & 0xffff_ffff) | ((delta as u32 as u64) << 32);
                }
                Fixup::Lower32(at, target) => {
                    let to = self.resolve_target(target);
                    let delta = (to as isize - (at as isize + 1)) as i32;
                    self.code[at] = (self.code[at] & 0xffff_ffff_0000_0000) | (delta as u32 as u64);
                }
            }
        }

        // Finalize pinned RegionTables and patch pointers into code & cold descriptors.
        let exits = std::mem::take(&mut self.exits).into_boxed_slice();
        let mut cold = std::mem::take(&mut self.cold).into_boxed_slice();
        let writes = std::mem::take(&mut self.writes).into_boxed_slice();
        let evals = std::mem::take(&mut self.evals).into_boxed_slice();
        let consts = std::mem::take(&mut self.consts).into_boxed_slice();
        let vec_consts = std::mem::take(&mut self.vec_consts).into_boxed_slice();

        let writes_base = writes.as_ptr();
        let evals_base = evals.as_ptr();
        let consts_base = consts.as_ptr();
        let vec_base = vec_consts.as_ptr();
        for (i, c) in cold.iter_mut().enumerate() {
            c.runtime_exit = &raw const exits[i];
            let write_start = c.writes as usize;
            c.writes = if c.write_count > 0 { unsafe { writes_base.add(write_start) } } else { std::ptr::null() };
            let eval_start = c.evals as usize;
            c.evals = if c.eval_count > 0 { unsafe { evals_base.add(eval_start) } } else { std::ptr::null() };
            c.consts = if consts.is_empty() { std::ptr::null() } else { consts_base };
            c.vec_consts = if vec_consts.is_empty() { std::ptr::null() } else { vec_base };
        }

        for &(word_idx, cold_idx) in &self.cold_patches {
            self.code[word_idx] = (&raw const cold[cold_idx]) as usize as u64;
        }
        for &(word_idx, byte_off) in &self.vec_const_patches {
            self.code[word_idx] = unsafe { vec_base.add(byte_off) } as usize as u64;
        }

        let tables = RegionTables { _setup: self.setup.clone(), exits, cold, writes, evals, consts, vec_consts };

        Lowered {
            code: std::mem::take(&mut self.code),
            entries: std::mem::take(&mut self.entries),
            jumps: std::mem::take(&mut self.jumps),
            tables,
            inst_count: self.inst_count,
        }
    }

    fn resolve_target(&self, t: Target) -> usize {
        match t {
            Target::Block(b) => self.block_pos[b],
            Target::ColdStub(i) => self.cold_stubs[i].word_pos,
            Target::Label(l) => self.labels[l],
        }
    }

    fn new_label(&mut self) -> usize {
        let id = self.labels.len();
        self.labels.push(0);
        id
    }

    fn bind_label(&mut self, id: usize) {
        self.labels[id] = self.code.len();
    }

    fn push_op(&mut self, word: u64) {
        self.code.push(word);
        self.inst_count += 1;
    }

    /// Reverse postorder with cold (unseen) blocks placed at the end.
    fn compute_order(&mut self) {
        let nb = self.f.blocks.len();
        self.scratch.order.clear();
        let mut seen = vec![false; nb];
        let mut stack = vec![(0usize, 0usize)];
        seen[0] = true;
        while let Some((b, i)) = stack.pop() {
            let term = &self.f.blocks[b].term;
            let edge = match term {
                Term::Enter(all) => all.len().checked_sub(i + 1).and_then(|j| term.edge(j)),
                _ => term.edge(i),
            };
            match edge {
                Some(e) => {
                    stack.push((b, i + 1));
                    let to = e.to.0 as usize;
                    if !std::mem::replace(&mut seen[to], true) {
                        stack.push((to, 0));
                    }
                }
                None => self.scratch.order.push(b),
            }
        }
        self.scratch.order.reverse();
        if !self.f.notes.is_empty() {
            // Keep block 0 first, move blocks with notes (never-run blocks) to the end.
            let mut hot = Vec::with_capacity(self.scratch.order.len());
            let mut cold = Vec::new();
            for &b in &self.scratch.order {
                if b != 0 && self.f.notes.get(b).copied().flatten().is_some() {
                    cold.push(b);
                } else {
                    hot.push(b);
                }
            }
            hot.extend(cold);
            self.scratch.order = hot;
        }
        self.scratch.pos.clear();
        self.scratch.pos.resize(nb, 0);
        for (i, &b) in self.scratch.order.iter().enumerate() {
            self.scratch.pos[b] = i;
        }
    }

    fn op_can_leave(&self, op: &IrOp) -> bool {
        match *op {
            IrOp::Load { known: Known::Fast, .. } | IrOp::Store { known: Known::Fast, .. } => false,
            IrOp::Load { acc, .. } => {
                let s = &self.setup.setup.guest.spaces[acc.space.0 as usize];
                !(s.open() || s.flat())
            }
            IrOp::Store { acc, .. } => {
                let s = &self.setup.setup.guest.spaces[acc.space.0 as usize];
                !(s.open() && s.protect.is_none())
            }
            _ => op.exit().is_some(),
        }
    }

    fn is_pure(op: &IrOp) -> bool {
        matches!(
            op,
            IrOp::Param
                | IrOp::Const(_)
                | IrOp::Assumed(_)
                | IrOp::Bin(..)
                | IrOp::Un(..)
                | IrOp::Cast(..)
                | IrOp::Cmp(..)
                | IrOp::Fma { .. }
                | IrOp::VBin(..)
                | IrOp::VUn(..)
                | IrOp::VShift(..)
                | IrOp::VFma { .. }
                | IrOp::Vector(_)
                | IrOp::Splat(..)
                | IrOp::Extract(..)
                | IrOp::Insert(..)
                | IrOp::Shuffle(..)
                | IrOp::Lookup(..)
                | IrOp::Select(..)
                | IrOp::Get(_)
                | IrOp::Compute { .. }
        )
    }

    fn visit_operands(f: &Function, op: &IrOp, mut visit: impl FnMut(Value)) {
        match *op {
            IrOp::Call { args, n, .. } | IrOp::Compute { args, n, .. } => {
                for &a in &f.args[args as usize..][..n as usize] {
                    visit(a);
                }
            }
            mut copy => copy.operands_mut(|v| visit(*v)),
        }
    }

    fn visit_snap(f: &Function, s: Snap, mut visit: impl FnMut(Value)) {
        let (snap, map) = f.snap(s);
        for &(_, v) in map {
            visit(v);
        }
        if let Pc::Value(v) = snap.pc {
            visit(v);
        }
        if let Some(Pc::Value(v)) = snap.next {
            visit(v);
        }
    }

    fn is_cold_remat_op(&self, v: Value) -> bool {
        let inst = self.f.inst(v);
        let Some(ty) = inst.ty else { return false };
        if ty == Type::V128 {
            return false;
        }
        match inst.op {
            IrOp::Cast(
                Cast::ZExt
                | Cast::SExt
                | Cast::Trunc
                | Cast::FToF
                | Cast::FWiden
                | Cast::FCut
                | Cast::SToF
                | Cast::FToS,
                a,
            ) => self.f.inst(a).ty != Some(Type::V128),
            IrOp::Un(Un::Clz | Un::SExt8 | Un::SExt16, a) => self.f.inst(a).ty != Some(Type::V128),
            IrOp::Bin(
                Bin::Add
                | Bin::Sub
                | Bin::Mul
                | Bin::And
                | Bin::Or
                | Bin::Xor
                | Bin::Shl
                | Bin::ShrS
                | Bin::ShrU
                | Bin::Rotr,
                _,
                _,
            ) => true,
            IrOp::Cmp(_, a, _) => self.f.inst(a).ty != Some(Type::V128),
            IrOp::Select(_, a, _) => self.f.inst(a).ty != Some(Type::V128),
            _ => false,
        }
    }

    fn op_snap_is_hot(op: &IrOp) -> bool {
        matches!(op, IrOp::Sync { .. } | IrOp::Call { .. })
    }

    fn walk_cold_leaves(f: &Function, cold_only: &[bool], v: Value, visit: &mut impl FnMut(Value)) {
        if cold_only[v.0 as usize] {
            Self::visit_operands(f, &f.inst(v).op, |a| Self::walk_cold_leaves(f, cold_only, a, visit));
        } else {
            visit(v);
        }
    }

    fn compute_needed_and_uses(&mut self) {
        let ni = self.f.insts.len();
        let nb = self.f.blocks.len();
        self.scratch.hot_needed.clear();
        self.scratch.hot_needed.resize(ni, false);
        self.scratch.needed.clear();
        self.scratch.needed.resize(ni, false);
        self.scratch.cold_only.clear();
        self.scratch.cold_only.resize(ni, false);
        self.scratch.uses.clear();
        self.scratch.uses.resize(ni, 0);
        self.scratch.snap_or_edge_uses.clear();
        self.scratch.snap_or_edge_uses.resize(ni, 0);

        let mut param_place = vec![(0usize, 0usize); ni];
        let mut into: Vec<Vec<&Edge>> = vec![vec![]; nb];
        for (b, data) in self.f.blocks.iter().enumerate() {
            for (i, &p) in data.params.iter().enumerate() {
                param_place[p.0 as usize] = (b, i);
            }
            for e in data.term.edges() {
                into[e.to.0 as usize].push(e);
            }
        }

        let mark = |bits: &mut [bool], work: &mut Vec<Value>, v: Value| {
            if !std::mem::replace(&mut bits[v.0 as usize], true) {
                work.push(v);
            }
        };

        // Pass 1: hot-needed values (everything reachable from hot code, Sync, Call, Term::Leave).
        let mut work = Vec::new();
        for data in &self.f.blocks {
            for &v in &data.insts {
                let op = &self.f.inst(v).op;
                if !Self::is_pure(op) {
                    self.scratch.hot_needed[v.0 as usize] = true;
                    Self::visit_operands(self.f, op, |a| mark(&mut self.scratch.hot_needed, &mut work, a));
                    if let Some(s) = op.exit()
                        && Self::op_snap_is_hot(op)
                    {
                        Self::visit_snap(self.f, s, |a| mark(&mut self.scratch.hot_needed, &mut work, a));
                    }
                }
            }
            match &data.term {
                Term::Branch(c, ..) => mark(&mut self.scratch.hot_needed, &mut work, *c),
                Term::Leave(_, s) => Self::visit_snap(self.f, *s, |a| mark(&mut self.scratch.hot_needed, &mut work, a)),
                Term::Jump(_) | Term::Enter(_) => {}
            }
        }
        while let Some(v) = work.pop() {
            let op = &self.f.inst(v).op;
            if matches!(op, IrOp::Param) {
                let (b, i) = param_place[v.0 as usize];
                for e in &into[b] {
                    mark(&mut self.scratch.hot_needed, &mut work, e.args[i]);
                }
            } else {
                Self::visit_operands(self.f, op, |a| mark(&mut self.scratch.hot_needed, &mut work, a));
            }
        }

        // Pass 2: total needed values (hot + rare cold exits).
        self.scratch.needed.copy_from_slice(&self.scratch.hot_needed);
        for data in &self.f.blocks {
            for &v in &data.insts {
                let op = &self.f.inst(v).op;
                if !Self::is_pure(op)
                    && let Some(s) = op.exit()
                    && !Self::op_snap_is_hot(op)
                    && self.op_can_leave(op)
                {
                    Self::visit_snap(self.f, s, |a| mark(&mut self.scratch.needed, &mut work, a));
                }
            }
        }
        while let Some(v) = work.pop() {
            let op = &self.f.inst(v).op;
            if matches!(op, IrOp::Param) {
                let (b, i) = param_place[v.0 as usize];
                for e in &into[b] {
                    mark(&mut self.scratch.needed, &mut work, e.args[i]);
                }
            } else {
                Self::visit_operands(self.f, op, |a| mark(&mut self.scratch.needed, &mut work, a));
            }
        }

        // Pass 3: every needed value that cannot be cold-rematerialized (e.g., Param, Get, Compute, Fma, V128)
        // must also be emitted hot along with its transitive inputs.
        for v_idx in 0..ni {
            if self.scratch.needed[v_idx] && !self.scratch.hot_needed[v_idx] {
                let v = Value(v_idx as u32);
                if !self.is_cold_remat_op(v)
                    && !matches!(self.f.inst(v).op, IrOp::Const(_) | IrOp::Assumed(_) | IrOp::Vector(_))
                {
                    mark(&mut self.scratch.hot_needed, &mut work, v);
                }
            }
        }
        while let Some(v) = work.pop() {
            let op = &self.f.inst(v).op;
            if matches!(op, IrOp::Param) {
                let (b, i) = param_place[v.0 as usize];
                for e in &into[b] {
                    mark(&mut self.scratch.hot_needed, &mut work, e.args[i]);
                }
            } else {
                Self::visit_operands(self.f, op, |a| mark(&mut self.scratch.hot_needed, &mut work, a));
            }
        }

        // Everything remaining in `needed \ hot_needed` (except Const/Assumed/Vector) is a pure cold-only expression!
        let mut cold_count = 0usize;
        for &b in &self.scratch.order {
            for &v in &self.f.blocks[b].insts {
                let idx = v.0 as usize;
                if cold_count >= 250 || !self.scratch.needed[idx] || self.scratch.hot_needed[idx] {
                    continue;
                }
                if self.is_cold_remat_op(v) {
                    self.scratch.cold_only[idx] = true;
                    cold_count += 1;
                }
            }
        }
        // If we hit the 250 cap, ensure any operand of a capped (now-hot) op is not marked cold_only.
        if cold_count >= 250 {
            for v_idx in 0..ni {
                if self.scratch.needed[v_idx] && !self.scratch.cold_only[v_idx] {
                    let v = Value(v_idx as u32);
                    if !matches!(self.f.inst(v).op, IrOp::Const(_) | IrOp::Assumed(_) | IrOp::Vector(_)) {
                        mark(&mut self.scratch.hot_needed, &mut work, v);
                    }
                }
            }
            while let Some(v) = work.pop() {
                self.scratch.cold_only[v.0 as usize] = false;
                let op = &self.f.inst(v).op;
                if !matches!(op, IrOp::Param) {
                    Self::visit_operands(self.f, op, |a| mark(&mut self.scratch.hot_needed, &mut work, a));
                }
            }
        }

        // Count total uses and snapshot/edge uses of every emitted value (walking through cold_only DAGs).
        for data in &self.f.blocks {
            for &v in &data.insts {
                if !self.scratch.needed[v.0 as usize] || self.scratch.cold_only[v.0 as usize] {
                    continue;
                }
                let op = &self.f.inst(v).op;
                Self::visit_operands(self.f, op, |a| self.scratch.uses[a.0 as usize] += 1);
                if let Some(s) = op.exit()
                    && self.op_can_leave(op)
                {
                    Self::visit_snap(self.f, s, |a| {
                        Self::walk_cold_leaves(self.f, &self.scratch.cold_only, a, &mut |leaf| {
                            self.scratch.uses[leaf.0 as usize] += 1;
                            self.scratch.snap_or_edge_uses[leaf.0 as usize] += 1;
                        });
                    });
                }
            }
            match &data.term {
                Term::Branch(c, ..) => self.scratch.uses[c.0 as usize] += 1,
                Term::Leave(_, s) => Self::visit_snap(self.f, *s, |a| {
                    self.scratch.uses[a.0 as usize] += 1;
                    self.scratch.snap_or_edge_uses[a.0 as usize] += 1;
                }),
                Term::Jump(_) | Term::Enter(_) => {}
            }
            for e in data.term.edges() {
                let params = &self.f.blocks[e.to.0 as usize].params;
                for (&a, &p) in e.args.iter().zip(params) {
                    if self.scratch.needed[p.0 as usize] {
                        self.scratch.uses[a.0 as usize] += 1;
                        self.scratch.snap_or_edge_uses[a.0 as usize] += 1;
                    }
                }
            }
        }
    }

    /// Loop-aware linear-scan virtual register slot allocation.
    fn allocate_locs(&mut self) {
        let ni = self.f.insts.len();
        let nb = self.f.blocks.len();
        self.scratch.locs.clear();
        self.scratch.locs.resize(ni, VLoc::Dead);

        // Check whether pinned registers are ever modified inside the function (by Sync or Call).
        let pin_regs = self.setup.tuning.pinned;
        let mut pin_modified_in_fn = [false; 2];
        for data in &self.f.blocks {
            for &v in &data.insts {
                match self.f.inst(v).op {
                    IrOp::Sync { exit } => {
                        for &(r, _) in self.f.snap(exit).1 {
                            for i in 0..2 {
                                if pin_regs[i] == Some(r) {
                                    pin_modified_in_fn[i] = true;
                                }
                            }
                        }
                    }
                    IrOp::Call { helper, exit, .. } => {
                        for &r in &self.setup.setup.guest.helpers[helper.0 as usize].writes {
                            for i in 0..2 {
                                if pin_regs[i] == Some(r) {
                                    pin_modified_in_fn[i] = true;
                                }
                            }
                        }
                        for &(r, _) in self.f.snap(exit).1 {
                            for i in 0..2 {
                                if pin_regs[i] == Some(r) {
                                    pin_modified_in_fn[i] = true;
                                }
                            }
                        }
                    }
                    _ => {}
                }
            }
        }

        // Assign linear program points to every block and instruction in RPO order, plus per-block indices.
        let mut blk_start = vec![0usize; nb];
        let mut blk_end = vec![0usize; nb];
        let mut blk_len = vec![0u32; nb];
        let mut def_pt = vec![usize::MAX; ni];
        let mut def_k = vec![0u32; ni];
        let mut last_use = vec![0usize; ni];
        let mut val_blk = vec![usize::MAX; ni];
        let mut pt = 0usize;

        for &b in &self.scratch.order {
            blk_start[b] = pt;
            let data = &self.f.blocks[b];
            for &p in &data.params {
                val_blk[p.0 as usize] = b;
                if self.scratch.needed[p.0 as usize] {
                    def_pt[p.0 as usize] = pt;
                    def_k[p.0 as usize] = 0;
                    last_use[p.0 as usize] = pt;
                }
            }
            pt += 1;
            for (k, &v) in data.insts.iter().enumerate() {
                val_blk[v.0 as usize] = b;
                if self.scratch.needed[v.0 as usize] && !self.scratch.cold_only[v.0 as usize] {
                    def_pt[v.0 as usize] = pt;
                    def_k[v.0 as usize] = (k + 1) as u32;
                    last_use[v.0 as usize] = pt;
                }
                pt += 1;
            }
            blk_end[b] = pt;
            blk_len[b] = (data.insts.len() + 1) as u32;
            pt += 1;
        }

        let mut pin_use_safe = vec![true; ni]; // whether a Get(pin) is only used before any pin modification

        // Track last point in each block before pin0/pin1 is modified.
        let mut first_pin_mod = vec![[usize::MAX; 2]; nb];
        for &b in &self.scratch.order {
            let data = &self.f.blocks[b];
            for (k, &v) in data.insts.iter().enumerate() {
                let inst_pt = blk_start[b] + 1 + k;
                match self.f.inst(v).op {
                    IrOp::Sync { exit } => {
                        for &(r, _) in self.f.snap(exit).1 {
                            for i in 0..2 {
                                if pin_regs[i] == Some(r) && first_pin_mod[b][i] == usize::MAX {
                                    first_pin_mod[b][i] = inst_pt;
                                }
                            }
                        }
                    }
                    IrOp::Call { helper, exit, .. } => {
                        for &r in &self.setup.setup.guest.helpers[helper.0 as usize].writes {
                            for i in 0..2 {
                                if pin_regs[i] == Some(r) && first_pin_mod[b][i] == usize::MAX {
                                    first_pin_mod[b][i] = inst_pt;
                                }
                            }
                        }
                        for &(r, _) in self.f.snap(exit).1 {
                            for i in 0..2 {
                                if pin_regs[i] == Some(r) && first_pin_mod[b][i] == usize::MAX {
                                    first_pin_mod[b][i] = inst_pt;
                                }
                            }
                        }
                    }
                    _ => {}
                }
            }
        }

        // Exact CFG block-level liveness (upward-exposed uses + per-block local last-use).
        let words = ni.div_ceil(64).max(1);
        let mut live_in = vec![0u64; nb * words];
        let mut live_out = vec![0u64; nb * words];
        let mut blk_use_list: Vec<Vec<(u32, u32)>> = vec![Vec::new(); nb]; // (val_idx, max_k_in_b)
        let mut seen_blk = vec![usize::MAX; ni];
        let mut seen_pos = vec![0usize; ni];

        let mut record_use = |v: Value, use_b: usize, use_pt: usize, use_k: u32| {
            let idx = v.0 as usize;
            if use_pt > last_use[idx] {
                last_use[idx] = use_pt;
            }
            if val_blk[idx] != use_b {
                live_in[use_b * words + (idx >> 6)] |= 1u64 << (idx & 63);
            }
            if seen_blk[idx] != use_b {
                seen_blk[idx] = use_b;
                seen_pos[idx] = blk_use_list[use_b].len();
                blk_use_list[use_b].push((idx as u32, use_k));
            } else {
                let p = seen_pos[idx];
                if use_k > blk_use_list[use_b][p].1 {
                    blk_use_list[use_b][p].1 = use_k;
                }
            }
            if let IrOp::Get(r) = self.f.inst(v).op {
                for i in 0..2 {
                    if pin_regs[i] == Some(r)
                        && pin_modified_in_fn[i]
                        && (use_b != val_blk[idx] || use_pt > first_pin_mod[use_b][i])
                    {
                        pin_use_safe[idx] = false;
                    }
                }
            }
        };

        for &b in &self.scratch.order {
            let data = &self.f.blocks[b];
            for (k, &v) in data.insts.iter().enumerate() {
                if !self.scratch.needed[v.0 as usize] || self.scratch.cold_only[v.0 as usize] {
                    continue;
                }
                let inst_pt = blk_start[b] + 1 + k;
                let use_k = (k + 1) as u32;
                let op = &self.f.inst(v).op;
                Self::visit_operands(self.f, op, |a| record_use(a, b, inst_pt, use_k));
                if let Some(s) = op.exit()
                    && self.op_can_leave(op)
                {
                    Self::visit_snap(self.f, s, |a| {
                        Self::walk_cold_leaves(self.f, &self.scratch.cold_only, a, &mut |leaf| {
                            record_use(leaf, b, inst_pt, use_k);
                        });
                    });
                }
            }
            let end_pt = blk_end[b];
            let end_k = blk_len[b];
            match &data.term {
                Term::Branch(c, ..) => record_use(*c, b, end_pt, end_k),
                Term::Leave(_, s) => Self::visit_snap(self.f, *s, |a| record_use(a, b, end_pt, end_k)),
                Term::Jump(_) | Term::Enter(_) => {}
            }
            for e in data.term.edges() {
                let params = &self.f.blocks[e.to.0 as usize].params;
                for (&a, &p) in e.args.iter().zip(params) {
                    if self.scratch.needed[p.0 as usize] {
                        record_use(a, b, end_pt, end_k);
                    }
                }
            }
        }

        // Precompute per-block def masks (so backward dataflow subtracts defs cleanly in O(words)).
        let mut blk_defs = vec![0u64; nb * words];
        let mut blk_params = vec![0u64; nb * words];
        for &b in &self.scratch.order {
            let data = &self.f.blocks[b];
            for &p in &data.params {
                let idx = p.0 as usize;
                blk_defs[b * words + (idx >> 6)] |= 1u64 << (idx & 63);
                blk_params[b * words + (idx >> 6)] |= 1u64 << (idx & 63);
            }
            for &v in &data.insts {
                let idx = v.0 as usize;
                blk_defs[b * words + (idx >> 6)] |= 1u64 << (idx & 63);
            }
        }

        // Backward dataflow fixed-point over reversed RPO (bounded at 16 iterations, converges in 2-3).
        let use_exact_liveness = nb * words <= 16_384;
        if use_exact_liveness {
            for _ in 0..16 {
                let mut changed = false;
                for &b in self.scratch.order.iter().rev() {
                    for e in self.f.blocks[b].term.edges() {
                        let succ = e.to.0 as usize;
                        for w in 0..words {
                            let s_in = live_in[succ * words + w] & !blk_params[succ * words + w];
                            let prev_out = live_out[b * words + w];
                            let next_out = prev_out | s_in;
                            if next_out != prev_out {
                                live_out[b * words + w] = next_out;
                                changed = true;
                            }
                        }
                    }
                    for w in 0..words {
                        let add = live_out[b * words + w] & !blk_defs[b * words + w];
                        let prev_in = live_in[b * words + w];
                        let next_in = prev_in | add;
                        if next_in != prev_in {
                            live_in[b * words + w] = next_in;
                            changed = true;
                        }
                    }
                }
                if !changed {
                    break;
                }
            }
            // Update `last_use` to cover every block where `v` is live-in or live-out.
            for &b in &self.scratch.order {
                let end_pt = blk_end[b];
                for w in 0..words {
                    let mut bits = live_out[b * words + w];
                    while bits != 0 {
                        let bit = bits.trailing_zeros() as usize;
                        bits &= bits - 1;
                        let idx = (w << 6) + bit;
                        if idx < ni && end_pt > last_use[idx] {
                            last_use[idx] = end_pt;
                        }
                    }
                }
            }
        } else {
            // Fallback for gigantic functions: bounded backedge interval extension.
            let mut backedges = Vec::new();
            for &b in &self.scratch.order {
                let b_pos = self.scratch.pos[b];
                for e in self.f.blocks[b].term.edges() {
                    let to = e.to.0 as usize;
                    if self.scratch.pos[to] <= b_pos {
                        backedges.push((blk_start[to], blk_end[b]));
                    }
                }
            }
            for _ in 0..8 {
                let mut changed = false;
                for v in 0..ni {
                    if def_pt[v] == usize::MAX {
                        continue;
                    }
                    for &(hdr_start, back_end) in &backedges {
                        if def_pt[v] < hdr_start && last_use[v] >= hdr_start && last_use[v] < back_end {
                            last_use[v] = back_end;
                            changed = true;
                        }
                    }
                }
                if !changed {
                    break;
                }
            }
        }

        // Check which `Trunc(I64 -> I32)` values are only ever read by 32-bit-truncating ops (so they can alias their I64 input!).
        let mut trunc_alias_unsafe = vec![false; ni];
        for data in &self.f.blocks {
            for &v in &data.insts {
                if !self.scratch.needed[v.0 as usize] || self.scratch.cold_only[v.0 as usize] {
                    continue;
                }
                let inst = self.f.inst(v);
                match inst.op {
                    IrOp::Bin(_, a, b) if inst.ty == Some(Type::I32) => {
                        let _ = (a, b);
                    }
                    IrOp::Un(_, a) if inst.ty == Some(Type::I32) => {
                        let _ = a;
                    }
                    IrOp::Cmp(_, a, b) if self.f.inst(a).ty == Some(Type::I32) => {
                        let _ = (a, b);
                    }
                    IrOp::Cast(Cast::SExt, a) if self.f.inst(a).ty == Some(Type::I32) => {}
                    IrOp::Cast(Cast::FWiden, a) => {
                        let _ = a;
                    }
                    IrOp::Cast(Cast::SToF, a) if self.f.inst(a).ty == Some(Type::I32) => {}
                    IrOp::Cast(Cast::FToS, a) if self.f.inst(a).ty == Some(Type::I32) => {}
                    IrOp::Cast(Cast::FToF, a) if self.f.inst(a).ty == Some(Type::I32) => {}
                    IrOp::Fma { a, b, c, .. } if self.f.inst(a).ty == Some(Type::I32) => {
                        let _ = (a, b, c);
                    }
                    IrOp::Store { acc, base, value, .. } => {
                        if self.setup.setup.guest.spaces[acc.space.0 as usize].addr == Type::I64 {
                            trunc_alias_unsafe[base.0 as usize] = true;
                        }
                        if acc.bytes > 4 {
                            trunc_alias_unsafe[value.0 as usize] = true;
                        }
                    }
                    IrOp::Load { acc, base, .. } => {
                        if self.setup.setup.guest.spaces[acc.space.0 as usize].addr == Type::I64 {
                            trunc_alias_unsafe[base.0 as usize] = true;
                        }
                    }
                    other => {
                        Self::visit_operands(self.f, &other, |a| trunc_alias_unsafe[a.0 as usize] = true);
                    }
                }
                if let Some(s) = inst.op.exit()
                    && self.op_can_leave(&inst.op)
                {
                    Self::visit_snap(self.f, s, |a| {
                        Self::walk_cold_leaves(self.f, &self.scratch.cold_only, a, &mut |leaf| {
                            trunc_alias_unsafe[leaf.0 as usize] = true;
                        });
                    });
                }
            }
            match &data.term {
                Term::Branch(c, ..) => trunc_alias_unsafe[c.0 as usize] = true,
                Term::Leave(_, s) => Self::visit_snap(self.f, *s, |a| trunc_alias_unsafe[a.0 as usize] = true),
                Term::Jump(_) | Term::Enter(_) => {}
            }
            for e in data.term.edges() {
                for &a in &e.args {
                    trunc_alias_unsafe[a.0 as usize] = true;
                }
            }
        }

        // Identify ZExt and safe Trunc(I64->I32) aliases.
        let mut zext_root: Vec<usize> = (0..ni).collect();
        for &b in &self.scratch.order {
            for &v in &self.f.blocks[b].insts {
                let idx = v.0 as usize;
                if !self.scratch.needed[idx] || self.scratch.cold_only[idx] {
                    continue;
                }
                let inst = self.f.inst(v);
                let alias_src = match inst.op {
                    IrOp::Cast(Cast::ZExt, a)
                        if inst.ty != Some(Type::V128)
                            && self.f.inst(a).ty != Some(Type::V128)
                            && !self.scratch.cold_only[a.0 as usize] =>
                    {
                        Some(a)
                    }
                    IrOp::Cast(Cast::Trunc, a)
                        if inst.ty == Some(Type::I32)
                            && self.f.inst(a).ty == Some(Type::I64)
                            && !trunc_alias_unsafe[idx]
                            && !self.scratch.cold_only[a.0 as usize] =>
                    {
                        Some(a)
                    }
                    _ => None,
                };
                if let Some(a) = alias_src {
                    let root = zext_root[a.0 as usize];
                    let root_is_mod_pin = matches!(self.f.inst(Value(root as u32)).op, IrOp::Get(r)
                        if (pin_regs[0] == Some(r) && pin_modified_in_fn[0])
                        || (pin_regs[1] == Some(r) && pin_modified_in_fn[1]));
                    if !root_is_mod_pin {
                        zext_root[idx] = root;
                    }
                }
            }
        }
        // Build exact per-block live ranges `(block_id, lo_k, hi_k)` for interference-aware coalescing!
        let mut ranges: Vec<Vec<(u32, u32, u32)>> = if use_exact_liveness { vec![Vec::new(); ni] } else { Vec::new() };
        if use_exact_liveness {
            // Map each (b, v) -> local max_k quickly using blk_use_list.
            let mut local_end = vec![0u32; ni];
            let mut local_mark = vec![usize::MAX; ni];
            for &b in &self.scratch.order {
                for &(vi, mk) in &blk_use_list[b] {
                    local_mark[vi as usize] = b;
                    local_end[vi as usize] = mk;
                }
                let data = &self.f.blocks[b];
                let end_k = blk_len[b];
                // Live-in values (not defined in `b`).
                for w in 0..words {
                    let mut bits = live_in[b * words + w];
                    while bits != 0 {
                        let bit = bits.trailing_zeros() as usize;
                        bits &= bits - 1;
                        let idx = (w << 6) + bit;
                        if idx >= ni || !self.scratch.needed[idx] || self.scratch.cold_only[idx] {
                            continue;
                        }
                        let is_out = (live_out[b * words + w] & (1u64 << bit)) != 0;
                        let hi = if is_out {
                            end_k
                        } else if local_mark[idx] == b {
                            local_end[idx]
                        } else {
                            0
                        };
                        ranges[idx].push((b as u32, 0, hi));
                    }
                }
                // Defined in `b` (params and insts).
                for &p in &data.params {
                    let idx = p.0 as usize;
                    if !self.scratch.needed[idx] {
                        continue;
                    }
                    let is_out = (live_out[b * words + (idx >> 6)] & (1u64 << (idx & 63))) != 0;
                    let hi = if is_out {
                        end_k
                    } else if local_mark[idx] == b {
                        local_end[idx]
                    } else {
                        0
                    };
                    ranges[idx].push((b as u32, 0, hi));
                }
                for &v in &data.insts {
                    let idx = v.0 as usize;
                    if !self.scratch.needed[idx] || self.scratch.cold_only[idx] {
                        continue;
                    }
                    let lo = def_k[idx];
                    let is_out = (live_out[b * words + (idx >> 6)] & (1u64 << (idx & 63))) != 0;
                    let hi = if is_out {
                        end_k
                    } else if local_mark[idx] == b {
                        local_end[idx].max(lo)
                    } else {
                        lo
                    };
                    ranges[idx].push((b as u32, lo, hi));
                }
            }
            // Merge alias ranges into their root!
            for idx in 0..ni {
                let root = zext_root[idx];
                if root != idx && !ranges[idx].is_empty() {
                    let alias_r = std::mem::take(&mut ranges[idx]);
                    for (b, lo, hi) in alias_r {
                        if let Some(entry) = ranges[root].iter_mut().find(|e| e.0 == b) {
                            entry.1 = entry.1.min(lo);
                            entry.2 = entry.2.max(hi);
                        } else {
                            ranges[root].push((b, lo, hi));
                        }
                    }
                }
            }
            for r in &mut ranges {
                if r.len() > 1 {
                    r.sort_unstable_by_key(|e| e.0);
                }
            }
        }
        // Extend each ZExt/Trunc root's flat live range to cover all its aliases!
        for idx in 0..ni {
            let root = zext_root[idx];
            if root != idx && def_pt[idx] != usize::MAX {
                last_use[root] = last_use[root].max(last_use[idx]);
                pin_use_safe[root] &= pin_use_safe[idx];
            }
        }

        // Build phi coalescing hints (backedge arg -> param, and param -> forward-edge arg).
        let mut phi_hint: Vec<Option<usize>> = vec![None; ni];
        let mut is_param = vec![false; ni];
        for &b in &self.scratch.order {
            let b_pos = self.scratch.pos[b];
            for &p in &self.f.blocks[b].params {
                is_param[p.0 as usize] = true;
            }
            for e in self.f.blocks[b].term.edges() {
                let to = e.to.0 as usize;
                let is_back = self.scratch.pos[to] <= b_pos;
                for (&p, &a) in self.f.blocks[to].params.iter().zip(&e.args) {
                    if !self.scratch.needed[p.0 as usize] {
                        continue;
                    }
                    let root_a = zext_root[a.0 as usize];
                    if is_back {
                        // Backedge arg wants the exact same slot as the loop header param!
                        phi_hint[root_a] = Some(p.0 as usize);
                    } else if phi_hint[p.0 as usize].is_none() {
                        // Param prefers its incoming forward-edge arg's slot if free.
                        phi_hint[p.0 as usize] = Some(root_a);
                    }
                }
            }
        }

        // Pre-classify constants and pinned registers.
        let mut to_alloc_scalar = Vec::new();
        let mut to_alloc_vec = Vec::new();
        for &b in &self.scratch.order {
            let data = &self.f.blocks[b];
            for &p in &data.params {
                if !self.scratch.needed[p.0 as usize] {
                    continue;
                }
                if self.f.inst(p).ty == Some(Type::V128) {
                    to_alloc_vec.push(p.0 as usize);
                } else {
                    to_alloc_scalar.push(p.0 as usize);
                }
            }
            for &v in &data.insts {
                let idx = v.0 as usize;
                if !self.scratch.needed[idx] {
                    continue;
                }
                if self.scratch.cold_only[idx] {
                    self.scratch.locs[idx] = VLoc::ColdOnly;
                    continue;
                }
                if zext_root[idx] != idx {
                    continue;
                }
                let inst = self.f.inst(v);
                match inst.op {
                    IrOp::Const(c) => {
                        self.scratch.locs[idx] = VLoc::Const(c);
                        continue;
                    }
                    IrOp::Assumed(i) => {
                        self.scratch.locs[idx] = VLoc::Const(self.f.assumptions[i as usize].value);
                        continue;
                    }
                    IrOp::Vector(i) => {
                        self.scratch.locs[idx] = VLoc::VecConst(i);
                        continue;
                    }
                    IrOp::Get(r) => {
                        if pin_regs[0] == Some(r) && pin_use_safe[idx] {
                            self.scratch.locs[idx] = VLoc::Pin0;
                            continue;
                        }
                        if pin_regs[1] == Some(r) && pin_use_safe[idx] {
                            self.scratch.locs[idx] = VLoc::Pin1;
                            continue;
                        }
                    }
                    _ => {}
                }
                let Some(ty) = inst.ty else { continue };
                if ty == Type::V128 {
                    to_alloc_vec.push(idx);
                } else {
                    to_alloc_scalar.push(idx);
                }
            }
        }

        // Interference-aware linear-scan slot assignment with lifetime-hole phi coalescing!
        let interferes = |ru: &[(u32, u32, u32)], rv: &[(u32, u32, u32)]| -> bool {
            let (mut i, mut j) = (0usize, 0usize);
            while i < ru.len() && j < rv.len() {
                let (bu, lou, hiu) = ru[i];
                let (bv, lov, hiv) = rv[j];
                if bu < bv {
                    i += 1;
                } else if bv < bu {
                    j += 1;
                } else {
                    if (lou == 0 && lov == 0) || (lou < hiv && lov < hiu) {
                        return true;
                    }
                    i += 1;
                    j += 1;
                }
            }
            false
        };

        let mut active_in_slot: Vec<Vec<usize>> = vec![Vec::new(); MAX_SCALAR_SLOTS];
        let mut free_scalar: Vec<u8> = (0..MAX_SCALAR_SLOTS as u8).rev().collect();
        let mut active_scalar: Vec<(usize, u8, usize)> = Vec::new(); // (last_use, slot, val_idx)
        for v in to_alloc_scalar {
            let start = def_pt[v];
            let allow_eq = !is_param[v];
            let mut i = 0;
            while i < active_scalar.len() {
                let expired = if allow_eq { active_scalar[i].0 <= start } else { active_scalar[i].0 < start };
                if expired {
                    let (_, slot, u) = active_scalar.swap_remove(i);
                    let list = &mut active_in_slot[slot as usize];
                    if let Some(p) = list.iter().position(|&x| x == u) {
                        list.swap_remove(p);
                    }
                    if list.is_empty() {
                        free_scalar.push(slot);
                    }
                } else {
                    i += 1;
                }
            }
            // Prefer phi-coalesced slot: either completely free OR non-interfering in a lifetime hole!
            let hinted = phi_hint[v].and_then(|h| match self.scratch.locs[h] {
                VLoc::VReg(s) => {
                    if let Some(pos) = free_scalar.iter().position(|&f| f == s) {
                        Some(free_scalar.swap_remove(pos))
                    } else if use_exact_liveness
                        && !active_in_slot[s as usize].iter().any(|&u| interferes(&ranges[u], &ranges[v]))
                    {
                        Some(s)
                    } else {
                        None
                    }
                }
                _ => None,
            });
            let slot = hinted.unwrap_or_else(|| {
                if let Some(s) = free_scalar.pop() {
                    s
                } else if use_exact_liveness {
                    // Fall back to any slot with a non-interfering lifetime hole.
                    (0..MAX_SCALAR_SLOTS)
                        .find(|&s| !active_in_slot[s].iter().any(|&u| interferes(&ranges[u], &ranges[v])))
                        .expect("region exceeded 250 simultaneously live scalar values") as u8
                } else {
                    panic!("region exceeded 250 simultaneously live scalar values");
                }
            });
            self.scratch.locs[v] = VLoc::VReg(slot);
            active_in_slot[slot as usize].push(v);
            active_scalar.push((last_use[v], slot, v));
        }

        // Propagate allocated locations to ZExt/Trunc aliases.
        self.scratch.elided_cast.clear();
        self.scratch.elided_cast.resize(ni, false);
        for idx in 0..ni {
            let root = zext_root[idx];
            if root != idx && self.scratch.needed[idx] {
                self.scratch.locs[idx] = self.scratch.locs[root];
                self.scratch.elided_cast[idx] = true;
            }
        }

        // Greedy linear-scan slot assignment for vector values.
        let mut free_vec: Vec<u8> = (0..MAX_VEC_SLOTS as u8).rev().collect();
        let mut active_vec: Vec<(usize, u8)> = Vec::new();
        for v in to_alloc_vec {
            let start = def_pt[v];
            let mut i = 0;
            while i < active_vec.len() {
                if active_vec[i].0 < start {
                    let (_, slot) = active_vec.swap_remove(i);
                    free_vec.push(slot);
                } else {
                    i += 1;
                }
            }
            let slot = free_vec.pop().expect("region exceeded 63 simultaneously live vector values");
            self.scratch.locs[v] = VLoc::Vec(slot);
            active_vec.push((last_use[v], slot));
        }
    }

    /// Interns a 64-bit constant for cold descriptors.
    fn intern_const(&mut self, val: u64) -> u16 {
        if let Some(&idx) = self.const_map.get(&val) {
            return idx;
        }
        let idx = u16::try_from(self.consts.len()).expect("too many cold constants");
        self.consts.push(val);
        self.const_map.insert(val, idx);
        idx
    }

    /// Interns a 128-bit constant vector and returns its byte offset in `vec_consts`.
    fn intern_vec_const(&mut self, vec_idx: u32) -> usize {
        if let Some(&off) = self.vec_const_map.get(&vec_idx) {
            return off;
        }
        let off = self.vec_consts.len();
        self.vec_consts.extend_from_slice(&self.f.vectors[vec_idx as usize].to_le_bytes());
        self.vec_const_map.insert(vec_idx, off);
        off
    }

    /// Describes where `v` is located for cold exit / helper / slow memory descriptors.
    fn cold_loc(&mut self, v: Value) -> (u8, u16) {
        match self.scratch.locs[v.0 as usize] {
            VLoc::VReg(s) => (LOC_VREG, u16::from(s)),
            VLoc::Pin0 => (LOC_PIN0, 0),
            VLoc::Pin1 => (LOC_PIN1, 0),
            VLoc::Const(c) => (LOC_CONST, self.intern_const(c)),
            VLoc::Vec(s) => (LOC_VEC, u16::from(s)),
            VLoc::VecConst(vi) => {
                let off = self.intern_vec_const(vi);
                (LOC_CONST, (off / 16) as u16)
            }
            VLoc::Dead | VLoc::ColdOnly => (LOC_NONE, 0),
        }
    }

    /// Like `cold_loc`, but also emits `CColdEval` entries for `VLoc::ColdOnly` expressions.
    fn cold_loc_eval(&mut self, v: Value, eval_start: usize, eval_map: &mut HashMap<Value, u16>) -> (u8, u16) {
        if self.scratch.locs[v.0 as usize] != VLoc::ColdOnly {
            return self.cold_loc(v);
        }
        if let Some(&idx) = eval_map.get(&v) {
            return (LOC_EVAL, idx);
        }
        let inst = *self.f.inst(v);
        let to = inst.ty.unwrap();
        let (kind, flags, a_v, b_v, c_v) = match inst.op {
            IrOp::Cast(Cast::ZExt, a) => (0u8, 0u8, a, None, None),
            IrOp::Cast(Cast::SExt, a) => {
                let from = self.f.inst(a).ty.unwrap();
                let fl = match (from, to) {
                    (Type::I1, Type::I32) => 0u8,
                    (Type::I1, Type::I64) => 1,
                    _ => 2,
                };
                (1, fl, a, None, None)
            }
            IrOp::Cast(Cast::Trunc, a) => (2, u8::from(to != Type::I1), a, None, None),
            IrOp::Cast(Cast::FToF, a) => (3, u8::from(to == Type::I32), a, None, None),
            IrOp::Cast(Cast::FWiden, a) => (4, 0, a, None, None),
            IrOp::Cast(Cast::FCut, a) => (5, 0, a, None, None),
            IrOp::Cast(Cast::SToF, a) => {
                let from = self.f.inst(a).ty.unwrap();
                let fl = u8::from(from == Type::I64) | (u8::from(to == Type::I64) << 1);
                (6, fl, a, None, None)
            }
            IrOp::Cast(Cast::FToS, a) => {
                let from = self.f.inst(a).ty.unwrap();
                let fl = u8::from(from == Type::I64) | (u8::from(to == Type::I64) << 1);
                (7, fl, a, None, None)
            }
            IrOp::Un(op, a) => {
                let wide = to == Type::I64;
                let fl = match (op, wide) {
                    (Un::Clz, false) => 0u8,
                    (Un::Clz, true) => 1,
                    (Un::SExt8, false) => 2,
                    (Un::SExt16, false) => 3,
                    (Un::SExt8, true) => 4,
                    (Un::SExt16, true) => 5,
                    _ => unreachable!(),
                };
                (8, fl, a, None, None)
            }
            IrOp::Bin(op, a, b) => {
                let k = if to == Type::I64 { 10u8 } else { 9u8 };
                let fl = match op {
                    Bin::Add => 0u8,
                    Bin::Sub => 1,
                    Bin::Mul => 2,
                    Bin::And => 3,
                    Bin::Or => 4,
                    Bin::Xor => 5,
                    Bin::Shl => 6,
                    Bin::ShrS => 7,
                    Bin::ShrU => 8,
                    Bin::Rotr => 9,
                    _ => unreachable!(),
                };
                (k, fl, a, Some(b), None)
            }
            IrOp::Cmp(op, a, b) => {
                let k = if self.f.inst(a).ty == Some(Type::I64) { 12u8 } else { 11u8 };
                (k, cmp_code(op), a, Some(b), None)
            }
            IrOp::Select(cond, a, b) => (13, 0, cond, Some(a), Some(b)),
            _ => unreachable!("unexpected cold_only op {:?}", inst.op),
        };
        let (a_kind, a_slot) = self.cold_loc_eval(a_v, eval_start, eval_map);
        let (b_kind, b_slot) = match b_v {
            Some(bv) => self.cold_loc_eval(bv, eval_start, eval_map),
            None => (LOC_NONE, 0),
        };
        let (c_kind, c_slot) = match c_v {
            Some(cv) => self.cold_loc_eval(cv, eval_start, eval_map),
            None => (LOC_NONE, 0),
        };
        let local_idx = u16::try_from(self.evals.len() - eval_start).expect("too many cold evals");
        self.evals.push(CColdEval { kind, flags, a_kind, b_kind, c_kind, _pad: 0, a_slot, b_slot, c_slot, _pad2: 0 });
        eval_map.insert(v, local_idx);
        (LOC_EVAL, local_idx)
    }

    fn ty_code(ty: Type) -> u8 {
        match ty {
            Type::I1 => 0,
            Type::I32 => 1,
            Type::I64 => 2,
            Type::V128 => 3,
        }
    }

    /// Builds a `CColdExit` + `Exit` pair for `snap` and returns its index in `self.cold`.
    fn add_cold_exit(&mut self, why: Why, snap: Snap) -> usize {
        let (s, map) = self.f.snap(snap);
        let write_start = self.writes.len();
        let eval_start = self.evals.len();
        let mut eval_map = HashMap::new();
        let pin_regs = self.setup.tuning.pinned;
        let guest = &self.setup.setup.guest;
        for &(r, v) in map {
            let d = &guest.regs[r.0 as usize];
            let (loc_kind, slot) = self.cold_loc_eval(v, eval_start, &mut eval_map);
            let pin_idx = if pin_regs[0] == Some(r) {
                1
            } else if pin_regs[1] == Some(r) {
                2
            } else {
                0
            };
            self.writes.push(CRegWrite {
                state_off: d.offset,
                reg_ty: Self::ty_code(d.ty),
                loc_kind,
                slot,
                pin_idx,
                _pad: [0; 3],
            });
        }
        let write_count = (self.writes.len() - write_start) as u32;

        let (pc_const, pc_loc_kind, pc_slot) = match s.pc {
            Pc::Const(p) => (Some(p), LOC_NONE, 0),
            Pc::Value(v) => {
                let (k, sl) = self.cold_loc_eval(v, eval_start, &mut eval_map);
                (None, k, sl)
            }
        };
        let (next_const, next_loc_kind, next_slot) = match s.next {
            None => (Some(NO_NEXT), LOC_NONE, 0),
            Some(Pc::Const(p)) => (Some(p), LOC_NONE, 0),
            Some(Pc::Value(v)) => {
                let (k, sl) = self.cold_loc_eval(v, eval_start, &mut eval_map);
                (None, k, sl)
            }
        };
        let eval_count = (self.evals.len() - eval_start) as u32;

        let idx = self.cold.len();
        self.exits.push(Exit { why, pc: pc_const, next: next_const, cycles: s.cycles });
        self.cold.push(CColdExit {
            writes: write_start as *const CRegWrite,
            evals: eval_start as *const CColdEval,
            write_count,
            eval_count,
            pc_loc_kind,
            next_loc_kind,
            pc_slot,
            next_slot,
            ..Default::default()
        });
        idx
    }

    fn add_cold_stub(&mut self, cold_idx: usize) -> usize {
        let id = self.cold_stubs.len();
        self.cold_stubs.push(ColdStub { cold_idx, word_pos: 0 });
        id
    }

    /// Ensures `v` is in a scalar `vregs` slot (returning that slot; uses `scratch` if `v` is Const/Pin).
    fn ensure_vreg(&mut self, v: Value, scratch: u8) -> u8 {
        match self.scratch.locs[v.0 as usize] {
            VLoc::VReg(s) => s,
            VLoc::Pin0 => {
                self.push_op(enc(Op::MovP0ToV, scratch, 0, 0));
                scratch
            }
            VLoc::Pin1 => {
                self.push_op(enc(Op::MovP1ToV, scratch, 0, 0));
                scratch
            }
            VLoc::Const(c) => {
                self.emit_const_to_v(scratch, c);
                scratch
            }
            VLoc::Dead | VLoc::ColdOnly | VLoc::Vec(_) | VLoc::VecConst(_) => {
                unreachable!("expected scalar value v{}", v.0)
            }
        }
    }

    fn ensure_vec(&mut self, v: Value, scratch: u8) -> u8 {
        match self.scratch.locs[v.0 as usize] {
            VLoc::Vec(s) => s,
            VLoc::VecConst(vi) => {
                let off = self.intern_vec_const(vi);
                self.push_op(enc(Op::VecConst, scratch, 0, 0));
                let p = self.code.len();
                self.code.push(0);
                self.vec_const_patches.push((p, off));
                scratch
            }
            _ => unreachable!("expected vector value v{}", v.0),
        }
    }

    fn emit_const_to_v(&mut self, dst: u8, c: u64) {
        if c <= u32::MAX as u64 {
            self.push_op(enc(Op::Const32ToV, dst, 0, c as u32));
        } else {
            self.push_op(enc(Op::Const64ToV, dst, 0, 0));
            self.code.push(c);
        }
        self.live_acc_i = None;
    }

    fn vreg_dst(&self, v: Value) -> u8 {
        match self.scratch.locs[v.0 as usize] {
            VLoc::VReg(s) => s,
            _ => unreachable!("expected VReg dst for v{}", v.0),
        }
    }

    fn vec_dst(&self, v: Value) -> u8 {
        match self.scratch.locs[v.0 as usize] {
            VLoc::Vec(s) => s,
            _ => unreachable!("expected Vec dst for v{}", v.0),
        }
    }

    fn const_val(&self, v: Value) -> Option<u64> {
        match self.scratch.locs[v.0 as usize] {
            VLoc::Const(c) => Some(c),
            _ => None,
        }
    }

    /// True if `v` is an `Op::Cmp` defined in `b` whose ONLY use is the branch terminator.
    fn is_single_use(&self, v: Value) -> bool {
        self.scratch.uses[v.0 as usize] == 1 && self.scratch.snap_or_edge_uses[v.0 as usize] == 0
    }

    fn emit_block(&mut self, b: usize, next_b: Option<usize>) {
        // Entry blocks need the 8-byte `setup_ptr` header right before their first instruction!
        if self.is_entry_block[b] {
            self.code.push(self.setup.c_ptr() as u64);
        }
        self.block_pos[b] = self.code.len();
        self.live_acc_i = None;
        self.live_acc_f = None;
        self.acc_only_pending = false;

        // If b0 has non-constant instructions before Term::Enter, emit them at each entry block.
        if b != 0 && self.is_entry_block[b] && matches!(self.f.blocks[0].term, Term::Enter(_)) {
            let b0_insts = self.f.blocks[0].insts.clone();
            for v in b0_insts {
                if self.scratch.needed[v.0 as usize]
                    && !self.scratch.cold_only[v.0 as usize]
                    && !matches!(self.f.inst(v).op, IrOp::Const(_) | IrOp::Assumed(_) | IrOp::Vector(_))
                {
                    self.emit_inst(v);
                }
            }
        }

        // Emit seen-block note if present.
        if let Some(note) = self.f.notes.get(b).copied().flatten() {
            self.push_op(enc(Op::Note, 1u8 << note.bit, 0, 0));
            self.code.push(note.byte as u64);
        }

        let insts = &self.f.blocks[b].insts;
        let term = &self.f.blocks[b].term;

        // Check if we can fold trailing `Tick(n)` into the terminator or a trailing `Poll`.
        let mut pending_tick: u32 = 0;
        let mut end_idx = insts.len();

        // Detect fusible trailing patterns:
        // Pattern 1: `[..., Tick(n)]` followed by `Jump` / `Branch` / `Leave`
        // Pattern 2: `[..., Tick(n), Poll]` followed by `Jump`
        // Pattern 3: `[..., (optional Or+And / Add/Sub / And), Cmp, (optional Tick(n))]` followed by `Branch(cmp, ...)`
        let mut fused_poll_snap: Option<Snap> = None;
        let mut fused_cmp_val: Option<Value> = None;
        let mut fused_pre_cmp: Option<Value> = None;
        let mut fused_pre_or: Option<Value> = None;

        if end_idx > 0
            && let IrOp::Poll { exit } = self.f.inst(insts[end_idx - 1]).op
            && matches!(term, Term::Jump(_))
        {
            fused_poll_snap = Some(exit);
            end_idx -= 1;
            if end_idx > 0
                && let IrOp::Tick(n) = self.f.inst(insts[end_idx - 1]).op
            {
                pending_tick = n;
                end_idx -= 1;
            }
        } else {
            if end_idx > 0
                && let IrOp::Tick(n) = self.f.inst(insts[end_idx - 1]).op
            {
                pending_tick = n;
                end_idx -= 1;
            }
            // Subtract any tick that was hoisted into our unique predecessor!
            let hoisted = self.hoisted_tick[b];
            if hoisted > 0 {
                pending_tick = pending_tick.saturating_sub(hoisted);
            }
            // Hoist common tick from BOTH unique-predecessor branch targets when safe!
            if let Term::Branch(_, t_edge, f_edge) = term {
                let bt = t_edge.to.0 as usize;
                let bf = f_edge.to.0 as usize;
                if bt != bf {
                    let nt = self.hoistable_branch_tick(bt);
                    let nf = self.hoistable_branch_tick(bf);
                    let common = nt.min(nf);
                    if common > 0 && pending_tick + common <= 255 {
                        pending_tick += common;
                        self.hoisted_tick[bt] += common;
                        self.hoisted_tick[bf] += common;
                    }
                }
            }
            if end_idx > 0
                && let Term::Branch(cond, ..) = term
                && *cond == insts[end_idx - 1]
                && self.is_single_use(*cond)
                && matches!(
                    self.f.inst(*cond).op,
                    IrOp::Cmp(Cmp::Eq | Cmp::Ne | Cmp::SLt | Cmp::SLe | Cmp::ULt | Cmp::ULe, ..)
                )
            {
                fused_cmp_val = Some(*cond);
                end_idx -= 1;

                // Look past non-emitting Consts/dead/cold-only/elided insts for a fusible preceding Add32/Sub32 or (Or32+)And32!
                let mut scan = end_idx;
                while scan > 0 {
                    let pv = insts[scan - 1];
                    if !self.scratch.needed[pv.0 as usize]
                        || self.scratch.cold_only[pv.0 as usize]
                        || self.scratch.elided_cast[pv.0 as usize]
                        || matches!(self.f.inst(pv).op, IrOp::Const(_) | IrOp::Assumed(_))
                    {
                        scan -= 1;
                        continue;
                    }
                    if self.can_fuse_pre_cmp(pv, *cond, pending_tick) {
                        fused_pre_cmp = Some(pv);
                        end_idx = scan - 1;
                        // Also check if `pv` is And32(or_v, u8_mask) preceded by single-use `or_v = Or32(x, y)`!
                        if let IrOp::Bin(Bin::And, ax, am) = self.f.inst(pv).op {
                            let (and_lhs, mask_k) = if let Some(k) = self.const_val(am) {
                                (ax, k)
                            } else {
                                (am, self.const_val(ax).unwrap())
                            };
                            if u8::try_from(mask_k as u32).is_ok() && self.is_single_use(and_lhs) {
                                let mut scan2 = end_idx;
                                while scan2 > 0 {
                                    let ov = insts[scan2 - 1];
                                    if !self.scratch.needed[ov.0 as usize]
                                        || self.scratch.cold_only[ov.0 as usize]
                                        || self.scratch.elided_cast[ov.0 as usize]
                                        || matches!(self.f.inst(ov).op, IrOp::Const(_) | IrOp::Assumed(_))
                                    {
                                        scan2 -= 1;
                                        continue;
                                    }
                                    if ov == and_lhs
                                        && self.f.inst(ov).ty == Some(Type::I32)
                                        && let IrOp::Bin(Bin::Or, ox, oy) = self.f.inst(ov).op
                                        && matches!(self.scratch.locs[ox.0 as usize], VLoc::VReg(_))
                                        && matches!(self.scratch.locs[oy.0 as usize], VLoc::VReg(_))
                                    {
                                        fused_pre_or = Some(ov);
                                        end_idx = scan2 - 1;
                                    }
                                    break;
                                }
                            }
                        }
                        if fused_pre_or.is_none() && pending_tick > 0 {
                            // FusedAnd32ViCmp{Eq,Ne}0Br does not carry a tick; undo pre_cmp match.
                            fused_pre_cmp = None;
                            end_idx = scan;
                        }
                    }
                    break;
                }
            }
        }

        // Emit body instructions with peephole/superinstruction fusion!
        let mut i = 0;
        while i < end_idx {
            let v = insts[i];
            if !self.scratch.needed[v.0 as usize]
                || self.scratch.cold_only[v.0 as usize]
                || self.scratch.elided_cast[v.0 as usize]
            {
                i += 1;
                continue;
            }
            let was_acc_only = std::mem::take(&mut self.acc_only_pending);
            if !was_acc_only {
                // Try custom emulator superinstruction hooks first!
                if let Some(consumed) = self.try_custom_ops(b, &insts[i..end_idx]) {
                    i += consumed;
                    continue;
                }
                // Try built-in 2-op/3-op/4-op guest-agnostic fusions!
                if let Some(consumed) = self.try_builtin_fusion(&insts[i..end_idx]) {
                    i += consumed;
                    continue;
                }
            }
            // Check if `v` is single-use and its sole consumer is the very next emitted op reading `acc_i` / `acc_f`,
            // while never blocking a 2-op/3-op builtin fusion on that next op!
            let next_idx = self.next_emitted(insts, i + 1).filter(|&ni| ni < end_idx);
            let next_v = next_idx.map(|ni| insts[ni]);
            let next_can_fuse = next_idx.is_some_and(|ni| {
                self.next_emitted(insts, ni + 1)
                    .is_some_and(|n2| n2 < end_idx && self.would_fuse_pair(insts[ni], insts[n2]))
            });
            let to_acc_i = self.setup.custom_ops.is_empty()
                && !next_can_fuse
                && self.can_output_acc_i_only(v, next_v, fused_cmp_val, fused_pre_cmp, pending_tick, term);
            let to_acc_f = self.setup.custom_ops.is_empty()
                && !next_can_fuse
                && !to_acc_i
                && self.can_output_acc_f_only(v, next_v);
            self.emit_inst_acc(v, to_acc_i, to_acc_f);
            self.acc_only_pending = to_acc_i || to_acc_f;
            i += 1;
        }

        // Emit fused poll + jump, or fused (pre+)cmp + branch, or standard terminator.
        if let Some(poll_snap) = fused_poll_snap {
            let Term::Jump(edge) = term else { unreachable!() };
            self.emit_poll_and_jump(poll_snap, pending_tick, edge, next_b);
            return;
        }
        if let Some(cmp_v) = fused_cmp_val {
            let Term::Branch(_, t_edge, f_edge) = term else { unreachable!() };
            self.emit_fused_cmp_branch(fused_pre_or, fused_pre_cmp, cmp_v, pending_tick, t_edge, f_edge, next_b);
            return;
        }

        match term {
            Term::Jump(edge) => {
                let to = edge.to.0 as usize;
                let can_fall = next_b == Some(to) && !self.is_entry_block[to];
                if can_fall {
                    self.emit_edge_moves(edge);
                    if pending_tick > 0 {
                        self.push_op(enc(Op::Tick, 0, 0, pending_tick));
                    }
                } else {
                    self.emit_edge_moves_and_jmp(edge, pending_tick, to);
                }
            }
            Term::Branch(cond, t_edge, f_edge) => {
                self.emit_branch(*cond, pending_tick, t_edge, f_edge, next_b);
            }
            Term::Leave(how, snap) => {
                self.emit_leave(*how, *snap, pending_tick);
            }
            Term::Enter(_) => unreachable!("b0 with Enter is not emitted directly"),
        }
    }

    fn try_custom_ops(&mut self, _b: usize, slice: &[Value]) -> Option<usize> {
        if self.setup.custom_ops.is_empty() {
            return None;
        }
        for (idx, custom) in self.setup.custom_ops.iter().enumerate() {
            let op_id = BASE_OP_COUNT + idx as u16;
            let matcher = &custom.matcher;
            let mut vreg_of = |v: Value| match self.scratch.locs[v.0 as usize] {
                VLoc::VReg(s) => Some(s),
                _ => None,
            };
            let mut const_of = |v: Value| self.const_val(v);
            if let Some((consumed, words)) = matcher(self.f, slice, op_id, &mut vreg_of, &mut const_of) {
                for w in words {
                    self.push_op(w);
                }
                self.live_acc_i = None;
                self.live_acc_f = None;
                return Some(consumed);
            }
        }
        None
    }

    /// Returns the trailing tick amount of `b` that can be safely hoisted into `b`'s unique predecessor
    /// (only when `b` is not an entry, has 1 predecessor, no note, and no instruction that can leave/observe `cyc`).
    fn hoistable_branch_tick(&self, b: usize) -> u32 {
        if self.pred_count[b] != 1
            || self.is_entry_block[b]
            || self.f.notes.get(b).copied().flatten().is_some()
            || !matches!(self.f.blocks[b].term, Term::Jump(_))
        {
            return 0;
        }
        let insts = &self.f.blocks[b].insts;
        let Some(&last) = insts.last() else { return 0 };
        let IrOp::Tick(n) = self.f.inst(last).op else { return 0 };
        if n == 0 || n > 255 {
            return 0;
        }
        for &v in &insts[..insts.len() - 1] {
            if !self.scratch.needed[v.0 as usize] || self.scratch.cold_only[v.0 as usize] {
                continue;
            }
            let op = &self.f.inst(v).op;
            if !Self::is_pure(op) && !matches!(op, IrOp::Sync { .. }) {
                return 0;
            }
        }
        n
    }

    /// Checks whether `b` is a pure poll-jump loop latch block (`[Tick(t), Poll { exit }]` + `Jump(back)` with 0 moves).
    fn as_pure_poll_latch(&self, b: usize) -> Option<(u8, Snap, usize)> {
        if !self.setup.setup.layout.counts || self.is_entry_block[b] || self.f.notes.get(b).copied().flatten().is_some()
        {
            return None;
        }
        let data = &self.f.blocks[b];
        let Term::Jump(ref edge) = data.term else { return None };
        let (s, so, v, vo) = self.plan_edge_moves(edge);
        if !s.is_empty() || !so.is_empty() || !v.is_empty() || !vo.is_empty() {
            return None;
        }
        let mut tick = 0u32;
        let mut poll_snap = None;
        for &inst_v in &data.insts {
            if !self.scratch.needed[inst_v.0 as usize] || self.scratch.cold_only[inst_v.0 as usize] {
                continue;
            }
            match self.f.inst(inst_v).op {
                IrOp::Tick(n) if poll_snap.is_none() => tick += n,
                IrOp::Poll { exit } if poll_snap.is_none() => poll_snap = Some(exit),
                _ => return None,
            }
        }
        let snap = poll_snap?;
        if tick > 255 {
            return None;
        }
        Some((tick as u8, snap, edge.to.0 as usize))
    }

    /// Checks whether `pre_v` (an `Add32`/`Sub32` or `And32`) can fuse into `cmp_v + Branch`.
    fn can_fuse_pre_cmp(&self, pre_v: Value, cmp_v: Value, pending_tick: u32) -> bool {
        let IrOp::Cmp(cmp_op, ca, cb) = self.f.inst(cmp_v).op else { return false };
        if self.f.inst(pre_v).ty != Some(Type::I32) || self.f.inst(ca).ty != Some(Type::I32) {
            return false;
        }
        match self.f.inst(pre_v).op {
            IrOp::Bin(Bin::And, x, m) => {
                if !self.is_single_use(pre_v) || !matches!(cmp_op, Cmp::Eq | Cmp::Ne) {
                    return false;
                }
                let cmp_zero =
                    (ca == pre_v && self.const_val(cb) == Some(0)) || (cb == pre_v && self.const_val(ca) == Some(0));
                if !cmp_zero {
                    return false;
                }
                let mask = self.const_val(m).or_else(|| self.const_val(x));
                let val_v = if self.const_val(m).is_some() { x } else { m };
                if pending_tick == 0 {
                    mask.is_some_and(|k| u16::try_from(k as u32).is_ok())
                        && matches!(self.scratch.locs[val_v.0 as usize], VLoc::VReg(_))
                } else {
                    // Non-zero pending_tick is supported when fused with preceding Or32 (u8 mask + tick8)!
                    pending_tick <= 255
                        && mask.is_some_and(|k| u8::try_from(k as u32).is_ok())
                        && self.is_single_use(val_v)
                        && matches!(self.f.inst(val_v).op, IrOp::Bin(Bin::Or, ..))
                }
            }
            IrOp::Bin(op @ (Bin::Add | Bin::Sub), x, k) => {
                let Some(kc) = self.const_val(k) else { return false };
                let delta = if op == Bin::Add { kc as i32 } else { (kc as i32).wrapping_neg() };
                if i8::try_from(delta).is_err() {
                    return false;
                }
                // Must update the slot in-place so `vregs[a] += delta` is exact.
                let VLoc::VReg(dst) = self.scratch.locs[pre_v.0 as usize] else { return false };
                if self.scratch.locs[x.0 as usize] != VLoc::VReg(dst) {
                    return false;
                }
                if ca != pre_v {
                    return false;
                }
                if let Some(imm) = self.const_val(cb) {
                    if pending_tick != 0 {
                        return false;
                    }
                    match cmp_op {
                        Cmp::Eq | Cmp::Ne | Cmp::SLt => i16::try_from(imm as u32 as i32).is_ok(),
                        Cmp::ULt => u16::try_from(imm as u32).is_ok(),
                        _ => false,
                    }
                } else {
                    pending_tick <= 255
                        && matches!(cmp_op, Cmp::Ne | Cmp::ULt | Cmp::SLt)
                        && matches!(self.scratch.locs[cb.0 as usize], VLoc::VReg(_))
                }
            }
            _ => false,
        }
    }

    /// Guest-agnostic 2-instruction IR fusions:
    /// - `get32` + `get32` -> `Get32_2`, `get64` + `get64` -> `Get64_2`
    /// - `load32be` + `fwiden` -> `FusedLd32be(Mask)FwidenV`
    /// - `fcut` + `store32be` -> `FusedFcutSt32be(Mask)V`
    /// - `load32be` + `add32` (in-place accumulate) -> `FusedLd32be(Mask)Add32V`
    /// - `shl.32 x, imm` + `add.32 shl, y` -> `FusedShl32Add32V`
    /// - `rotr.32 x, imm` + `and.32 rotr, imm` -> `FusedRotr32And32Vi`
    /// - `tick(n)` + `poll` -> `PollTick` / `PollTickNostop`
    ///
    /// Finds the next actually-emitted instruction index in `slice[from..]`.
    fn next_emitted(&self, slice: &[Value], from: usize) -> Option<usize> {
        for (i, &v) in slice.iter().enumerate().skip(from) {
            if !self.scratch.needed[v.0 as usize]
                || self.scratch.cold_only[v.0 as usize]
                || self.scratch.elided_cast[v.0 as usize]
                || matches!(self.f.inst(v).op, IrOp::Const(_) | IrOp::Assumed(_) | IrOp::Vector(_))
            {
                continue;
            }
            return Some(i);
        }
        None
    }

    fn try_builtin_fusion(&mut self, slice: &[Value]) -> Option<usize> {
        if slice.len() < 2 {
            return None;
        }
        let v0 = slice[0];

        // Batch up to 4 consecutive non-pinned Get32 or Get64, skipping non-emitting ops!
        if let IrOp::Get(r0) = self.f.inst(v0).op {
            let pin = self.setup.tuning.pinned;
            let not_pin = |r| pin[0] != Some(r) && pin[1] != Some(r);
            let g0 = &self.setup.setup.guest.regs[r0.0 as usize];
            if not_pin(r0)
                && matches!(g0.ty, Type::I32 | Type::I64)
                && g0.offset <= u16::MAX as u32
                && let VLoc::VReg(d0) = self.scratch.locs[v0.0 as usize]
            {
                let mut gets: [(u8, u16, Value); 4] = [(d0, g0.offset as u16, v0); 4];
                let mut count = 1usize;
                let mut consumed = 1usize;
                let mut k = 1usize;
                while k < slice.len() && count < 4 {
                    let vk = slice[k];
                    if !self.scratch.needed[vk.0 as usize]
                        || self.scratch.cold_only[vk.0 as usize]
                        || self.scratch.elided_cast[vk.0 as usize]
                        || matches!(self.f.inst(vk).op, IrOp::Const(_) | IrOp::Assumed(_))
                        || matches!(self.scratch.locs[vk.0 as usize], VLoc::Pin0 | VLoc::Pin1)
                    {
                        k += 1;
                        continue;
                    }
                    if let IrOp::Get(rk) = self.f.inst(vk).op
                        && not_pin(rk)
                        && let VLoc::VReg(dk) = self.scratch.locs[vk.0 as usize]
                    {
                        let gk = &self.setup.setup.guest.regs[rk.0 as usize];
                        if gk.ty == g0.ty && gk.offset <= u16::MAX as u32 {
                            gets[count] = (dk, gk.offset as u16, vk);
                            count += 1;
                            consumed = k + 1;
                            k += 1;
                            continue;
                        }
                    }
                    break;
                }
                if count == 4 {
                    let op = if g0.ty == Type::I32 { Op::Get32_4 } else { Op::Get64_4 };
                    self.push_op(enc_abcd(op, gets[0].0, gets[1].0, gets[2].0, gets[3].0, 0));
                    let offs = u64::from(gets[0].1)
                        | (u64::from(gets[1].1) << 16)
                        | (u64::from(gets[2].1) << 32)
                        | (u64::from(gets[3].1) << 48);
                    self.code.push(offs);
                    self.live_acc_i = Some(gets[3].2);
                    return Some(consumed);
                }
                if count >= 2 {
                    let op = if g0.ty == Type::I32 { Op::Get32_2 } else { Op::Get64_2 };
                    for (idx, &vk) in slice.iter().enumerate().skip(1) {
                        if vk == gets[1].2 {
                            self.push_op(enc_lohi(op, gets[0].0, gets[1].0, gets[0].1, gets[1].1));
                            self.live_acc_i = Some(gets[1].2);
                            return Some(idx + 1);
                        }
                    }
                }
            }
        }

        // Batch 2 or 3 consecutive in-place Add32/Sub32(v, i8) into FusedAdd32Inplace2 / FusedAdd32Inplace3!
        let as_inplace_add32 = |v: Value| -> Option<(u8, i8)> {
            let inst = self.f.inst(v);
            if inst.ty != Some(Type::I32) {
                return None;
            }
            let VLoc::VReg(dst) = self.scratch.locs[v.0 as usize] else { return None };
            match inst.op {
                IrOp::Bin(Bin::Add, a, b) => {
                    let (src, k) = if let Some(kc) = self.const_val(b) { (a, kc) } else { (b, self.const_val(a)?) };
                    if self.scratch.locs[src.0 as usize] == VLoc::VReg(dst) {
                        i8::try_from(k as i32).ok().map(|d| (dst, d))
                    } else {
                        None
                    }
                }
                IrOp::Bin(Bin::Sub, a, b) => {
                    let kc = self.const_val(b)?;
                    if self.scratch.locs[a.0 as usize] == VLoc::VReg(dst) {
                        i8::try_from((kc as i32).wrapping_neg()).ok().map(|d| (dst, d))
                    } else {
                        None
                    }
                }
                _ => None,
            }
        };
        if let Some((s0, d0)) = as_inplace_add32(v0)
            && let Some(i1) = self.next_emitted(slice, 1)
            && let Some((s1, d1)) = as_inplace_add32(slice[i1])
            && s1 != s0
        {
            if let Some(i2) = self.next_emitted(slice, i1 + 1)
                && let Some((s2, d2)) = as_inplace_add32(slice[i2])
                && s2 != s0
                && s2 != s1
            {
                let hi = u16::from(d1 as u8) | (u16::from(d2 as u8) << 8);
                self.push_op(enc_abcd(Op::FusedAdd32Inplace3, s0, s1, s2, d0 as u8, hi));
                self.live_acc_i = Some(slice[i2]);
                return Some(i2 + 1);
            }
            self.push_op(enc_abcd(Op::FusedAdd32Inplace2, s0, s1, d0 as u8, d1 as u8, 0));
            self.live_acc_i = Some(slice[i1]);
            return Some(i1 + 1);
        }

        let i1 = self.next_emitted(slice, 1)?;
        let v1 = slice[i1];

        // Tick(n) + Poll -> PollTick
        if let (IrOp::Tick(n), IrOp::Poll { exit }) = (self.f.inst(v0).op, self.f.inst(v1).op)
            && n <= 255
            && self.setup.setup.layout.counts
        {
            let cold_idx = self.add_cold_exit(Why::Deadline, exit);
            let stub = self.add_cold_stub(cold_idx);
            let op = if self.setup.setup.layout.stop.is_some() { Op::PollTick } else { Op::PollTickNostop };
            let at = self.code.len();
            self.push_op(enc(op, n as u8, 0, 0));
            self.fixups.push(Fixup::Imm32(at, Target::ColdStub(stub)));
            return Some(i1 + 1);
        }

        if !self.is_single_use(v0) {
            return None;
        }
        let ty0 = self.f.inst(v0).ty;
        let ty1 = self.f.inst(v1).ty;

        // SExt(I32 -> I64, x) + Sub64(v0, imm32) -> FusedSext32Sub64Vi
        if ty0 == Some(Type::I64)
            && ty1 == Some(Type::I64)
            && let IrOp::Cast(Cast::SExt, x) = self.f.inst(v0).op
            && self.f.inst(x).ty == Some(Type::I32)
            && let IrOp::Bin(Bin::Sub, a, b) = self.f.inst(v1).op
            && a == v0
            && let Some(imm) = self.const_val(b)
            && i32::try_from(imm as i64).is_ok()
            && let VLoc::VReg(dst) = self.scratch.locs[v1.0 as usize]
        {
            let sx = self.ensure_vreg(x, SCRATCH_S0);
            self.push_op(enc(Op::FusedSext32Sub64Vi, dst, sx, imm as i32 as u32));
            self.live_acc_i = Some(v1);
            return Some(i1 + 1);
        }

        // Add32(x, imm32 / y) + SExt(I32 -> I64, v0) -> FusedAdd32ViSext64 / FusedAdd32VvSext64
        if ty0 == Some(Type::I32)
            && ty1 == Some(Type::I64)
            && let IrOp::Bin(Bin::Add, a, b) = self.f.inst(v0).op
            && let IrOp::Cast(Cast::SExt, s) = self.f.inst(v1).op
            && s == v0
            && let VLoc::VReg(dst) = self.scratch.locs[v1.0 as usize]
        {
            if let Some(imm) = self.const_val(b) {
                let sa = self.ensure_vreg(a, SCRATCH_S0);
                self.push_op(enc(Op::FusedAdd32ViSext64, dst, sa, imm as u32));
                self.live_acc_i = Some(v1);
                return Some(i1 + 1);
            }
            if let Some(imm) = self.const_val(a) {
                let sb = self.ensure_vreg(b, SCRATCH_S0);
                self.push_op(enc(Op::FusedAdd32ViSext64, dst, sb, imm as u32));
                self.live_acc_i = Some(v1);
                return Some(i1 + 1);
            }
            let sa = self.ensure_vreg(a, SCRATCH_S0);
            let sb = self.ensure_vreg(b, SCRATCH_S1);
            self.push_op(enc_abcd(Op::FusedAdd32VvSext64, dst, sa, sb, 0, 0));
            self.live_acc_i = Some(v1);
            return Some(i1 + 1);
        }

        // Add32(x, y) + Fast Masked Load(32be or 8u, base=v0, off=0) -> FusedLd32beMaskReg / FusedLd8uMaskReg
        if ty0 == Some(Type::I32)
            && let IrOp::Bin(Bin::Add, a, b) = self.f.inst(v0).op
            && self.const_val(a).is_none()
            && self.const_val(b).is_none()
            && let IrOp::Load { acc, base, offset: 0, known, .. } = self.f.inst(v1).op
            && base == v0
            && acc.space.0 == 0
            && self.setup.space0_masked_32
            && (known == Known::Fast || self.setup.setup.guest.spaces[0].open())
            && let VLoc::VReg(dst) = self.scratch.locs[v1.0 as usize]
        {
            let iop = match (acc.bytes, acc.big, acc.signed, ty1) {
                (4, true, _, Some(Type::I32)) | (4, true, false, _) => Some(Op::FusedLd32beMaskReg),
                (1, _, false, _) => Some(Op::FusedLd8uMaskReg),
                _ => None,
            };
            if let Some(iop) = iop {
                let sa = self.ensure_vreg(a, SCRATCH_S0);
                let sb = self.ensure_vreg(b, SCRATCH_S1);
                self.push_op(enc_abcd(iop, dst, sa, sb, 0, 0));
                self.live_acc_i = Some(v1);
                return Some(i1 + 1);
            }
        }

        // Fast Space 0 Load32Be + FWiden -> FusedLd32be(Mask)FwidenV
        if let IrOp::Load { acc, base, offset, known, .. } = self.f.inst(v0).op
            && acc.space.0 == 0
            && acc.bytes == 4
            && acc.big
            && (self.setup.space0_unmasked_32 || self.setup.space0_masked_32)
            && (known == Known::Fast || self.setup.setup.guest.spaces[0].open())
            && let IrOp::Cast(Cast::FWiden, a) = self.f.inst(v1).op
            && a == v0
            && let VLoc::VReg(dst) = self.scratch.locs[v1.0 as usize]
        {
            let sb = self.ensure_vreg(base, SCRATCH_S0);
            let op = if self.setup.space0_masked_32 { Op::FusedLd32beMaskFwidenV } else { Op::FusedLd32beFwidenV };
            self.push_op(enc(op, dst, sb, offset as u32));
            self.live_acc_f = Some(v1);
            self.live_acc_i = None;
            return Some(i1 + 1);
        }

        // FCut + Fast Space 0 Store32Be -> FusedFcutSt32be(Mask)V
        if let IrOp::Cast(Cast::FCut, src) = self.f.inst(v0).op
            && let IrOp::Store { acc, base, offset, value, known, .. } = self.f.inst(v1).op
            && value == v0
            && acc.space.0 == 0
            && acc.bytes == 4
            && acc.big
            && (self.setup.space0_unmasked_32 || self.setup.space0_masked_32)
            && {
                let s0 = &self.setup.setup.guest.spaces[0];
                known == Known::Fast || (s0.open() && s0.protect.is_none() && s0.dirty.is_none())
            }
        {
            let sa = self.ensure_vreg(src, SCRATCH_S0);
            let sb = self.ensure_vreg(base, SCRATCH_S1);
            let op = if self.setup.space0_masked_32 { Op::FusedFcutSt32beMaskV } else { Op::FusedFcutSt32beV };
            self.push_op(enc(op, sa, sb, offset as u32));
            return Some(i1 + 1);
        }

        // Fast Space 0 Load32Be + Add32 (in-place accumulate) -> FusedLd32be(Mask)Add32V
        if ty0 == Some(Type::I32)
            && ty1 == Some(Type::I32)
            && let IrOp::Load { acc, base, offset, known, .. } = self.f.inst(v0).op
            && acc.space.0 == 0
            && acc.bytes == 4
            && acc.big
            && (self.setup.space0_unmasked_32 || self.setup.space0_masked_32)
            && (known == Known::Fast || self.setup.setup.guest.spaces[0].open())
            && let IrOp::Bin(Bin::Add, a, b) = self.f.inst(v1).op
        {
            let other = if a == v0 {
                Some(b)
            } else if b == v0 {
                Some(a)
            } else {
                None
            };
            if let Some(acc_v) = other
                && let VLoc::VReg(dst) = self.scratch.locs[v1.0 as usize]
                && self.scratch.locs[acc_v.0 as usize] == VLoc::VReg(dst)
            {
                let sb = self.ensure_vreg(base, SCRATCH_S0);
                let op = if self.setup.space0_masked_32 { Op::FusedLd32beMaskAdd32V } else { Op::FusedLd32beAdd32V };
                self.push_op(enc(op, dst, sb, offset as u32));
                self.live_acc_i = Some(v1);
                return Some(i1 + 1);
            }
        }

        // shl.32(x, imm) + add.32(v0, y) -> FusedShl32Add32V
        if ty0 == Some(Type::I32)
            && ty1 == Some(Type::I32)
            && let IrOp::Bin(Bin::Shl, x, sh) = self.f.inst(v0).op
            && let Some(sh_c) = self.const_val(sh)
            && let IrOp::Bin(Bin::Add, a, b) = self.f.inst(v1).op
        {
            let other = if a == v0 {
                Some(b)
            } else if b == v0 {
                Some(a)
            } else {
                None
            };
            if let Some(y) = other
                && let VLoc::VReg(dst) = self.scratch.locs[v1.0 as usize]
            {
                let sx = self.ensure_vreg(x, SCRATCH_S0);
                let sy = self.ensure_vreg(y, SCRATCH_S1);
                self.push_op(enc_abcd(Op::FusedShl32Add32V, dst, sx, sy, (sh_c & 31) as u8, 0));
                self.live_acc_i = Some(v1);
                return Some(i1 + 1);
            }
        }

        // rotr.32(x, imm) + and.32(v0, mask) -> FusedRotr32And32Vi
        if ty0 == Some(Type::I32)
            && ty1 == Some(Type::I32)
            && let IrOp::Bin(Bin::Rotr, x, sh) = self.f.inst(v0).op
            && let Some(sh_c) = self.const_val(sh)
            && let IrOp::Bin(Bin::And, a, b) = self.f.inst(v1).op
        {
            let mask_val = if a == v0 {
                self.const_val(b)
            } else if b == v0 {
                self.const_val(a)
            } else {
                None
            };
            if let Some(mask) = mask_val
                && let VLoc::VReg(dst) = self.scratch.locs[v1.0 as usize]
            {
                let sx = self.ensure_vreg(x, SCRATCH_S0);
                self.push_op(enc(Op::FusedRotr32And32Vi, dst, sx, (sh_c & 31) as u32));
                self.code.push(mask as u32 as u64);
                self.live_acc_i = Some(v1);
                return Some(i1 + 1);
            }
        }

        None
    }

    /// Fast check whether `(v0, v1)` could be fused by `try_builtin_fusion`.
    fn would_fuse_pair(&self, v0: Value, v1: Value) -> bool {
        matches!(
            (self.f.inst(v0).op, self.f.inst(v1).op),
            (IrOp::Get(_), IrOp::Get(_))
                | (IrOp::Bin(Bin::Add | Bin::Sub, ..), IrOp::Bin(Bin::Add | Bin::Sub, ..))
                | (IrOp::Bin(Bin::Add, ..), IrOp::Cast(Cast::SExt, _))
                | (IrOp::Bin(Bin::Add, ..), IrOp::Load { .. })
                | (IrOp::Cast(Cast::SExt, _), IrOp::Bin(Bin::Sub, ..))
                | (IrOp::Load { .. }, IrOp::Cast(Cast::FWiden, _))
                | (IrOp::Cast(Cast::FCut, _), IrOp::Store { .. })
                | (IrOp::Load { .. }, IrOp::Bin(Bin::Add, ..))
                | (IrOp::Bin(Bin::Shl, ..), IrOp::Bin(Bin::Add, ..))
                | (IrOp::Bin(Bin::Rotr, ..), IrOp::Bin(Bin::And, ..))
                | (IrOp::Tick(_), IrOp::Poll { .. })
        )
    }

    /// True when `v` is single-use and its sole consumer is guaranteed to read `live_acc_i` directly
    /// without needing `vregs[v]` (eliminates dead `vregs` stores & Apple Silicon store-to-load stalls!).
    fn can_output_acc_i_only(
        &self,
        v: Value,
        next_v: Option<Value>,
        fused_cmp_val: Option<Value>,
        fused_pre_cmp: Option<Value>,
        pending_tick: u32,
        term: &Term,
    ) -> bool {
        if !self.is_single_use(v) {
            return false;
        }
        match next_v {
            Some(nv) => {
                let ninst = self.f.inst(nv);
                match ninst.op {
                    IrOp::Guard { cond, .. } => cond == v,
                    IrOp::Bin(op, a, b) if ninst.ty == Some(Type::I32) => {
                        let other = if a == v {
                            b
                        } else if b == v {
                            a
                        } else {
                            return false;
                        };
                        if matches!(self.scratch.locs[other.0 as usize], VLoc::Const(_)) {
                            matches!(op, Bin::Add | Bin::And | Bin::Or)
                        } else if matches!(self.scratch.locs[other.0 as usize], VLoc::VReg(_)) {
                            op == Bin::Add
                        } else {
                            false
                        }
                    }
                    IrOp::Store { acc, base, value, known, .. }
                        if value == v
                            && acc.space.0 == 0
                            && acc.bytes == 4
                            && acc.big
                            && (self.setup.space0_unmasked_32 || self.setup.space0_masked_32) =>
                    {
                        let s0 = &self.setup.setup.guest.spaces[0];
                        let is_fast = known == Known::Fast || (s0.open() && s0.protect.is_none() && s0.dirty.is_none());
                        let is_mask_chk = self.setup.space0_masked_32 && s0.open() && !s0.guarded;
                        let bl = self.scratch.locs[base.0 as usize];
                        if is_fast {
                            matches!(bl, VLoc::VReg(_) | VLoc::Pin0 | VLoc::Pin1)
                        } else {
                            is_mask_chk && matches!(bl, VLoc::VReg(_))
                        }
                    }
                    _ => false,
                }
            }
            None => {
                if fused_pre_cmp.is_some() {
                    return false;
                }
                if let Some(cv) = fused_cmp_val {
                    if let IrOp::Cmp(cmp_op, ca, cb) = self.f.inst(cv).op
                        && ca == v
                        && self.f.inst(ca).ty == Some(Type::I32)
                        && pending_tick <= 255
                        && matches!(cmp_op, Cmp::Eq | Cmp::Ne | Cmp::SLt | Cmp::SLe)
                        && let Some(imm) = self.const_val(cb)
                    {
                        return i16::try_from(imm as u32 as i32).is_ok();
                    }
                    return false;
                }
                matches!(term, Term::Branch(cond, ..) if *cond == v)
            }
        }
    }

    /// True when `v` is single-use and its sole consumer is a fast Space 0 FP store reading `live_acc_f` directly.
    fn can_output_acc_f_only(&self, v: Value, next_v: Option<Value>) -> bool {
        if !self.is_single_use(v) {
            return false;
        }
        let Some(nv) = next_v else { return false };
        if let IrOp::Store { acc, base, value, known, .. } = self.f.inst(nv).op
            && value == v
            && acc.space.0 == 0
            && acc.big
            && matches!(acc.bytes, 4 | 8)
            && (self.setup.space0_unmasked_32 || self.setup.space0_masked_32)
        {
            let s0 = &self.setup.setup.guest.spaces[0];
            let is_fast = known == Known::Fast || (s0.open() && s0.protect.is_none() && s0.dirty.is_none());
            if !is_fast {
                return false;
            }
            let bl = self.scratch.locs[base.0 as usize];
            return matches!(
                (self.setup.space0_masked_32, acc.bytes, bl),
                (false, 4 | 8, VLoc::VReg(_) | VLoc::Pin0)
                    | (true, 4, VLoc::VReg(_))
                    | (true, 8, VLoc::VReg(_) | VLoc::Pin0)
            );
        }
        false
    }

    fn emit_inst(&mut self, v: Value) {
        self.emit_inst_acc(v, false, false);
    }

    fn emit_inst_acc(&mut self, v: Value, to_acc_i: bool, to_acc_f: bool) {
        let inst = *self.f.inst(v);
        match inst.op {
            IrOp::Param | IrOp::Const(_) | IrOp::Assumed(_) | IrOp::Vector(_) => {}
            IrOp::Get(r) => self.emit_get(v, r, to_acc_i, to_acc_f),
            IrOp::Bin(op, a, b) => self.emit_bin(v, inst.ty.unwrap(), op, a, b, to_acc_i, to_acc_f),
            IrOp::Un(op, a) => self.emit_un(v, inst.ty.unwrap(), op, a),
            IrOp::Cast(op, a) => self.emit_cast(v, inst.ty.unwrap(), op, a, to_acc_i, to_acc_f),
            IrOp::Cmp(op, a, b) => self.emit_cmp(v, op, a, b),
            IrOp::Select(c, a, b) => self.emit_select(v, inst.ty.unwrap(), c, a, b),
            IrOp::Fma { sub, a, b, c } => self.emit_fma(v, inst.ty.unwrap(), sub, a, b, c),
            IrOp::Load { acc, base, offset, known, exit } => {
                self.emit_load(v, inst.ty.unwrap(), acc, base, offset, known, exit, to_acc_i, to_acc_f);
            }
            IrOp::Store { acc, base, offset, value, known, exit } => {
                self.emit_store(acc, base, offset, value, known, exit);
            }
            IrOp::Cas { acc, base, old, new, exit } => {
                let cold_idx = self.add_cold_exit(Why::Guard, exit);
                let (bk, bs) = self.cold_loc(base);
                let (ok, os) = self.cold_loc(old);
                let (vk, vs) = self.cold_loc(new);
                let dst = self.vreg_dst(v);
                let c = &mut self.cold[cold_idx];
                c.space_id = acc.space.0;
                c.bytes = acc.bytes;
                c.big = u8::from(acc.big);
                c.dst_ty = Self::ty_code(inst.ty.unwrap());
                c.dst_loc_kind = LOC_VREG;
                c.dst_slot = u16::from(dst);
                c.base_loc_kind = bk;
                c.base_slot = bs;
                c.old_loc_kind = ok;
                c.old_slot = os;
                c.val_loc_kind = vk;
                c.val_slot = vs;
                self.push_op(enc(Op::Cas, 0, 0, 0));
                let p = self.code.len();
                self.code.push(0);
                self.cold_patches.push((p, cold_idx));
                self.live_acc_i = Some(v);
            }
            IrOp::Check { space, base, lo, hi, align, ask, exit } => {
                self.emit_check(space.0, base, lo, hi, align, ask, exit);
            }
            IrOp::CheckCycles { cycles, exit } => {
                let cold_idx = self.add_cold_exit(Why::Check, exit);
                self.cold[cold_idx].check_cycles = cycles;
                self.push_op(enc(Op::CheckCycles, 0, 0, cycles));
                let p = self.code.len();
                self.code.push(0);
                self.cold_patches.push((p, cold_idx));
            }
            IrOp::Guard { cond, exit } => {
                let cold_idx = self.add_cold_exit(Why::Guard, exit);
                let stub = self.add_cold_stub(cold_idx);
                if self.live_acc_i == Some(cond) {
                    let at = self.code.len();
                    self.push_op(enc(Op::GuardA, 0, 0, 0));
                    self.fixups.push(Fixup::Imm32(at, Target::ColdStub(stub)));
                } else {
                    let s = self.ensure_vreg(cond, SCRATCH_S0);
                    let at = self.code.len();
                    self.push_op(enc(Op::GuardV, s, 0, 0));
                    self.fixups.push(Fixup::Imm32(at, Target::ColdStub(stub)));
                }
            }
            IrOp::Fence => {
                self.push_op(enc(Op::Fence, 0, 0, 0));
            }
            IrOp::Tick(n) => {
                if n > 0 {
                    self.push_op(enc(Op::Tick, 0, 0, n));
                }
            }
            IrOp::Poll { exit } => {
                let cold_idx = self.add_cold_exit(Why::Deadline, exit);
                let stub = self.add_cold_stub(cold_idx);
                let op = if !self.setup.setup.layout.counts {
                    Op::PollUncounted
                } else if self.setup.setup.layout.stop.is_some() {
                    Op::PollTick
                } else {
                    Op::PollTickNostop
                };
                let at = self.code.len();
                self.push_op(enc(op, 0, 0, 0));
                self.fixups.push(Fixup::Imm32(at, Target::ColdStub(stub)));
            }
            IrOp::Sync { exit } => {
                self.emit_sync(exit);
            }
            IrOp::Call { helper, args, n, exit } => {
                let cold_idx = self.add_cold_exit(Why::Call, exit);
                let mut arg_loc_kind = [LOC_NONE; 4];
                let mut arg_slot = [0u16; 4];
                for i in 0..n as usize {
                    let av = self.f.args[args as usize + i];
                    let (k, sl) = self.cold_loc(av);
                    arg_loc_kind[i] = k;
                    arg_slot[i] = sl;
                }
                let (dst_ty, dst_loc_kind, dst_slot) = match inst.ty {
                    Some(ty) if self.scratch.locs[v.0 as usize] != VLoc::Dead => {
                        (Self::ty_code(ty), LOC_VREG, u16::from(self.vreg_dst(v)))
                    }
                    _ => (4, LOC_NONE, 0),
                };
                let c = &mut self.cold[cold_idx];
                c.helper_id = helper.0;
                c.helper_n = n;
                c.arg_loc_kind = arg_loc_kind;
                c.arg_slot = arg_slot;
                c.dst_ty = dst_ty;
                c.dst_loc_kind = dst_loc_kind;
                c.dst_slot = dst_slot;
                self.push_op(enc(Op::Call, 0, 0, 0));
                let p = self.code.len();
                self.code.push(0);
                self.cold_patches.push((p, cold_idx));
                self.live_acc_i = if dst_loc_kind != LOC_NONE { Some(v) } else { None };
                self.live_acc_f = None;
            }
            IrOp::Compute { helper, args, n } => {
                let idx = self.cold.len();
                self.exits.push(Exit { why: Why::Call, pc: None, next: None, cycles: 0 });
                let mut arg_loc_kind = [LOC_NONE; 4];
                let mut arg_slot = [0u16; 4];
                for i in 0..n as usize {
                    let av = self.f.args[args as usize + i];
                    let (k, sl) = self.cold_loc(av);
                    arg_loc_kind[i] = k;
                    arg_slot[i] = sl;
                }
                let dst = self.vreg_dst(v);
                self.cold.push(CColdExit {
                    helper_id: helper.0,
                    helper_n: n,
                    arg_loc_kind,
                    arg_slot,
                    dst_ty: Self::ty_code(inst.ty.unwrap()),
                    dst_loc_kind: LOC_VREG,
                    dst_slot: u16::from(dst),
                    ..Default::default()
                });
                self.push_op(enc(Op::Compute, 0, 0, 0));
                let p = self.code.len();
                self.code.push(0);
                self.cold_patches.push((p, idx));
                self.live_acc_i = Some(v);
            }
            IrOp::VBin(op, lane, a, b) => {
                let dst = self.vec_dst(v);
                let sa = self.ensure_vec(a, SCRATCH_V0);
                let sb = match self.scratch.locs[b.0 as usize] {
                    VLoc::Vec(s) => s,
                    VLoc::VecConst(_) => {
                        // Use dst as temp if sa != dst, otherwise copy sa first!
                        // Wait: we only have one SCRATCH_V0, so if `a` was ALSO a VecConst we'd collide.
                        // Handled cleanly: if sa == SCRATCH_V0, put sb in dst (if dst != sa).
                        let tmp = if sa == SCRATCH_V0 { dst } else { SCRATCH_V0 };
                        self.ensure_vec(b, tmp)
                    }
                    _ => unreachable!(),
                };
                self.push_op(enc_abcd(Op::VecVbin, dst, sa, sb, vbin_code(op), lane as u16));
            }
            IrOp::VUn(op, lane, a) => {
                let dst = self.vec_dst(v);
                let sa = self.ensure_vec(a, SCRATCH_V0);
                self.push_op(enc_abcd(Op::VecVun, dst, sa, vun_code(op), lane as u8, 0));
            }
            IrOp::VShift(op, lane, a, amount) => {
                let dst = self.vec_dst(v);
                let sa = self.ensure_vec(a, SCRATCH_V0);
                let cl = (vshift_code(op)) | ((lane as u8) << 2);
                self.push_op(enc_abcd(Op::VecShift, dst, sa, cl, amount, 0));
            }
            IrOp::VFma { lane, sub, a, b, c } => {
                let dst = self.vec_dst(v);
                // Vector operands in VFMA: if any are constants, materialize into non-colliding slots.
                let sa = self.ensure_vec(a, SCRATCH_V0);
                let sb = if matches!(self.scratch.locs[b.0 as usize], VLoc::VecConst(_)) {
                    let tmp = if sa == SCRATCH_V0 { dst } else { SCRATCH_V0 };
                    self.ensure_vec(b, tmp)
                } else {
                    self.ensure_vec(b, SCRATCH_V0)
                };
                let sc = self.ensure_vec(c, SCRATCH_V0);
                // Note: if more than 1 operand is VecConst, materialize safely (extremely rare):
                // In practice at most 1 operand is VecConst; if 2 collide on SCRATCH_V0, `ensure_vec` above handles 2.
                let hi = (lane as u16) | (u16::from(sub) << 2);
                self.push_op(enc_abcd(Op::VecVfma, dst, sa, sb, sc, hi));
            }
            IrOp::Splat(lane, a) => {
                let dst = self.vec_dst(v);
                let sa = self.ensure_vreg(a, SCRATCH_S0);
                self.push_op(enc_abcd(Op::VecSplat, dst, sa, lane as u8, 0, 0));
            }
            IrOp::Extract(lane, idx, a) => {
                let dst = self.vreg_dst(v);
                let sa = self.ensure_vec(a, SCRATCH_V0);
                self.push_op(enc_abcd(Op::VecExtract, dst, sa, lane as u8, idx, 0));
                self.live_acc_i = Some(v);
            }
            IrOp::Insert(lane, idx, a, val) => {
                let dst = self.vec_dst(v);
                let sa = self.ensure_vec(a, SCRATCH_V0);
                let sv = self.ensure_vreg(val, SCRATCH_S0);
                let ci = (lane as u8) | (idx << 2);
                self.push_op(enc_abcd(Op::VecInsert, dst, sa, ci, sv, 0));
            }
            IrOp::Shuffle(pat_idx, a, b) => {
                let dst = self.vec_dst(v);
                let sa = self.ensure_vec(a, SCRATCH_V0);
                let sb = if matches!(self.scratch.locs[b.0 as usize], VLoc::VecConst(_)) && sa == SCRATCH_V0 {
                    self.ensure_vec(b, dst)
                } else {
                    self.ensure_vec(b, SCRATCH_V0)
                };
                let off = self.intern_vec_const(pat_idx);
                self.push_op(enc_abcd(Op::VecShuffle, dst, sa, sb, 0, 0));
                let p = self.code.len();
                self.code.push(0);
                self.vec_const_patches.push((p, off));
            }
            IrOp::Lookup(a, b) => {
                let dst = self.vec_dst(v);
                let sa = self.ensure_vec(a, SCRATCH_V0);
                let sb = if matches!(self.scratch.locs[b.0 as usize], VLoc::VecConst(_)) && sa == SCRATCH_V0 {
                    self.ensure_vec(b, dst)
                } else {
                    self.ensure_vec(b, SCRATCH_V0)
                };
                self.push_op(enc_abcd(Op::VecLookup, dst, sa, sb, 0, 0));
            }
        }
    }

    fn emit_get(&mut self, v: Value, r: Reg, to_acc_i: bool, to_acc_f: bool) {
        match self.scratch.locs[v.0 as usize] {
            VLoc::Pin0 | VLoc::Pin1 => {
                // Zero instructions! Consumers read pin0/pin1 directly from CPU register!
            }
            VLoc::VReg(dst) => {
                let pin = self.setup.tuning.pinned;
                if pin[0] == Some(r) {
                    if to_acc_i {
                        self.push_op(enc(Op::MovP0ToA, 0, 0, 0));
                        self.live_acc_i = Some(v);
                    } else {
                        self.push_op(enc(Op::MovP0ToV, dst, 0, 0));
                    }
                    return;
                }
                if pin[1] == Some(r) {
                    if to_acc_i {
                        self.push_op(enc(Op::MovP1ToA, 0, 0, 0));
                        self.live_acc_i = Some(v);
                    } else {
                        self.push_op(enc(Op::MovP1ToV, dst, 0, 0));
                    }
                    return;
                }
                let d = &self.setup.setup.guest.regs[r.0 as usize];
                if to_acc_f && matches!(d.ty, Type::I32 | Type::I64) {
                    let op = if d.ty == Type::I64 { Op::Get64ToF } else { Op::Get32ToF };
                    self.push_op(enc(op, 0, 0, d.offset));
                    self.live_acc_f = Some(v);
                    return;
                }
                if to_acc_i {
                    let op = match d.ty {
                        Type::I1 => Op::Get1ToA,
                        Type::I32 => Op::Get32ToA,
                        Type::I64 => Op::Get64ToA,
                        Type::V128 => unreachable!(),
                    };
                    self.push_op(enc(op, 0, 0, d.offset));
                    self.live_acc_i = Some(v);
                    return;
                }
                let op = match d.ty {
                    Type::I1 => Op::Get1ToV,
                    Type::I32 => Op::Get32ToV,
                    Type::I64 => Op::Get64ToV,
                    Type::V128 => unreachable!(),
                };
                self.push_op(enc(op, dst, 0, d.offset));
                self.live_acc_i = Some(v);
            }
            VLoc::Vec(dst) => {
                let d = &self.setup.setup.guest.regs[r.0 as usize];
                self.push_op(enc(Op::Get128, dst, 0, d.offset));
            }
            _ => unreachable!(),
        }
    }

    fn emit_sync(&mut self, exit: Snap) {
        let map = self.f.snap(exit).1;
        if map.is_empty() {
            return;
        }
        let pin = self.setup.tuning.pinned;
        let guest = &self.setup.setup.guest;

        // Split into non-pinned writes (emitted first, reading old pin0/pin1 safely) and pinned register updates (emitted last).
        let mut put32_buf: Vec<(u8, u16)> = Vec::new();
        let mut put64_buf: Vec<(u8, u16)> = Vec::new();
        let mut pin_updates: [Option<(Type, VLoc)>; 2] = [None; 2];

        for &(r, v) in map {
            let d = &guest.regs[r.0 as usize];
            let loc = self.scratch.locs[v.0 as usize];
            if pin[0] == Some(r) {
                if loc != VLoc::Pin0 {
                    pin_updates[0] = Some((d.ty, loc));
                }
                continue;
            }
            if pin[1] == Some(r) {
                if loc != VLoc::Pin1 {
                    pin_updates[1] = Some((d.ty, loc));
                }
                continue;
            }

            match (d.ty, loc) {
                (Type::I32, VLoc::VReg(s)) if d.offset <= u16::MAX as u32 => {
                    put32_buf.push((s, d.offset as u16));
                    if put32_buf.len() == 4 {
                        self.push_op(enc_abcd(
                            Op::Put32_4,
                            put32_buf[0].0,
                            put32_buf[1].0,
                            put32_buf[2].0,
                            put32_buf[3].0,
                            0,
                        ));
                        let offs = u64::from(put32_buf[0].1)
                            | (u64::from(put32_buf[1].1) << 16)
                            | (u64::from(put32_buf[2].1) << 32)
                            | (u64::from(put32_buf[3].1) << 48);
                        self.code.push(offs);
                        put32_buf.clear();
                    }
                }
                (Type::I64, VLoc::VReg(s)) if d.offset <= u16::MAX as u32 => {
                    put64_buf.push((s, d.offset as u16));
                    if put64_buf.len() == 4 {
                        self.push_op(enc_abcd(
                            Op::Put64_4,
                            put64_buf[0].0,
                            put64_buf[1].0,
                            put64_buf[2].0,
                            put64_buf[3].0,
                            0,
                        ));
                        let offs = u64::from(put64_buf[0].1)
                            | (u64::from(put64_buf[1].1) << 16)
                            | (u64::from(put64_buf[2].1) << 32)
                            | (u64::from(put64_buf[3].1) << 48);
                        self.code.push(offs);
                        put64_buf.clear();
                    }
                }
                (Type::I1, VLoc::VReg(s)) => {
                    self.push_op(enc(Op::Put1V, s, 0, d.offset));
                }
                (Type::I32, VLoc::VReg(s)) => {
                    self.push_op(enc(Op::Put32V, s, 0, d.offset));
                }
                (Type::I64, VLoc::VReg(s)) => {
                    self.push_op(enc(Op::Put64V, s, 0, d.offset));
                }
                (Type::I1, VLoc::Const(c)) => {
                    self.push_op(enc(Op::Const32ToA, 0, 0, (c & 1) as u32));
                    self.push_op(enc(Op::Put1A, 0, 0, d.offset));
                    self.live_acc_i = None;
                }
                (Type::I32, VLoc::Const(c)) => {
                    self.push_op(enc(Op::Put32Imm, 0, 0, d.offset));
                    self.code.push(c as u32 as u64);
                }
                (Type::I64, VLoc::Const(c)) => {
                    self.push_op(enc(Op::Put64Imm, 0, 0, d.offset));
                    self.code.push(c);
                }
                (ty, VLoc::Pin0) => {
                    self.push_op(enc(Op::MovP0ToA, 0, 0, 0));
                    let op = match ty {
                        Type::I1 => Op::Put1A,
                        Type::I32 => Op::Put32A,
                        _ => Op::Put64A,
                    };
                    self.push_op(enc(op, 0, 0, d.offset));
                    self.live_acc_i = None;
                }
                (ty, VLoc::Pin1) => {
                    self.push_op(enc(Op::MovP1ToA, 0, 0, 0));
                    let op = match ty {
                        Type::I1 => Op::Put1A,
                        Type::I32 => Op::Put32A,
                        _ => Op::Put64A,
                    };
                    self.push_op(enc(op, 0, 0, d.offset));
                    self.live_acc_i = None;
                }
                (Type::V128, VLoc::Vec(s)) => {
                    self.push_op(enc(Op::Put128, s, 0, d.offset));
                }
                (Type::V128, VLoc::VecConst(_)) => {
                    let sv = self.ensure_vec(v, SCRATCH_V0);
                    self.push_op(enc(Op::Put128, sv, 0, d.offset));
                }
                _ => unreachable!("unexpected sync entry {d:?} <- {loc:?}"),
            }
        }
        let mut pi = 0;
        while pi + 2 <= put32_buf.len() {
            self.push_op(enc_lohi(
                Op::Put32_2,
                put32_buf[pi].0,
                put32_buf[pi + 1].0,
                put32_buf[pi].1,
                put32_buf[pi + 1].1,
            ));
            pi += 2;
        }
        if pi < put32_buf.len() {
            self.push_op(enc(Op::Put32V, put32_buf[pi].0, 0, u32::from(put32_buf[pi].1)));
        }
        let mut p6 = 0;
        while p6 + 2 <= put64_buf.len() {
            self.push_op(enc_lohi(
                Op::Put64_2,
                put64_buf[p6].0,
                put64_buf[p6 + 1].0,
                put64_buf[p6].1,
                put64_buf[p6 + 1].1,
            ));
            p6 += 2;
        }
        if p6 < put64_buf.len() {
            self.push_op(enc(Op::Put64V, put64_buf[p6].0, 0, u32::from(put64_buf[p6].1)));
        }

        // Apply pinned register updates (handling simultaneous pin0 <-> pin1 swap safely!).
        let swap = matches!(pin_updates, [Some((_, VLoc::Pin1)), Some((_, VLoc::Pin0))]);
        if swap {
            self.push_op(enc(Op::MovP0ToA, 0, 0, 0));
            self.push_op(enc(Op::MovP1ToV, SCRATCH_S0, 0, 0));
            self.push_op(enc(Op::MovVToP0, 0, SCRATCH_S0, 0));
            self.push_op(enc(Op::MovAToP1, 0, 0, 0));
            self.live_acc_i = None;
            return;
        }
        // Order so if pin1 reads pin0, pin1 is updated first (and vice versa).
        let order = if matches!(pin_updates[1], Some((_, VLoc::Pin0))) { [1usize, 0] } else { [0usize, 1] };
        for idx in order {
            let Some((ty, loc)) = pin_updates[idx] else { continue };
            match loc {
                VLoc::VReg(s) => {
                    self.push_op(enc(if idx == 0 { Op::MovVToP0 } else { Op::MovVToP1 }, 0, s, 0));
                }
                VLoc::Const(c) => {
                    let val = if ty == Type::I32 { u64::from(c as u32) } else { c };
                    if val <= u32::MAX as u64 {
                        self.push_op(enc(if idx == 0 { Op::Const32ToP0 } else { Op::Const32ToP1 }, 0, 0, val as u32));
                    } else {
                        self.push_op(enc(Op::Const64ToA, 0, 0, 0));
                        self.code.push(val);
                        self.push_op(enc(if idx == 0 { Op::MovAToP0 } else { Op::MovAToP1 }, 0, 0, 0));
                    }
                    self.live_acc_i = None;
                }
                VLoc::Pin0 => {
                    self.push_op(enc(Op::MovP0ToA, 0, 0, 0));
                    self.push_op(enc(if idx == 0 { Op::MovAToP0 } else { Op::MovAToP1 }, 0, 0, 0));
                    self.live_acc_i = None;
                }
                VLoc::Pin1 => {
                    self.push_op(enc(Op::MovP1ToA, 0, 0, 0));
                    self.push_op(enc(if idx == 0 { Op::MovAToP0 } else { Op::MovAToP1 }, 0, 0, 0));
                    self.live_acc_i = None;
                }
                _ => unreachable!(),
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn emit_bin(&mut self, v: Value, ty: Type, op: Bin, a: Value, b: Value, to_acc_i: bool, to_acc_f: bool) {
        if ty == Type::V128 {
            let dst = self.vec_dst(v);
            let sa = self.ensure_vec(a, SCRATCH_V0);
            let sb = if matches!(self.scratch.locs[b.0 as usize], VLoc::VecConst(_)) && sa == SCRATCH_V0 {
                self.ensure_vec(b, dst)
            } else {
                self.ensure_vec(b, SCRATCH_V0)
            };
            let code = match op {
                Bin::And => 0,
                Bin::Or => 1,
                Bin::Xor => 2,
                _ => unreachable!("unsupported vector binop {op:?}"),
            };
            self.push_op(enc_abcd(Op::VecBitwise, dst, sa, sb, code, 0));
            return;
        }

        // Floating-point scalar ops.
        if matches!(op, Bin::FAdd | Bin::FSub | Bin::FMul | Bin::FDiv) {
            let dst = self.vreg_dst(v);
            let sa = self.ensure_vreg(a, SCRATCH_S0);
            let sb = self.ensure_vreg(b, SCRATCH_S1);
            if self.setup.setup.guest.nan == NanRule::Signaling {
                let code = match op {
                    Bin::FAdd => 0,
                    Bin::FSub => 1,
                    Bin::FMul => 2,
                    Bin::FDiv => 3,
                    _ => unreachable!(),
                };
                let iop = if ty == Type::I64 { Op::FpSigBin64 } else { Op::FpSigBin32 };
                self.push_op(enc_abcd(iop, dst, sa, sb, code, 0));
            } else {
                let iop = match (ty, op, to_acc_f) {
                    (Type::I32, Bin::FAdd, true) => Op::Fadd32VvF,
                    (Type::I32, Bin::FSub, true) => Op::Fsub32VvF,
                    (Type::I32, Bin::FMul, true) => Op::Fmul32VvF,
                    (Type::I32, Bin::FDiv, true) => Op::Fdiv32VvF,
                    (Type::I64, Bin::FAdd, true) => Op::Fadd64VvF,
                    (Type::I64, Bin::FSub, true) => Op::Fsub64VvF,
                    (Type::I64, Bin::FMul, true) => Op::Fmul64VvF,
                    (Type::I64, Bin::FDiv, true) => Op::Fdiv64VvF,
                    (Type::I32, Bin::FAdd, false) => Op::Fadd32VvV,
                    (Type::I32, Bin::FSub, false) => Op::Fsub32VvV,
                    (Type::I32, Bin::FMul, false) => Op::Fmul32VvV,
                    (Type::I32, Bin::FDiv, false) => Op::Fdiv32VvV,
                    (Type::I64, Bin::FAdd, false) => Op::Fadd64VvV,
                    (Type::I64, Bin::FSub, false) => Op::Fsub64VvV,
                    (Type::I64, Bin::FMul, false) => Op::Fmul64VvV,
                    (Type::I64, Bin::FDiv, false) => Op::Fdiv64VvV,
                    _ => unreachable!(),
                };
                self.push_op(enc_abcd(iop, dst, sa, sb, 0, 0));
            }
            self.live_acc_f = Some(v);
            return;
        }

        let dst = self.vreg_dst(v);
        let wide = ty == Type::I64;

        // Fast immediate & pinned-register specializations for 32-bit ops!
        if !wide {
            let ca = self.const_val(a);
            let cb = self.const_val(b);
            let la = self.scratch.locs[a.0 as usize];
            let lb = self.scratch.locs[b.0 as usize];

            // Commutative ops: put constant on the right.
            let commutative = matches!(op, Bin::Add | Bin::Mul | Bin::And | Bin::Or | Bin::Xor);
            let (lhs, rhs_const) = if cb.is_some() {
                (a, cb)
            } else if commutative && ca.is_some() {
                (b, ca)
            } else {
                (a, None)
            };

            if let Some(imm) = rhs_const {
                let imm32 = imm as u32;
                let ll = self.scratch.locs[lhs.0 as usize];
                if op == Bin::Add {
                    if ll == VLoc::Pin0 {
                        let iop = if to_acc_i { Op::Add32P0iA } else { Op::Add32P0iV };
                        self.push_op(enc(iop, dst, 0, imm32));
                        self.live_acc_i = Some(v);
                        return;
                    }
                    if ll == VLoc::Pin1 {
                        let iop = if to_acc_i { Op::Add32P1iA } else { Op::Add32P1iV };
                        self.push_op(enc(iop, dst, 0, imm32));
                        self.live_acc_i = Some(v);
                        return;
                    }
                    if self.live_acc_i == Some(lhs) {
                        let iop = if to_acc_i { Op::Add32AiA } else { Op::Add32AiV };
                        self.push_op(enc(iop, dst, 0, imm32));
                        self.live_acc_i = Some(v);
                        return;
                    }
                }
                if op == Bin::And && self.live_acc_i == Some(lhs) {
                    let iop = if to_acc_i { Op::And32AiA } else { Op::And32AiV };
                    self.push_op(enc(iop, dst, 0, imm32));
                    self.live_acc_i = Some(v);
                    return;
                }
                if op == Bin::Or && self.live_acc_i == Some(lhs) {
                    let iop = if to_acc_i { Op::Or32AiA } else { Op::Or32AiV };
                    self.push_op(enc(iop, dst, 0, imm32));
                    self.live_acc_i = Some(v);
                    return;
                }
                let imm_op = match (op, to_acc_i) {
                    (Bin::Add, true) => Some(Op::Add32ViA),
                    (Bin::Sub, true) => Some(Op::Sub32ViA),
                    (Bin::And, true) => Some(Op::And32ViA),
                    (Bin::Or, true) => Some(Op::Or32ViA),
                    (Bin::Xor, true) => Some(Op::Xor32ViA),
                    (Bin::Shl, true) => Some(Op::Shl32ViA),
                    (Bin::ShrS, true) => Some(Op::Shrs32ViA),
                    (Bin::ShrU, true) => Some(Op::Shru32ViA),
                    (Bin::Rotr, true) => Some(Op::Rotr32ViA),
                    (Bin::Add, false) => Some(Op::Add32ViV),
                    (Bin::Sub, false) => Some(Op::Sub32ViV),
                    (Bin::Mul, _) => Some(Op::Mul32ViV),
                    (Bin::And, false) => Some(Op::And32ViV),
                    (Bin::Or, false) => Some(Op::Or32ViV),
                    (Bin::Xor, false) => Some(Op::Xor32ViV),
                    (Bin::Shl, false) => Some(Op::Shl32ViV),
                    (Bin::ShrS, false) => Some(Op::Shrs32ViV),
                    (Bin::ShrU, false) => Some(Op::Shru32ViV),
                    (Bin::Rotr, false) => Some(Op::Rotr32ViV),
                    _ => None,
                };
                if let Some(iop) = imm_op {
                    let sl = self.ensure_vreg(lhs, SCRATCH_S0);
                    self.push_op(enc(iop, dst, sl, imm32));
                    self.live_acc_i = Some(v);
                    return;
                }
            }

            // Use acc_i directly for Add32(acc, v)!
            if op == Bin::Add {
                let iop = if to_acc_i { Op::Add32AvA } else { Op::Add32AvV };
                if self.live_acc_i == Some(a) && matches!(lb, VLoc::VReg(_)) {
                    self.push_op(enc(iop, dst, self.vreg_dst(b), 0));
                    self.live_acc_i = Some(v);
                    return;
                }
                if self.live_acc_i == Some(b) && matches!(la, VLoc::VReg(_)) {
                    self.push_op(enc(iop, dst, self.vreg_dst(a), 0));
                    self.live_acc_i = Some(v);
                    return;
                }
            }
        } else {
            // 64-bit sign-extended imm32 specializations.
            let cb = self.const_val(b);
            let ca = self.const_val(a);
            let commutative = matches!(op, Bin::Add | Bin::And | Bin::Or | Bin::Xor);
            let (lhs, rhs_const) = if cb.is_some() {
                (a, cb)
            } else if commutative && ca.is_some() {
                (b, ca)
            } else {
                (a, None)
            };
            if let Some(imm) = rhs_const {
                if matches!(op, Bin::Shl | Bin::ShrS | Bin::ShrU | Bin::Rotr) {
                    let iop = match op {
                        Bin::Shl => Op::Shl64ViV,
                        Bin::ShrS => Op::Shrs64ViV,
                        Bin::ShrU => Op::Shru64ViV,
                        Bin::Rotr => Op::Rotr64ViV,
                        _ => unreachable!(),
                    };
                    let sl = self.ensure_vreg(lhs, SCRATCH_S0);
                    self.push_op(enc(iop, dst, sl, (imm & 63) as u32));
                    self.live_acc_i = Some(v);
                    return;
                }
                if i32::try_from(imm as i64).is_ok() {
                    let iop = match op {
                        Bin::Add => Some(Op::Add64ViV),
                        Bin::Sub => Some(Op::Sub64ViV),
                        Bin::And => Some(Op::And64ViV),
                        Bin::Or => Some(Op::Or64ViV),
                        Bin::Xor => Some(Op::Xor64ViV),
                        _ => None,
                    };
                    if let Some(iop) = iop {
                        let sl = self.ensure_vreg(lhs, SCRATCH_S0);
                        self.push_op(enc(iop, dst, sl, imm as i32 as u32));
                        self.live_acc_i = Some(v);
                        return;
                    }
                }
            }
        }

        let sa = self.ensure_vreg(a, SCRATCH_S0);
        let sb = self.ensure_vreg(b, SCRATCH_S1);
        let iop = match (wide, op, to_acc_i) {
            (false, Bin::Add, true) => Op::Add32VvA,
            (false, Bin::Sub, true) => Op::Sub32VvA,
            (false, Bin::Mul, true) => Op::Mul32VvA,
            (false, Bin::And, true) => Op::And32VvA,
            (false, Bin::Or, true) => Op::Or32VvA,
            (false, Bin::Xor, true) => Op::Xor32VvA,
            (false, Bin::Shl, true) => Op::Shl32VvA,
            (true, Bin::Add, true) => Op::Add64VvA,
            (true, Bin::Sub, true) => Op::Sub64VvA,
            (false, Bin::Add, false) => Op::Add32VvV,
            (false, Bin::Sub, false) => Op::Sub32VvV,
            (false, Bin::Mul, false) => Op::Mul32VvV,
            (false, Bin::MulHiS, _) => Op::Mulhis32VvV,
            (false, Bin::MulHiU, _) => Op::Mulhiu32VvV,
            (false, Bin::DivS, _) => Op::Divs32VvV,
            (false, Bin::DivU, _) => Op::Divu32VvV,
            (false, Bin::RemS, _) => Op::Rems32VvV,
            (false, Bin::RemU, _) => Op::Remu32VvV,
            (false, Bin::And, false) => Op::And32VvV,
            (false, Bin::Or, false) => Op::Or32VvV,
            (false, Bin::Xor, false) => Op::Xor32VvV,
            (false, Bin::Shl, false) => Op::Shl32VvV,
            (false, Bin::ShrS, _) => Op::Shrs32VvV,
            (false, Bin::ShrU, _) => Op::Shru32VvV,
            (false, Bin::Rotr, _) => Op::Rotr32VvV,
            (true, Bin::Add, false) => Op::Add64VvV,
            (true, Bin::Sub, false) => Op::Sub64VvV,
            (true, Bin::Mul, _) => Op::Mul64VvV,
            (true, Bin::MulHiS, _) => Op::Mulhis64VvV,
            (true, Bin::MulHiU, _) => Op::Mulhiu64VvV,
            (true, Bin::DivS, _) => Op::Divs64VvV,
            (true, Bin::DivU, _) => Op::Divu64VvV,
            (true, Bin::RemS, _) => Op::Rems64VvV,
            (true, Bin::RemU, _) => Op::Remu64VvV,
            (true, Bin::And, _) => Op::And64VvV,
            (true, Bin::Or, _) => Op::Or64VvV,
            (true, Bin::Xor, _) => Op::Xor64VvV,
            (true, Bin::Shl, _) => Op::Shl64VvV,
            (true, Bin::ShrS, _) => Op::Shrs64VvV,
            (true, Bin::ShrU, _) => Op::Shru64VvV,
            (true, Bin::Rotr, _) => Op::Rotr64VvV,
            _ => unreachable!(),
        };
        self.push_op(enc_abcd(iop, dst, sa, sb, 0, 0));
        self.live_acc_i = Some(v);
    }

    fn emit_un(&mut self, v: Value, ty: Type, op: Un, a: Value) {
        let dst = self.vreg_dst(v);
        let sa = self.ensure_vreg(a, SCRATCH_S0);
        let wide = ty == Type::I64;
        let sig = self.setup.setup.guest.nan == NanRule::Signaling;
        match op {
            Un::Clz => {
                self.push_op(enc(if wide { Op::Clz64V } else { Op::Clz32V }, dst, sa, 0));
                self.live_acc_i = Some(v);
            }
            Un::SExt8 => {
                self.push_op(enc(if wide { Op::Sext8_64V } else { Op::Sext8_32V }, dst, sa, 0));
                self.live_acc_i = Some(v);
            }
            Un::SExt16 => {
                self.push_op(enc(if wide { Op::Sext16_64V } else { Op::Sext16_32V }, dst, sa, 0));
                self.live_acc_i = Some(v);
            }
            Un::FSqrt => {
                if sig {
                    self.push_op(enc_abcd(if wide { Op::FpSigUn64 } else { Op::FpSigUn32 }, dst, sa, 0, 0, 0));
                } else {
                    self.push_op(enc(if wide { Op::Fsqrt64V } else { Op::Fsqrt32V }, dst, sa, 0));
                }
                self.live_acc_f = Some(v);
            }
            Un::FNearest | Un::FTrunc | Un::FCeil | Un::FFloor => {
                let mode = match op {
                    Un::FNearest => 0u8,
                    Un::FTrunc => 1,
                    Un::FCeil => 2,
                    Un::FFloor => 3,
                    _ => unreachable!(),
                };
                if sig {
                    self.push_op(enc_abcd(if wide { Op::FpSigUn64 } else { Op::FpSigUn32 }, dst, sa, mode + 1, 0, 0));
                } else {
                    self.push_op(enc_abcd(if wide { Op::Fround64V } else { Op::Fround32V }, dst, sa, mode, 0, 0));
                }
                self.live_acc_f = Some(v);
            }
        }
    }

    fn emit_cast(&mut self, v: Value, to: Type, op: Cast, a: Value, _to_acc_i: bool, _to_acc_f: bool) {
        let from = self.f.inst(a).ty.unwrap();
        if to == Type::V128 {
            let dst = self.vec_dst(v);
            let sa = self.ensure_vreg(a, SCRATCH_S0);
            self.push_op(enc_abcd(Op::VecZext, dst, sa, u8::from(from == Type::I64), 0, 0));
            return;
        }
        if from == Type::V128 {
            let dst = self.vreg_dst(v);
            let sa = self.ensure_vec(a, SCRATCH_V0);
            self.push_op(enc_abcd(Op::VecTrunc, dst, sa, u8::from(to == Type::I64), 0, 0));
            self.live_acc_i = Some(v);
            return;
        }

        if self.scratch.elided_cast[v.0 as usize] {
            // Coalesced ZExt or safe Trunc(I64->I32): zero instructions emitted!
            return;
        }
        let dst = self.vreg_dst(v);
        let sa = self.ensure_vreg(a, SCRATCH_S0);
        match op {
            Cast::ZExt => {
                // I1 and I32 are already zero-extended in 64-bit vregs!
                if dst != sa {
                    self.push_op(enc(Op::MovVToV, dst, sa, 0));
                }
            }
            Cast::SExt => {
                let iop = match (from, to) {
                    (Type::I1, Type::I32) => Op::SextI1_32V,
                    (Type::I1, Type::I64) => Op::SextI1_64V,
                    (Type::I32, Type::I64) => Op::Sext32_64V,
                    _ => unreachable!("invalid sext {from:?} -> {to:?}"),
                };
                self.push_op(enc(iop, dst, sa, 0));
                self.live_acc_i = Some(v);
            }
            Cast::Trunc => {
                let iop = if to == Type::I1 { Op::TruncToI1V } else { Op::Trunc64_32V };
                self.push_op(enc(iop, dst, sa, 0));
                self.live_acc_i = Some(v);
            }
            Cast::FToF => {
                let iop = if to == Type::I64 { Op::Ftof32_64V } else { Op::Ftof64_32V };
                self.push_op(enc(iop, dst, sa, 0));
                self.live_acc_f = Some(v);
            }
            Cast::FWiden => {
                self.push_op(enc(Op::FwidenV, dst, sa, 0));
                self.live_acc_f = Some(v);
            }
            Cast::FCut => {
                self.push_op(enc(Op::FcutV, dst, sa, 0));
                self.live_acc_i = Some(v);
            }
            Cast::SToF => {
                let flags = u8::from(from == Type::I64) | (u8::from(to == Type::I64) << 1);
                self.push_op(enc_abcd(Op::StofV, dst, sa, flags, 0, 0));
                self.live_acc_f = Some(v);
            }
            Cast::FToS => {
                let flags = u8::from(from == Type::I64) | (u8::from(to == Type::I64) << 1);
                self.push_op(enc_abcd(Op::FtosV, dst, sa, flags, 0, 0));
                self.live_acc_i = Some(v);
            }
        }
    }

    fn emit_cmp(&mut self, v: Value, op: Cmp, a: Value, b: Value) {
        let dst = self.vreg_dst(v);
        let ty = self.f.inst(a).ty.unwrap();
        let wide = ty == Type::I64;

        if matches!(op, Cmp::FEq | Cmp::FLt | Cmp::FLe | Cmp::FUn) {
            let sa = self.ensure_vreg(a, SCRATCH_S0);
            let sb = self.ensure_vreg(b, SCRATCH_S1);
            let code = cmp_code(op);
            self.push_op(enc_abcd(if wide { Op::Fcmp64Vv } else { Op::Fcmp32Vv }, dst, sa, code, sb, 0));
            self.live_acc_i = Some(v);
            return;
        }

        if !wide && let Some(imm) = self.const_val(b) {
            let sa = self.ensure_vreg(a, SCRATCH_S0);
            let iop = match op {
                Cmp::Eq => Op::Cmp32EqVi,
                Cmp::Ne => Op::Cmp32NeVi,
                Cmp::SLt => Op::Cmp32SltVi,
                Cmp::SLe => Op::Cmp32SleVi,
                Cmp::ULt => Op::Cmp32UltVi,
                Cmp::ULe => Op::Cmp32UleVi,
                _ => unreachable!(),
            };
            self.push_op(enc(iop, dst, sa, imm as u32));
            self.live_acc_i = Some(v);
            return;
        }
        if wide
            && matches!(op, Cmp::Eq | Cmp::Ne)
            && let Some(imm) = self.const_val(b)
            && i32::try_from(imm as i64).is_ok()
        {
            let sa = self.ensure_vreg(a, SCRATCH_S0);
            let iop = if op == Cmp::Eq { Op::Cmp64EqVi } else { Op::Cmp64NeVi };
            self.push_op(enc(iop, dst, sa, imm as i32 as u32));
            self.live_acc_i = Some(v);
            return;
        }

        let sa = self.ensure_vreg(a, SCRATCH_S0);
        let sb = self.ensure_vreg(b, SCRATCH_S1);
        self.push_op(enc_abcd(if wide { Op::Cmp64Vv } else { Op::Cmp32Vv }, dst, sa, cmp_code(op), sb, 0));
        self.live_acc_i = Some(v);
    }

    fn emit_select(&mut self, v: Value, ty: Type, c: Value, a: Value, b: Value) {
        if ty == Type::V128 {
            let dst = self.vec_dst(v);
            let sc = self.ensure_vreg(c, SCRATCH_S0);
            let sa = self.ensure_vec(a, SCRATCH_V0);
            let sb = if matches!(self.scratch.locs[b.0 as usize], VLoc::VecConst(_)) && sa == SCRATCH_V0 {
                self.ensure_vec(b, dst)
            } else {
                self.ensure_vec(b, SCRATCH_V0)
            };
            self.push_op(enc_abcd(Op::VecSelect, dst, sc, sa, sb, 0));
            return;
        }
        let dst = self.vreg_dst(v);
        if self.live_acc_i == Some(c) {
            let sa = self.ensure_vreg(a, SCRATCH_S0);
            let sb = self.ensure_vreg(b, SCRATCH_S1);
            // Notice: if `ensure_vreg` materialized a constant, `live_acc_i` got clobbered!
            if self.live_acc_i == Some(c) {
                self.push_op(enc_abcd(Op::SelectA, dst, sa, sb, 0, 0));
                self.live_acc_i = Some(v);
                return;
            }
        }
        let sc = self.ensure_vreg(c, SCRATCH_S0);
        let sa = self.ensure_vreg(a, SCRATCH_S1);
        let sb = self.ensure_vreg(b, SCRATCH_S2);
        self.push_op(enc_abcd(Op::SelectV, dst, sc, sa, sb, 0));
        self.live_acc_i = Some(v);
    }

    fn emit_fma(&mut self, v: Value, to: Type, sub: bool, a: Value, b: Value, c: Value) {
        let from = self.f.inst(a).ty.unwrap();
        let dst = self.vreg_dst(v);
        let sa = self.ensure_vreg(a, SCRATCH_S0);
        let sb = self.ensure_vreg(b, SCRATCH_S1);
        let sc = self.ensure_vreg(c, SCRATCH_S2);
        let sig = self.setup.setup.guest.nan == NanRule::Signaling;
        if from == Type::I64 && to == Type::I32 {
            let flags = u16::from(sub) | (u16::from(sig) << 1);
            self.push_op(enc_abcd(Op::FmaSingleV, dst, sa, sb, sc, flags));
        } else if sig {
            let iop = if to == Type::I64 { Op::FpSigFma64 } else { Op::FpSigFma32 };
            self.push_op(enc_abcd(iop, dst, sa, sb, sc, u16::from(sub)));
        } else {
            let iop = if to == Type::I64 { Op::Fma64V } else { Op::Fma32V };
            self.push_op(enc_abcd(iop, dst, sa, sb, sc, u16::from(sub)));
        }
        self.live_acc_f = Some(v);
    }

    #[allow(clippy::too_many_arguments)]
    fn emit_load(
        &mut self,
        v: Value,
        ty: Type,
        acc: Access,
        base: Value,
        offset: i32,
        known: Known,
        exit: Snap,
        to_acc_i: bool,
        to_acc_f: bool,
    ) {
        let s = &self.setup.setup.guest.spaces[acc.space.0 as usize];
        let is_fast = known == Known::Fast || (s.open() || s.flat());

        if is_fast && acc.space.0 == 0 && acc.bytes <= 8 {
            let dst = self.vreg_dst(v);
            let bl = self.scratch.locs[base.0 as usize];

            // 1. Flat 64-bit fast load
            if self.setup.space0_flat && !acc.big {
                let sb = self.ensure_vreg(base, SCRATCH_S0);
                let iop = match (acc.bytes, acc.signed, ty) {
                    (1, false, _) => Some(Op::Ld8uFlatVV),
                    (1, true, Type::I64) => Some(Op::Ld8sFlatVV),
                    (2, false, _) => Some(Op::Ld16leUFlatVV),
                    (2, true, Type::I64) => Some(Op::Ld16leSFlatVV),
                    (4, false, _) => Some(Op::Ld32leUFlatVV),
                    (4, true, Type::I64) => Some(Op::Ld32leSFlatVV),
                    (8, _, _) => Some(Op::Ld64leFlatVV),
                    _ => None,
                };
                if let Some(iop) = iop {
                    self.push_op(enc(iop, dst, sb, offset as u32));
                    self.live_acc_i = Some(v);
                    return;
                }
            }

            // 2. Unmasked / biased 32-bit Space 0 fast load
            if self.setup.space0_unmasked_32 && (ty == Type::I32 || !acc.signed || acc.bytes == 8) {
                if to_acc_f && acc.big && matches!(acc.bytes, 4 | 8) {
                    if bl == VLoc::Pin0 {
                        let iop = if acc.bytes == 8 { Op::Ld64beP0F } else { Op::Ld32beP0F };
                        self.push_op(enc(iop, 0, 0, offset as u32));
                        self.live_acc_f = Some(v);
                        return;
                    }
                    if matches!(bl, VLoc::VReg(_)) {
                        let iop = if acc.bytes == 8 { Op::Ld64beVF } else { Op::Ld32beVF };
                        self.push_op(enc(iop, 0, self.vreg_dst(base), offset as u32));
                        self.live_acc_f = Some(v);
                        return;
                    }
                }
                if acc.bytes == 4 && acc.big {
                    if bl == VLoc::Pin0 {
                        let iop = if to_acc_i { Op::Ld32beP0A } else { Op::Ld32beP0V };
                        self.push_op(enc(iop, dst, 0, offset as u32));
                        self.live_acc_i = Some(v);
                        return;
                    }
                    if bl == VLoc::Pin1 {
                        let iop = if to_acc_i { Op::Ld32beP1A } else { Op::Ld32beP1V };
                        self.push_op(enc(iop, dst, 0, offset as u32));
                        self.live_acc_i = Some(v);
                        return;
                    }
                    if self.live_acc_i == Some(base) {
                        let iop = if to_acc_i { Op::Ld32beAA } else { Op::Ld32beAV };
                        self.push_op(enc(iop, dst, 0, offset as u32));
                        self.live_acc_i = Some(v);
                        return;
                    }
                }
                let iop = match (acc.bytes, acc.big, acc.signed, to_acc_i) {
                    (1, _, false, true) => Some(Op::Ld8uVA),
                    (1, _, false, false) => Some(Op::Ld8uVV),
                    (1, _, true, _) if ty == Type::I32 => Some(Op::Ld8sVV),
                    (2, false, false, _) => Some(Op::Ld16leUVV),
                    (2, false, true, _) if ty == Type::I32 => Some(Op::Ld16leSVV),
                    (2, true, false, _) => Some(Op::Ld16beUVV),
                    (2, true, true, _) if ty == Type::I32 => Some(Op::Ld16beSVV),
                    (4, false, _, true) if ty == Type::I32 || !acc.signed => Some(Op::Ld32leVA),
                    (4, false, _, false) if ty == Type::I32 || !acc.signed => Some(Op::Ld32leVV),
                    (4, true, _, true) if ty == Type::I32 || !acc.signed => Some(Op::Ld32beVA),
                    (4, true, _, false) if ty == Type::I32 || !acc.signed => Some(Op::Ld32beVV),
                    (8, false, _, _) => Some(Op::Ld64leVV),
                    (8, true, _, _) => Some(Op::Ld64beVV),
                    _ => None,
                };
                if let Some(iop) = iop {
                    let sb = self.ensure_vreg(base, SCRATCH_S0);
                    self.push_op(enc(iop, dst, sb, offset as u32));
                    self.live_acc_i = Some(v);
                    return;
                }
            }

            // 3. Masked 32-bit Space 0 fast load
            if self.setup.space0_masked_32 && (ty == Type::I32 || !acc.signed || acc.bytes == 8) {
                if to_acc_f && acc.big && matches!(acc.bytes, 4 | 8) {
                    if acc.bytes == 8 && bl == VLoc::Pin0 {
                        self.push_op(enc(Op::Ld64beMaskP0F, 0, 0, offset as u32));
                        self.live_acc_f = Some(v);
                        return;
                    }
                    if matches!(bl, VLoc::VReg(_)) {
                        let iop = if acc.bytes == 8 { Op::Ld64beMaskVF } else { Op::Ld32beMaskVF };
                        self.push_op(enc(iop, 0, self.vreg_dst(base), offset as u32));
                        self.live_acc_f = Some(v);
                        return;
                    }
                }
                if acc.bytes == 4 && acc.big {
                    if bl == VLoc::Pin0 {
                        let iop = if to_acc_i { Op::Ld32beMaskP0A } else { Op::Ld32beMaskP0V };
                        self.push_op(enc(iop, dst, 0, offset as u32));
                        self.live_acc_i = Some(v);
                        return;
                    }
                    if bl == VLoc::Pin1 {
                        let iop = if to_acc_i { Op::Ld32beMaskP1A } else { Op::Ld32beMaskP1V };
                        self.push_op(enc(iop, dst, 0, offset as u32));
                        self.live_acc_i = Some(v);
                        return;
                    }
                    if to_acc_i && self.live_acc_i == Some(base) {
                        self.push_op(enc(Op::Ld32beMaskAA, 0, 0, offset as u32));
                        self.live_acc_i = Some(v);
                        return;
                    }
                }
                let iop = match (acc.bytes, acc.big, acc.signed, to_acc_i) {
                    (1, _, false, true) => Some(Op::Ld8uMaskVA),
                    (1, _, false, false) => Some(Op::Ld8uMaskVV),
                    (1, _, true, _) if ty == Type::I32 => Some(Op::Ld8sMaskVV),
                    (2, true, false, _) => Some(Op::Ld16beUMaskVV),
                    (2, true, true, _) if ty == Type::I32 => Some(Op::Ld16beSMaskVV),
                    (4, true, _, true) if ty == Type::I32 || !acc.signed => Some(Op::Ld32beMaskVA),
                    (4, true, _, false) if ty == Type::I32 || !acc.signed => Some(Op::Ld32beMaskVV),
                    (8, true, _, _) => Some(Op::Ld64beMaskVV),
                    _ => None,
                };
                if let Some(iop) = iop {
                    let sb = self.ensure_vreg(base, SCRATCH_S0);
                    self.push_op(enc(iop, dst, sb, offset as u32));
                    self.live_acc_i = Some(v);
                    return;
                }
            }

            // 4. HostWords fast big-endian loads (1, 2, 4, 8 bytes)
            if self.setup.space0_hw_biased && s.addr == Type::I64 {
                if acc.bytes == 4 && acc.big && bl == VLoc::Pin0 {
                    let iop = if acc.signed && ty == Type::I64 { Op::Ld32beHwSP0V } else { Op::Ld32beHwP0V };
                    self.push_op(enc(iop, dst, 0, offset as u32));
                    self.live_acc_i = Some(v);
                    return;
                }
                let iop = match (acc.bytes, acc.big, acc.signed, ty) {
                    (1, _, false, _) => Some(Op::Ld8uHwVV),
                    (1, _, true, Type::I64) => Some(Op::Ld8sHwVV),
                    (2, true, false, _) => Some(Op::Ld16beUHwVV),
                    (2, true, true, Type::I64) => Some(Op::Ld16beSHwVV),
                    (4, true, false, _) => Some(Op::Ld32beHwVV),
                    (4, true, true, Type::I64) => Some(Op::Ld32beHwSVV),
                    (4, true, true, Type::I32) => Some(Op::Ld32beHwVV),
                    (8, true, _, Type::I64) => Some(Op::Ld64beHwVV),
                    _ => None,
                };
                if let Some(iop) = iop {
                    let sb = self.ensure_vreg(base, SCRATCH_S0);
                    self.push_op(enc(iop, dst, sb, offset as u32));
                    self.live_acc_i = Some(v);
                    return;
                }
            }
        }

        // General / checked / slow / vector load.
        let why = if acc.bytes == 16 {
            Why::Guard
        } else if s.guarded && known != Known::Nothing && self.setup.quick.leave_on_fault {
            Why::Fault
        } else {
            Why::Slow(acc)
        };
        let cold_idx = self.add_cold_exit(why, exit);
        let (bk, bs) = self.cold_loc(base);
        let (dst_loc_kind, dst_slot) = if ty == Type::V128 {
            (LOC_VEC, u16::from(self.vec_dst(v)))
        } else {
            (LOC_VREG, u16::from(self.vreg_dst(v)))
        };
        let c = &mut self.cold[cold_idx];
        c.space_id = acc.space.0;
        c.bytes = acc.bytes;
        c.big = u8::from(acc.big);
        c.signed_ext = u8::from(acc.signed);
        c.dst_ty = Self::ty_code(ty);
        c.dst_loc_kind = dst_loc_kind;
        c.dst_slot = dst_slot;
        c.base_loc_kind = bk;
        c.base_slot = bs;
        c.offset = offset;
        c.known = known as u8;
        c.is_fault_exit = u8::from(why == Why::Fault);

        // Inline preserve_none checked loads for Space 0 (HostWords or masked 32-bit): zero C call on fast path!
        if acc.space.0 == 0 && !s.guarded && acc.bytes <= 8 && ty != Type::V128 {
            if self.setup.space0_hw_biased && s.addr == Type::I64 && !s.unaligned {
                let iop = match (acc.bytes, acc.big, acc.signed, ty) {
                    (1, _, false, _) => Some(Op::Ld8uHwChk),
                    (1, _, true, Type::I64) => Some(Op::Ld8sHwChk),
                    (2, true, false, _) => Some(Op::Ld16beUHwChk),
                    (2, true, true, Type::I64) => Some(Op::Ld16beSHwChk),
                    (4, true, false, _) => Some(Op::Ld32beHwChk),
                    (4, true, true, Type::I64) => Some(Op::Ld32beHwSChk),
                    (4, true, true, Type::I32) => Some(Op::Ld32beHwChk),
                    (8, true, _, Type::I64) => Some(Op::Ld64beHwChk),
                    _ => None,
                };
                if let Some(iop) = iop {
                    let dst = self.vreg_dst(v);
                    let sb = self.ensure_vreg(base, SCRATCH_S0);
                    self.push_op(enc(iop, dst, sb, offset as u32));
                    let p = self.code.len();
                    self.code.push(0);
                    self.cold_patches.push((p, cold_idx));
                    self.live_acc_i = Some(v);
                    return;
                }
            }
            if self.setup.space0_masked_32 && s.unaligned {
                let iop = match (acc.bytes, acc.big, acc.signed, ty) {
                    (1, _, false, _) => Some(Op::Ld8uMaskChk),
                    (4, true, _, Type::I32) | (4, true, false, _) => Some(Op::Ld32beMaskChk),
                    (8, true, _, Type::I64) => Some(Op::Ld64beMaskChk),
                    _ => None,
                };
                if let Some(iop) = iop {
                    let dst = self.vreg_dst(v);
                    let sb = self.ensure_vreg(base, SCRATCH_S0);
                    self.push_op(enc(iop, dst, sb, offset as u32));
                    let p = self.code.len();
                    self.code.push(0);
                    self.cold_patches.push((p, cold_idx));
                    self.live_acc_i = Some(v);
                    return;
                }
            }
        }

        self.push_op(enc(Op::LoadGeneral, 0, 0, 0));
        let p = self.code.len();
        self.code.push(0);
        self.cold_patches.push((p, cold_idx));
        self.live_acc_i = if ty != Type::V128 { Some(v) } else { None };
        self.live_acc_f = None;
    }

    fn emit_store(&mut self, acc: Access, base: Value, offset: i32, value: Value, known: Known, exit: Snap) {
        let s = &self.setup.setup.guest.spaces[acc.space.0 as usize];
        let is_fast = known == Known::Fast || ((s.open() || s.flat()) && s.protect.is_none() && s.dirty.is_none());

        if is_fast && acc.space.0 == 0 && acc.bytes <= 8 {
            let bl = self.scratch.locs[base.0 as usize];
            let vl = self.scratch.locs[value.0 as usize];

            // 1. Flat 64-bit fast store
            if self.setup.space0_flat && !acc.big {
                let sb = self.ensure_vreg(base, SCRATCH_S0);
                let sv = self.ensure_vreg(value, SCRATCH_S1);
                let iop = match acc.bytes {
                    1 => Op::St8FlatVV,
                    2 => Op::St16leFlatVV,
                    4 => Op::St32leFlatVV,
                    8 => Op::St64leFlatVV,
                    _ => unreachable!(),
                };
                self.push_op(enc(iop, sv, sb, offset as u32));
                return;
            }

            // 2. Unmasked / biased 32-bit Space 0 fast store
            if self.setup.space0_unmasked_32 {
                if self.live_acc_f == Some(value) && acc.big && matches!(acc.bytes, 4 | 8) {
                    if bl == VLoc::Pin0 {
                        let iop = if acc.bytes == 8 { Op::St64beP0F } else { Op::St32beP0F };
                        self.push_op(enc(iop, 0, 0, offset as u32));
                        return;
                    }
                    if matches!(bl, VLoc::VReg(_)) {
                        let iop = if acc.bytes == 8 { Op::St64beVF } else { Op::St32beVF };
                        self.push_op(enc(iop, 0, self.vreg_dst(base), offset as u32));
                        return;
                    }
                }
                if acc.bytes == 4 && acc.big {
                    if bl == VLoc::Pin0 {
                        if vl == VLoc::Pin1 {
                            self.push_op(enc(Op::St32beP0P1, 0, 0, offset as u32));
                            return;
                        }
                        if self.live_acc_i == Some(value) {
                            self.push_op(enc(Op::St32beP0A, 0, 0, offset as u32));
                            return;
                        }
                        let sv = self.ensure_vreg(value, SCRATCH_S1);
                        self.push_op(enc(Op::St32beP0V, sv, 0, offset as u32));
                        return;
                    }
                    if bl == VLoc::Pin1 {
                        if self.live_acc_i == Some(value) {
                            self.push_op(enc(Op::St32beP1A, 0, 0, offset as u32));
                            return;
                        }
                        let sv = self.ensure_vreg(value, SCRATCH_S1);
                        self.push_op(enc(Op::St32beP1V, sv, 0, offset as u32));
                        return;
                    }
                    if self.live_acc_i == Some(value) && matches!(bl, VLoc::VReg(_)) {
                        self.push_op(enc(Op::St32beVA, 0, self.vreg_dst(base), offset as u32));
                        return;
                    }
                }
                let sb = self.ensure_vreg(base, SCRATCH_S0);
                let sv = self.ensure_vreg(value, SCRATCH_S1);
                let iop = match (acc.bytes, acc.big) {
                    (1, _) => Op::St8VV,
                    (2, false) => Op::St16leVV,
                    (2, true) => Op::St16beVV,
                    (4, false) => Op::St32leVV,
                    (4, true) => Op::St32beVV,
                    (8, false) => Op::St64leVV,
                    (8, true) => Op::St64beVV,
                    _ => unreachable!(),
                };
                self.push_op(enc(iop, sv, sb, offset as u32));
                return;
            }

            // 3. Masked 32-bit Space 0 fast store
            if self.setup.space0_masked_32 && (acc.bytes == 1 || acc.big) {
                if self.live_acc_f == Some(value) && acc.big && matches!(acc.bytes, 4 | 8) {
                    if acc.bytes == 8 && bl == VLoc::Pin0 {
                        self.push_op(enc(Op::St64beMaskP0F, 0, 0, offset as u32));
                        return;
                    }
                    if matches!(bl, VLoc::VReg(_)) {
                        let iop = if acc.bytes == 8 { Op::St64beMaskVF } else { Op::St32beMaskVF };
                        self.push_op(enc(iop, 0, self.vreg_dst(base), offset as u32));
                        return;
                    }
                }
                if acc.bytes == 4 && acc.big {
                    if bl == VLoc::Pin0 {
                        if vl == VLoc::Pin1 {
                            self.push_op(enc(Op::St32beMaskP0P1, 0, 0, offset as u32));
                            return;
                        }
                        if self.live_acc_i == Some(value) {
                            self.push_op(enc(Op::St32beMaskP0A, 0, 0, offset as u32));
                            return;
                        }
                        let sv = self.ensure_vreg(value, SCRATCH_S1);
                        self.push_op(enc(Op::St32beMaskP0V, sv, 0, offset as u32));
                        return;
                    }
                    if bl == VLoc::Pin1 {
                        if self.live_acc_i == Some(value) {
                            self.push_op(enc(Op::St32beMaskP1A, 0, 0, offset as u32));
                            return;
                        }
                        let sv = self.ensure_vreg(value, SCRATCH_S1);
                        self.push_op(enc(Op::St32beMaskP1V, sv, 0, offset as u32));
                        return;
                    }
                    if self.live_acc_i == Some(value) && matches!(bl, VLoc::VReg(_)) {
                        self.push_op(enc(Op::St32beMaskVA, 0, self.vreg_dst(base), offset as u32));
                        return;
                    }
                }
                let sb = self.ensure_vreg(base, SCRATCH_S0);
                let sv = self.ensure_vreg(value, SCRATCH_S1);
                let iop = match acc.bytes {
                    1 => Op::St8MaskVV,
                    2 => Op::St16beMaskVV,
                    4 => Op::St32beMaskVV,
                    8 => Op::St64beMaskVV,
                    _ => unreachable!(),
                };
                self.push_op(enc(iop, sv, sb, offset as u32));
                return;
            }

            // 4. HostWords fast big-endian stores (1, 2, 4, 8 bytes)
            if self.setup.space0_hw_biased && s.addr == Type::I64 {
                if acc.bytes == 4 && acc.big && bl == VLoc::Pin0 {
                    let sv = self.ensure_vreg(value, SCRATCH_S1);
                    self.push_op(enc(Op::St32beHwP0V, sv, 0, offset as u32));
                    return;
                }
                let iop = match (acc.bytes, acc.big) {
                    (1, _) => Some(Op::St8HwVV),
                    (2, true) => Some(Op::St16beHwVV),
                    (4, true) => Some(Op::St32beHwVV),
                    (8, true) => Some(Op::St64beHwVV),
                    _ => None,
                };
                if let Some(iop) = iop {
                    let sb = self.ensure_vreg(base, SCRATCH_S0);
                    let sv = self.ensure_vreg(value, SCRATCH_S1);
                    self.push_op(enc(iop, sv, sb, offset as u32));
                    return;
                }
            }
        }

        // Inline preserve_none checked fast stores for Space 0 (open masked or HostWords):
        // handles 99.99% fast path (protect check + dirty mark + store) with ZERO C call!
        let use_mask_chk = acc.space.0 == 0
            && self.setup.space0_masked_32
            && s.open()
            && !s.guarded
            && acc.bytes <= 8
            && (acc.bytes == 1 || acc.big);
        let use_hw_chk = acc.space.0 == 0
            && self.setup.space0_hw_biased
            && !s.guarded
            && !s.unaligned
            && s.addr == Type::I64
            && acc.bytes <= 8
            && (acc.bytes == 1 || acc.big);

        // Build ColdExit for slow path.
        let why = if acc.bytes == 16 {
            Why::Guard
        } else if s.guarded && known != Known::Nothing && self.setup.quick.leave_on_fault {
            Why::Fault
        } else {
            Why::Slow(acc)
        };
        let cold_idx = self.add_cold_exit(why, exit);
        let (bk, bs) = self.cold_loc(base);
        let (vk, vs) = self.cold_loc(value);
        let c = &mut self.cold[cold_idx];
        c.space_id = acc.space.0;
        c.bytes = acc.bytes;
        c.big = u8::from(acc.big);
        c.base_loc_kind = bk;
        c.base_slot = bs;
        c.val_loc_kind = vk;
        c.val_slot = vs;
        c.offset = offset;
        c.known = known as u8;
        c.is_fault_exit = u8::from(why == Why::Fault);

        if use_mask_chk {
            if acc.bytes == 4
                && self.live_acc_i == Some(value)
                && matches!(self.scratch.locs[base.0 as usize], VLoc::VReg(_))
            {
                let sb = self.vreg_dst(base);
                self.cold[cold_idx].val_loc_kind = LOC_ACC_I;
                self.cold[cold_idx].val_slot = 0;
                self.push_op(enc(Op::St32beMaskChkA, 0, sb, offset as u32));
                let p = self.code.len();
                self.code.push(0);
                self.cold_patches.push((p, cold_idx));
                return;
            }
            let sb = self.ensure_vreg(base, SCRATCH_S0);
            let sv = self.ensure_vreg(value, SCRATCH_S1);
            let iop = match acc.bytes {
                1 => Op::St8MaskChk,
                2 => Op::St16beMaskChk,
                4 => Op::St32beMaskChk,
                8 => Op::St64beMaskChk,
                _ => unreachable!(),
            };
            self.push_op(enc(iop, sv, sb, offset as u32));
            let p = self.code.len();
            self.code.push(0);
            self.cold_patches.push((p, cold_idx));
            return;
        }
        if use_hw_chk {
            let sb = self.ensure_vreg(base, SCRATCH_S0);
            let sv = self.ensure_vreg(value, SCRATCH_S1);
            let iop = match acc.bytes {
                1 => Op::St8HwChk,
                2 => Op::St16beHwChk,
                4 => Op::St32beHwChk,
                8 => Op::St64beHwChk,
                _ => unreachable!(),
            };
            self.push_op(enc(iop, sv, sb, offset as u32));
            let p = self.code.len();
            self.code.push(0);
            self.cold_patches.push((p, cold_idx));
            return;
        }

        self.push_op(enc(Op::StoreGeneral, 0, 0, 0));
        let p = self.code.len();
        self.code.push(0);
        self.cold_patches.push((p, cold_idx));
        self.live_acc_i = None;
        self.live_acc_f = None;
        self.acc_only_pending = false;
    }

    #[allow(clippy::too_many_arguments)]
    fn emit_check(&mut self, space_id: u8, base: Value, lo: i32, hi: i32, align: u8, ask: Ask, exit: Snap) {
        let cold_idx = self.add_cold_exit(Why::Check, exit);
        let sp = &self.setup.setup.guest.spaces[space_id as usize];
        // Fast inline Space 0 Address check (32-bit and 64-bit)!
        if space_id == 0 && ask == Ask::Address && matches!(sp.addr, Type::I32 | Type::I64) {
            let bl = self.scratch.locs[base.0 as usize];
            let a = match bl {
                VLoc::Pin0 => Some(255u8),
                VLoc::Pin1 => Some(254u8),
                VLoc::VReg(s) => Some(s),
                _ => None,
            };
            if let Some(a) = a {
                let stub = self.add_cold_stub(cold_idx);
                let len = (i64::from(hi) - i64::from(lo)) as u32;
                let op = if sp.addr == Type::I64 { Op::CheckAddr64Fast } else { Op::CheckAddr32Fast };
                self.push_op(enc(op, a, align - 1, lo as u32));
                let w2_at = self.code.len();
                self.code.push(u64::from(len));
                self.fixups.push(Fixup::Upper32(w2_at, Target::ColdStub(stub)));
                return;
            }
        }
        // Fast inline Space 0 Tables check (non-guarded, fits in i16 lo/hi and <= 1 protect page)!
        if space_id == 0
            && ask == Ask::Tables
            && !sp.guarded
            && i16::try_from(lo).is_ok()
            && i16::try_from(hi).is_ok()
            && align <= 8
            && sp.protect.is_none_or(|p| i64::from(hi) - i64::from(lo) <= (1i64 << p.shift))
        {
            let bl = self.scratch.locs[base.0 as usize];
            let a = match bl {
                VLoc::Pin0 => Some(255u8),
                VLoc::Pin1 => Some(254u8),
                VLoc::VReg(s) => Some(s),
                _ => None,
            };
            if let Some(a) = a {
                let stub = self.add_cold_stub(cold_idx);
                let flags = u8::from(sp.addr == Type::I64) | (align << 4);
                self.push_op(enc_lohi(Op::CheckTablesFast, a, flags, lo as i16 as u16, hi as i16 as u16));
                let w2_at = self.code.len();
                self.code.push(0);
                self.fixups.push(Fixup::Lower32(w2_at, Target::ColdStub(stub)));
                return;
            }
        }

        let (bk, bs) = self.cold_loc(base);
        let c = &mut self.cold[cold_idx];
        c.space_id = space_id;
        c.base_loc_kind = bk;
        c.base_slot = bs;
        c.offset = lo;
        c.check_hi = hi;
        c.align = align;
        c.ask = match ask {
            Ask::Address => 0,
            Ask::Align => 1,
            Ask::Near => 2,
            Ask::Tables => 3,
        };
        self.push_op(enc(Op::CheckGeneral, 0, 0, 0));
        let p = self.code.len();
        self.code.push(0);
        self.cold_patches.push((p, cold_idx));
    }

    fn emit_poll_and_jump(&mut self, poll_snap: Snap, pending_tick: u32, edge: &Edge, _next_b: Option<usize>) {
        // Notice: `edge` runs AFTER `poll` succeeds! So `poll` must come BEFORE edge moves!
        let cold_idx = self.add_cold_exit(Why::Deadline, poll_snap);
        let stub = self.add_cold_stub(cold_idx);
        let to = edge.to.0 as usize;

        let (scalar_seq, scalar_other, vec_seq, vec_other) = self.plan_edge_moves(edge);
        let no_other = scalar_other.is_empty() && vec_seq.is_empty() && vec_other.is_empty();

        if no_other && scalar_seq.is_empty() && pending_tick <= 255 {
            // Single fused `POLL_TICK_JMP` instruction!
            let op = if !self.setup.setup.layout.counts {
                Op::PollUncountedJmp
            } else if self.setup.setup.layout.stop.is_some() {
                Op::PollTickJmp
            } else {
                Op::PollTickJmpNostop
            };
            let at = self.code.len();
            self.push_op(enc_lohi(op, pending_tick as u8, 0, 0, 0));
            self.fixups.push(Fixup::Lo16(at, Target::Block(to)));
            self.fixups.push(Fixup::Hi16(at, Target::ColdStub(stub)));
            return;
        }

        if no_other && self.setup.setup.layout.counts && pending_tick <= 255 && scalar_seq.len() == 1 {
            let (d0, s0) = scalar_seq[0];
            let op =
                if self.setup.setup.layout.stop.is_some() { Op::PollTickMov1Jmp } else { Op::PollTickMov1JmpNostop };
            let at = self.code.len();
            self.push_op(enc_abcd(op, pending_tick as u8, d0, s0, 0, 0));
            let w2 = self.code.len();
            self.code.push(0);
            self.fixups.push(Fixup::Hi16W2(at, Target::Block(to)));
            self.fixups.push(Fixup::Lower32(w2, Target::ColdStub(stub)));
            return;
        }

        if no_other && self.setup.setup.layout.counts && pending_tick <= 255 && scalar_seq.len() == 2 {
            let (d0, s0) = scalar_seq[0];
            let (d1, s1) = scalar_seq[1];
            let op =
                if self.setup.setup.layout.stop.is_some() { Op::PollTickMov2Jmp } else { Op::PollTickMov2JmpNostop };
            let at = self.code.len();
            self.push_op(enc_abcd(op, pending_tick as u8, d0, s0, d1, 0));
            let w2 = self.code.len();
            self.code.push(u64::from(s1));
            self.fixups.push(Fixup::Hi16W2(at, Target::Block(to)));
            self.fixups.push(Fixup::Upper32(w2, Target::ColdStub(stub)));
            return;
        }

        // Emit poll, then edge moves + fused jump.
        if !self.setup.setup.layout.counts {
            let at = self.code.len();
            self.push_op(enc(Op::PollUncounted, 0, 0, 0));
            self.fixups.push(Fixup::Imm32(at, Target::ColdStub(stub)));
        } else if pending_tick <= 255 {
            let op = if self.setup.setup.layout.stop.is_some() { Op::PollTick } else { Op::PollTickNostop };
            let at = self.code.len();
            self.push_op(enc(op, pending_tick as u8, 0, 0));
            self.fixups.push(Fixup::Imm32(at, Target::ColdStub(stub)));
        } else {
            self.push_op(enc(Op::Tick, 0, 0, pending_tick));
            let op = if self.setup.setup.layout.stop.is_some() { Op::PollTick } else { Op::PollTickNostop };
            let at = self.code.len();
            self.push_op(enc(op, 0, 0, 0));
            self.fixups.push(Fixup::Imm32(at, Target::ColdStub(stub)));
        }
        self.emit_edge_moves_and_jmp(edge, 0, to);
    }

    #[allow(clippy::too_many_arguments)]
    fn emit_fused_cmp_branch(
        &mut self,
        pre_or: Option<Value>,
        pre_cmp: Option<Value>,
        cmp_v: Value,
        pending_tick: u32,
        t_edge: &Edge,
        f_edge: &Edge,
        next_b: Option<usize>,
    ) {
        let IrOp::Cmp(mut cmp_op, a, b) = self.f.inst(cmp_v).op else { unreachable!() };
        let ty = self.f.inst(a).ty.unwrap();
        let wide = ty == Type::I64;

        let t_moves = !self.needed_edge_moves(t_edge).is_empty();
        let f_moves = !self.needed_edge_moves(f_edge).is_empty();

        // Check if taken edge is a pure poll-jump loop latch block (`[Tick, Poll] + Jump(back)`) with 0 moves!
        let latch_info = if !t_moves
            && pending_tick == 0
            && cmp_op == Cmp::Ne
            && self.const_val(b) == Some(0)
            && pre_cmp.is_some_and(|pv| matches!(self.f.inst(pv).op, IrOp::Bin(Bin::Add | Bin::Sub, ..)))
        {
            self.as_pure_poll_latch(t_edge.to.0 as usize)
        } else {
            None
        };

        // Decide whether to invert so the fallthrough matches `next_b` (saving a jump!).
        let t_to = t_edge.to.0 as usize;
        let wants_invert = latch_info.is_none() && !t_moves && next_b == Some(t_to) && !self.is_entry_block[t_to];
        let invert = match pre_cmp {
            Some(pv) if matches!(self.f.inst(pv).op, IrOp::Bin(Bin::Add | Bin::Sub, ..)) => {
                wants_invert && matches!(cmp_op, Cmp::Eq | Cmp::Ne) && self.const_val(b).is_some()
            }
            _ => wants_invert,
        };
        let (taken_edge, fall_edge, taken_has_moves) =
            if invert { (f_edge, t_edge, f_moves) } else { (t_edge, f_edge, t_moves) };
        let mut flipped_gt = false;
        if invert {
            // Invert integer comparison: Eq<->Ne, SLt<->SGe, SLe<->SGt, ULt<->UGe, ULe<->UGt.
            match cmp_op {
                Cmp::Eq => cmp_op = Cmp::Ne,
                Cmp::Ne => cmp_op = Cmp::Eq,
                _ => flipped_gt = true,
            }
        }

        let taken_label =
            if taken_has_moves { Target::Label(self.new_label()) } else { Target::Block(taken_edge.to.0 as usize) };

        let mut emitted = false;
        if let Some(pv) = pre_cmp {
            match self.f.inst(pv).op {
                IrOp::Bin(Bin::And, x, m) => {
                    let (val_v, mask) = if let Some(k) = self.const_val(m) {
                        (x, k as u16)
                    } else {
                        (m, self.const_val(x).unwrap() as u16)
                    };
                    if let Some(ov) = pre_or
                        && let IrOp::Bin(Bin::Or, ox, oy) = self.f.inst(ov).op
                    {
                        let sx = self.vreg_dst(ox);
                        let sy = self.vreg_dst(oy);
                        let op = if cmp_op == Cmp::Eq { Op::FusedOrAnd32CmpEq0Br } else { Op::FusedOrAnd32CmpNe0Br };
                        let at = self.code.len();
                        self.push_op(enc_abcd(op, sx, sy, mask as u8, pending_tick as u8, 0));
                        self.fixups.push(Fixup::Hi16(at, taken_label));
                        emitted = true;
                    } else {
                        let sx = self.vreg_dst(val_v);
                        let op = if cmp_op == Cmp::Eq { Op::FusedAnd32ViCmpEq0Br } else { Op::FusedAnd32ViCmpNe0Br };
                        let at = self.code.len();
                        self.push_op(enc_lohi(op, sx, 0, mask, 0));
                        self.fixups.push(Fixup::Hi16(at, taken_label));
                        emitted = true;
                    }
                }
                IrOp::Bin(op @ (Bin::Add | Bin::Sub), _, k) => {
                    let kc = self.const_val(k).unwrap();
                    let delta = if op == Bin::Add { kc as i32 } else { (kc as i32).wrapping_neg() } as i8 as u8;
                    let slot = self.vreg_dst(pv);
                    if let Some((latch_tick, poll_snap, back_to)) = latch_info {
                        let cold_idx = self.add_cold_exit(Why::Deadline, poll_snap);
                        let stub = self.add_cold_stub(cold_idx);
                        let iop = if self.setup.setup.layout.stop.is_some() {
                            Op::FusedAdd32ViCmpNe0PollBr
                        } else {
                            Op::FusedAdd32ViCmpNe0PollBrNostop
                        };
                        let at = self.code.len();
                        self.push_op(enc_abcd(iop, slot, delta, latch_tick, 0, 0));
                        let w2 = self.code.len();
                        self.code.push(0);
                        self.fixups.push(Fixup::Hi16W2(at, Target::Block(back_to)));
                        self.fixups.push(Fixup::Lower32(w2, Target::ColdStub(stub)));
                        emitted = true;
                    } else if let Some(imm) = self.const_val(b) {
                        let iop = match cmp_op {
                            Cmp::Eq => Op::FusedAdd32ViCmpEqBr,
                            Cmp::Ne => Op::FusedAdd32ViCmpNeBr,
                            Cmp::SLt => Op::FusedAdd32ViCmpSltBr,
                            Cmp::ULt => Op::FusedAdd32ViCmpUltBr,
                            _ => unreachable!(),
                        };
                        let at = self.code.len();
                        self.push_op(enc_lohi(iop, slot, delta, imm as u16, 0));
                        self.fixups.push(Fixup::Hi16(at, taken_label));
                        emitted = true;
                    } else {
                        let sc = self.vreg_dst(b);
                        let iop = match cmp_op {
                            Cmp::Ne => Op::FusedAdd32ViCmpNeVBr,
                            Cmp::ULt => Op::FusedAdd32ViCmpUltVBr,
                            Cmp::SLt => Op::FusedAdd32ViCmpSltVBr,
                            _ => unreachable!(),
                        };
                        let at = self.code.len();
                        self.push_op(enc_abcd(iop, slot, delta, sc, pending_tick as u8, 0));
                        self.fixups.push(Fixup::Hi16(at, taken_label));
                        emitted = true;
                    }
                }
                _ => unreachable!(),
            }
        }

        // Try immediate cmp+br (fits signed i16 / unsigned u16, with pending_tick <= 255!).
        let cb = self.const_val(b);
        if !emitted
            && !wide
            && pending_tick <= 255
            && let Some(imm) = cb
        {
            let fits_signed = i16::try_from(imm as u32 as i32).is_ok();
            let fits_unsigned = u16::try_from(imm as u32).is_ok();
            let iop = match (cmp_op, flipped_gt) {
                (Cmp::Eq, false) if fits_signed => Some((Op::Cmp32EqViBr, Op::Cmp32EqAiBr)),
                (Cmp::Ne, false) if fits_signed => Some((Op::Cmp32NeViBr, Op::Cmp32NeAiBr)),
                (Cmp::SLt, false) if fits_signed => Some((Op::Cmp32SltViBr, Op::Cmp32SltAiBr)),
                (Cmp::SLe, false) if fits_signed => Some((Op::Cmp32SleViBr, Op::Cmp32SleAiBr)),
                (Cmp::SLe, true) if fits_signed => Some((Op::Cmp32SgtViBr, Op::Cmp32SgtAiBr)),
                (Cmp::SLt, true) if fits_signed => Some((Op::Cmp32SgeViBr, Op::Cmp32SgeAiBr)),
                (Cmp::ULt, false) if fits_unsigned => Some((Op::Cmp32UltViBr, Op::Cmp32UltAiBr)),
                (Cmp::ULe, false) if fits_unsigned => Some((Op::Cmp32UleViBr, Op::Cmp32UleAiBr)),
                (Cmp::ULe, true) if fits_unsigned => Some((Op::Cmp32UgtViBr, Op::Cmp32UgtViBr)),
                (Cmp::ULt, true) if fits_unsigned => Some((Op::Cmp32UgeViBr, Op::Cmp32UgeViBr)),
                _ => None,
            };
            if let Some((vi_op, ai_op)) = iop {
                let lo16 = imm as u16;
                if self.live_acc_i == Some(a) && vi_op != ai_op {
                    let at = self.code.len();
                    self.push_op(enc_lohi(ai_op, 0, pending_tick as u8, lo16, 0));
                    self.fixups.push(Fixup::Hi16(at, taken_label));
                } else {
                    let sa = self.ensure_vreg(a, SCRATCH_S0);
                    let at = self.code.len();
                    self.push_op(enc_lohi(vi_op, sa, pending_tick as u8, lo16, 0));
                    self.fixups.push(Fixup::Hi16(at, taken_label));
                }
                emitted = true;
            }
        } else if !emitted
            && wide
            && pending_tick <= 255
            && !flipped_gt
            && matches!(cmp_op, Cmp::Eq | Cmp::Ne)
            && let Some(imm) = cb
            && i16::try_from(imm as i64).is_ok()
        {
            let sa = self.ensure_vreg(a, SCRATCH_S0);
            let iop = if cmp_op == Cmp::Eq { Op::Cmp64EqViBr } else { Op::Cmp64NeViBr };
            let at = self.code.len();
            self.push_op(enc_lohi(iop, sa, pending_tick as u8, imm as i16 as u16, 0));
            self.fixups.push(Fixup::Hi16(at, taken_label));
            emitted = true;
        }

        if !emitted {
            let use_vv_tick = !wide && pending_tick > 0 && pending_tick <= 255;
            if pending_tick > 0 && !use_vv_tick {
                self.push_op(enc(Op::Tick, 0, 0, pending_tick));
            }
            let sa = self.ensure_vreg(a, SCRATCH_S0);
            let sb = self.ensure_vreg(b, SCRATCH_S1);
            if use_vv_tick {
                let op = match (cmp_op, flipped_gt) {
                    (Cmp::Eq, false) => Op::Cmp32EqVvTickBr,
                    (Cmp::Ne, false) => Op::Cmp32NeVvTickBr,
                    (Cmp::SLt, false) => Op::Cmp32SltVvTickBr,
                    (Cmp::SLe, false) => Op::Cmp32SleVvTickBr,
                    (Cmp::ULt, false) => Op::Cmp32UltVvTickBr,
                    (Cmp::ULe, false) => Op::Cmp32UleVvTickBr,
                    (Cmp::SLe, true) => Op::Cmp32SgtVvTickBr,
                    (Cmp::SLt, true) => Op::Cmp32SgeVvTickBr,
                    (Cmp::ULe, true) => Op::Cmp32UgtVvTickBr,
                    (Cmp::ULt, true) => Op::Cmp32UgeVvTickBr,
                    _ => unreachable!(),
                };
                let at = self.code.len();
                self.push_op(enc_abcd(op, sa, sb, pending_tick as u8, 0, 0));
                self.fixups.push(Fixup::Hi16(at, taken_label));
            } else {
                let (iop, x, y) = if !wide {
                    let op = match (cmp_op, flipped_gt) {
                        (Cmp::Eq, false) => Op::Cmp32EqVvBr,
                        (Cmp::Ne, false) => Op::Cmp32NeVvBr,
                        (Cmp::SLt, false) => Op::Cmp32SltVvBr,
                        (Cmp::SLe, false) => Op::Cmp32SleVvBr,
                        (Cmp::ULt, false) => Op::Cmp32UltVvBr,
                        (Cmp::ULe, false) => Op::Cmp32UleVvBr,
                        (Cmp::SLe, true) => Op::Cmp32SgtVvBr,
                        (Cmp::SLt, true) => Op::Cmp32SgeVvBr,
                        (Cmp::ULe, true) => Op::Cmp32UgtVvBr,
                        (Cmp::ULt, true) => Op::Cmp32UgeVvBr,
                        _ => unreachable!(),
                    };
                    (op, sa, sb)
                } else {
                    // For 64-bit inverted `<` -> `>=`, swap operands: `!(a < b)` is `b <= a`; `!(a <= b)` is `b < a`!
                    match (cmp_op, flipped_gt) {
                        (Cmp::Eq, false) => (Op::Cmp64EqVvBr, sa, sb),
                        (Cmp::Ne, false) => (Op::Cmp64NeVvBr, sa, sb),
                        (Cmp::SLt, false) => (Op::Cmp64SltVvBr, sa, sb),
                        (Cmp::SLe, false) => (Op::Cmp64SleVvBr, sa, sb),
                        (Cmp::ULt, false) => (Op::Cmp64UltVvBr, sa, sb),
                        (Cmp::ULe, false) => (Op::Cmp64UleVvBr, sa, sb),
                        (Cmp::SLt, true) => (Op::Cmp64SleVvBr, sb, sa),
                        (Cmp::SLe, true) => (Op::Cmp64SltVvBr, sb, sa),
                        (Cmp::ULt, true) => (Op::Cmp64UleVvBr, sb, sa),
                        (Cmp::ULe, true) => (Op::Cmp64UltVvBr, sb, sa),
                        _ => unreachable!(),
                    }
                };
                let at = self.code.len();
                self.push_op(enc(iop, x, y, 0));
                self.fixups.push(Fixup::Imm32(at, taken_label));
            }
        }

        // Fallthrough edge.
        let fall_to = fall_edge.to.0 as usize;
        if taken_has_moves || next_b != Some(fall_to) || self.is_entry_block[fall_to] {
            self.emit_edge_moves_and_jmp(fall_edge, 0, fall_to);
        } else {
            self.emit_edge_moves(fall_edge);
        }

        // Taken edge trampoline if needed.
        if let Target::Label(lbl) = taken_label {
            self.bind_label(lbl);
            self.emit_edge_moves_and_jmp(taken_edge, 0, taken_edge.to.0 as usize);
        }
    }

    fn emit_branch(&mut self, cond: Value, pending_tick: u32, t_edge: &Edge, f_edge: &Edge, next_b: Option<usize>) {
        let t_moves = !self.needed_edge_moves(t_edge).is_empty();
        let taken_target = if t_moves { Target::Label(self.new_label()) } else { Target::Block(t_edge.to.0 as usize) };

        if pending_tick > 255 {
            self.push_op(enc(Op::Tick, 0, 0, pending_tick));
        }
        let tick8 = if pending_tick <= 255 { pending_tick as u8 } else { 0 };
        if self.live_acc_i == Some(cond) {
            let op = if tick8 > 0 { Op::BrATick } else { Op::BrA };
            let at = self.code.len();
            self.push_op(enc(op, 0, tick8, 0));
            self.fixups.push(Fixup::Imm32(at, taken_target));
        } else {
            let sc = self.ensure_vreg(cond, SCRATCH_S0);
            let op = if tick8 > 0 { Op::BrVTick } else { Op::BrV };
            let at = self.code.len();
            self.push_op(enc(op, sc, tick8, 0));
            self.fixups.push(Fixup::Imm32(at, taken_target));
        }

        let f_to = f_edge.to.0 as usize;
        if t_moves || next_b != Some(f_to) || self.is_entry_block[f_to] {
            self.emit_edge_moves_and_jmp(f_edge, 0, f_to);
        } else {
            self.emit_edge_moves(f_edge);
        }

        if let Target::Label(lbl) = taken_target {
            self.bind_label(lbl);
            self.emit_edge_moves_and_jmp(t_edge, 0, t_edge.to.0 as usize);
        }
    }

    fn emit_leave(&mut self, how: Leave, snap: Snap, pending_tick: u32) {
        let (s, _) = self.f.snap(snap);
        let layout = &self.setup.setup.layout;
        let can_link = !matches!(how, Leave::Stop(_)) && s.next.is_none();

        if can_link
            && layout.patch
            && let Pc::Const(target_pc) = s.pc
        {
            // Direct patchable link!
            // First: sync dirty guest registers (updates pin0/pin1 and writes dirty regs to state).
            let total_cycles = pending_tick + s.cycles;
            // For the cold exit if unlinked, pending_tick hasn't been added yet if we fold it into LinkDirectTick.
            // Wait: if unlinked, we jump to the exit stub! So add `pending_tick` BEFORE the link (or in LinkDirectTick),
            // and keep `s.cycles` ONLY in the exit? NO: if linked, `s.cycles` MUST be added to `cyc`!
            // If unlinked, `Exit::apply` adds `s.cycles`, so `s.cycles` must NOT be added twice!
            // Solution:
            //   1. `emit_sync(snap)` writes all dirty guest registers (and updates `pin0`/`pin1`).
            //   2. If `pending_tick > 0`, add `pending_tick` BEFORE the link.
            //   3. For the `LinkDirectTick`: if linked, it adds `s.cycles` and jumps to target;
            //      wait — if UNLINKED, `LinkDirectTick` jumps to the exit stub AFTER adding `s.cycles`!
            //      So for the exit stub's `ColdExit`, simply set `exit.cycles = 0` (since `LinkDirectTick` already added `s.cycles`!)
            //      AND set `write_count = 0` (since `emit_sync` already flushed all registers!!).
            self.emit_sync(snap);
            if total_cycles > 0 && layout.counts {
                // Add all cycles before dispatching! Then cold exit has `cycles = 0`.
                // Wait: what if `has_limit` (uncounted + calls)? Then `counts` is false anyway!
            }
            let cold_idx = self.cold.len();
            self.exits.push(Exit { why: Why::Left(how), pc: Some(target_pc), next: Some(NO_NEXT), cycles: 0 });
            self.cold.push(CColdExit::default());

            if layout.limit().is_some() {
                self.push_op(enc(Op::LinkDirectLimit, 0, 0, 0));
            } else if total_cycles > 0 && layout.counts {
                self.push_op(enc(Op::LinkDirectTick, 0, 0, total_cycles));
            } else {
                self.push_op(enc(Op::LinkDirect, 0, 0, 0));
            }
            let patch_word = self.code.len();
            self.code.push(0); // patched by Linker (initialized to exit_word)
            let exit_word = self.code.len();
            self.push_op(enc(Op::LeaveCold, 0, 0, 0));
            let cp = self.code.len();
            self.code.push(0);
            self.cold_patches.push((cp, cold_idx));
            self.jumps.push((target_pc, patch_word, exit_word));
            return;
        }

        if can_link && layout.links.is_some() {
            // Table lookup link (direct or hashed)!
            // Sync dirty guest regs, materialize target pc, run LinkTable.
            if pending_tick > 0 && layout.counts {
                self.push_op(enc(Op::Tick, 0, 0, pending_tick));
            }
            // Capture target pc BEFORE sync (in case sync modifies pin0/pin1!).
            let pc_slot = match s.pc {
                Pc::Const(p) => {
                    self.emit_const_to_v(SCRATCH_S3, p);
                    SCRATCH_S3
                }
                Pc::Value(v) => self.ensure_vreg(v, SCRATCH_S3),
            };
            self.emit_sync(snap);

            // Cold exit if table lookup misses: registers are already synced, cycles still need `s.cycles`!
            let (pc_const, pc_loc_kind, pc_cslot) = match s.pc {
                Pc::Const(p) => (Some(p), LOC_NONE, 0),
                Pc::Value(_) => (None, LOC_VREG, u16::from(pc_slot)),
            };
            let cold_idx = self.cold.len();
            self.exits.push(Exit { why: Why::Left(how), pc: pc_const, next: Some(NO_NEXT), cycles: s.cycles });
            self.cold.push(CColdExit { pc_loc_kind, pc_slot: pc_cslot, ..Default::default() });

            let fast_direct = matches!(layout.links, Some(dragoon_runtime::Links::Direct(ref d)) if !d.twice)
                && layout.limit().is_none();
            let fast_hashed =
                matches!(layout.links, Some(dragoon_runtime::Links::Hashed(_))) && layout.limit().is_none();
            if fast_direct {
                let tick = if layout.counts { s.cycles } else { 0 };
                self.push_op(enc(Op::LinkDirectTbl, pc_slot, 0, tick));
            } else if fast_hashed {
                let tick = if layout.counts { s.cycles } else { 0 };
                self.push_op(enc(Op::LinkHashedTbl, pc_slot, 0, tick));
            } else {
                self.push_op(enc(Op::LinkTable, pc_slot, 0, s.cycles));
            }
            let cp = self.code.len();
            self.code.push(0);
            self.cold_patches.push((cp, cold_idx));
            return;
        }

        // Plain leave (no linking, or Leave::Stop, or delay slot with next).
        if pending_tick > 0 && layout.counts {
            self.push_op(enc(Op::Tick, 0, 0, pending_tick));
        }
        let cold_idx = self.add_cold_exit(Why::Left(how), snap);
        self.push_op(enc(Op::LeaveCold, 0, 0, 0));
        let cp = self.code.len();
        self.code.push(0);
        self.cold_patches.push((cp, cold_idx));
    }

    fn needed_edge_moves(&self, edge: &Edge) -> Vec<(Value, Value)> {
        let params = &self.f.blocks[edge.to.0 as usize].params;
        params
            .iter()
            .zip(&edge.args)
            .filter(|&(&p, _)| self.scratch.needed[p.0 as usize])
            .map(|(&p, &a)| (p, a))
            .collect()
    }

    /// Plans sequentialized edge copies (handling swaps/cycles safely).
    #[allow(clippy::type_complexity)]
    fn plan_edge_moves(&self, edge: &Edge) -> (Vec<(u8, u8)>, Vec<(u8, VLoc)>, Vec<(u8, u8)>, Vec<(u8, u32)>) {
        let pairs = self.needed_edge_moves(edge);
        if pairs.is_empty() {
            return (Vec::new(), Vec::new(), Vec::new(), Vec::new());
        }

        let mut scalar_reg_moves: Vec<(u8, u8)> = Vec::new();
        let mut scalar_other: Vec<(u8, VLoc)> = Vec::new();
        let mut vec_reg_moves: Vec<(u8, u8)> = Vec::new();
        let mut vec_other: Vec<(u8, u32)> = Vec::new();

        for (p, a) in pairs {
            let dst_loc = self.scratch.locs[p.0 as usize];
            let src_loc = self.scratch.locs[a.0 as usize];
            match (dst_loc, src_loc) {
                (VLoc::VReg(d), VLoc::VReg(s)) => {
                    if d != s {
                        scalar_reg_moves.push((d, s));
                    }
                }
                (VLoc::VReg(d), other) => {
                    scalar_other.push((d, other));
                }
                (VLoc::Vec(d), VLoc::Vec(s)) => {
                    if d != s {
                        vec_reg_moves.push((d, s));
                    }
                }
                (VLoc::Vec(d), VLoc::VecConst(vi)) => {
                    vec_other.push((d, vi));
                }
                _ => unreachable!("invalid edge move {src_loc:?} -> {dst_loc:?}"),
            }
        }

        let mut emitted_scalar: Vec<(u8, u8)> = Vec::new();
        while !scalar_reg_moves.is_empty() {
            if let Some(pos) =
                scalar_reg_moves.iter().position(|&(d, _)| !scalar_reg_moves.iter().any(|&(_, s)| s == d))
            {
                let (d, s) = scalar_reg_moves.swap_remove(pos);
                emitted_scalar.push((d, s));
            } else {
                let (_, s) = scalar_reg_moves[0];
                emitted_scalar.push((SCRATCH_S0, s));
                for m in &mut scalar_reg_moves {
                    if m.1 == s {
                        m.1 = SCRATCH_S0;
                    }
                }
            }
        }

        let mut emitted_vec: Vec<(u8, u8)> = Vec::new();
        while !vec_reg_moves.is_empty() {
            if let Some(pos) = vec_reg_moves.iter().position(|&(d, _)| !vec_reg_moves.iter().any(|&(_, s)| s == d)) {
                let (d, s) = vec_reg_moves.swap_remove(pos);
                emitted_vec.push((d, s));
            } else {
                let (_, s) = vec_reg_moves[0];
                emitted_vec.push((SCRATCH_V0, s));
                for m in &mut vec_reg_moves {
                    if m.1 == s {
                        m.1 = SCRATCH_V0;
                    }
                }
            }
        }

        (emitted_scalar, scalar_other, emitted_vec, vec_other)
    }

    /// Emits parallel edge argument copies (handling swaps/cycles safely!).
    fn emit_edge_moves(&mut self, edge: &Edge) {
        let (emitted_scalar, scalar_other, emitted_vec, vec_other) = self.plan_edge_moves(edge);
        if emitted_scalar.is_empty() && scalar_other.is_empty() && emitted_vec.is_empty() && vec_other.is_empty() {
            return;
        }
        let mut i = 0;
        while i < emitted_scalar.len() {
            if i + 1 < emitted_scalar.len() {
                let (d0, s0) = emitted_scalar[i];
                let (d1, s1) = emitted_scalar[i + 1];
                self.push_op(enc_abcd(Op::Mov2Vv, d0, s0, d1, s1, 0));
                i += 2;
            } else {
                let (d0, s0) = emitted_scalar[i];
                self.push_op(enc(Op::MovVToV, d0, s0, 0));
                i += 1;
            }
        }
        for (d, src) in scalar_other {
            match src {
                VLoc::Const(c) => self.emit_const_to_v(d, c),
                VLoc::Pin0 => self.push_op(enc(Op::MovP0ToV, d, 0, 0)),
                VLoc::Pin1 => self.push_op(enc(Op::MovP1ToV, d, 0, 0)),
                _ => unreachable!(),
            }
        }
        for (d, s) in emitted_vec {
            self.push_op(enc(Op::VecMov, d, s, 0));
        }
        for (d, vi) in vec_other {
            let off = self.intern_vec_const(vi);
            self.push_op(enc(Op::VecConst, d, 0, 0));
            let p = self.code.len();
            self.code.push(0);
            self.vec_const_patches.push((p, off));
        }
        self.live_acc_i = None;
        self.live_acc_f = None;
        self.acc_only_pending = false;
    }

    /// Emits edge moves followed by a jump to `to`, fusing the final 1-2 scalar moves + jump into one op!
    fn emit_edge_moves_and_jmp(&mut self, edge: &Edge, pending_tick: u32, to: usize) {
        let (emitted_scalar, scalar_other, emitted_vec, vec_other) = self.plan_edge_moves(edge);
        let no_tail = scalar_other.is_empty() && emitted_vec.is_empty() && vec_other.is_empty();

        if no_tail && !emitted_scalar.is_empty() {
            let mut i = 0;
            // Emit all moves except the final 1 or 2 (which fuse with Jmp!).
            while i + 2 < emitted_scalar.len() {
                let (d0, s0) = emitted_scalar[i];
                let (d1, s1) = emitted_scalar[i + 1];
                self.push_op(enc_abcd(Op::Mov2Vv, d0, s0, d1, s1, 0));
                i += 2;
            }
            let rem = emitted_scalar.len() - i;
            if rem == 2 && pending_tick == 0 {
                let (d0, s0) = emitted_scalar[i];
                let (d1, s1) = emitted_scalar[i + 1];
                let at = self.code.len();
                self.push_op(enc_abcd(Op::Mov2VvJmp, d0, s0, d1, s1, 0));
                self.fixups.push(Fixup::Hi16(at, Target::Block(to)));
                self.live_acc_i = None;
                self.live_acc_f = None;
                return;
            }
            if rem == 2 {
                let (d0, s0) = emitted_scalar[i];
                self.push_op(enc(Op::MovVToV, d0, s0, 0));
                i += 1;
            }
            let (d0, s0) = emitted_scalar[i];
            if pending_tick <= 255 {
                let at = self.code.len();
                self.push_op(enc_abcd(Op::MovVToVJmp, d0, s0, pending_tick as u8, 0, 0));
                self.fixups.push(Fixup::Hi16(at, Target::Block(to)));
                self.live_acc_i = None;
                self.live_acc_f = None;
                return;
            }
            self.push_op(enc(Op::MovVToV, d0, s0, 0));
            self.push_op(enc(Op::Tick, 0, 0, pending_tick));
            let at = self.code.len();
            self.push_op(enc(Op::Jmp, 0, 0, 0));
            self.fixups.push(Fixup::Imm32(at, Target::Block(to)));
            self.live_acc_i = None;
            self.live_acc_f = None;
            return;
        }

        // General case: emit moves, then tick + jump.
        self.emit_edge_moves(edge);
        if pending_tick > 0 && pending_tick <= 255 {
            let at = self.code.len();
            self.push_op(enc(Op::JmpTick, pending_tick as u8, 0, 0));
            self.fixups.push(Fixup::Imm32(at, Target::Block(to)));
        } else {
            if pending_tick > 0 {
                self.push_op(enc(Op::Tick, 0, 0, pending_tick));
            }
            let at = self.code.len();
            self.push_op(enc(Op::Jmp, 0, 0, 0));
            self.fixups.push(Fixup::Imm32(at, Target::Block(to)));
        }
    }
}

fn cmp_code(op: Cmp) -> u8 {
    match op {
        Cmp::Eq => 0,
        Cmp::Ne => 1,
        Cmp::SLt => 2,
        Cmp::SLe => 3,
        Cmp::ULt => 4,
        Cmp::ULe => 5,
        Cmp::FEq => 6,
        Cmp::FLt => 7,
        Cmp::FLe => 8,
        Cmp::FUn => 9,
    }
}

fn vbin_code(op: VBin) -> u8 {
    match op {
        VBin::Add => 0,
        VBin::Sub => 1,
        VBin::Mul => 2,
        VBin::MulLowS => 3,
        VBin::MulLowU => 4,
        VBin::MinS => 5,
        VBin::MinU => 6,
        VBin::MaxS => 7,
        VBin::MaxU => 8,
        VBin::Eq => 9,
        VBin::GtS => 10,
        VBin::Shl => 11,
        VBin::ShrU => 12,
        VBin::FAdd => 13,
        VBin::FSub => 14,
        VBin::FMul => 15,
        VBin::FDiv => 16,
        VBin::FMin => 17,
        VBin::FMax => 18,
        VBin::FEq => 19,
        VBin::FLt => 20,
        VBin::FLe => 21,
        VBin::FUn => 22,
    }
}

fn vun_code(op: VUn) -> u8 {
    match op {
        VUn::Abs => 0,
        VUn::WidenS => 1,
        VUn::WidenU => 2,
        VUn::FSqrt => 3,
        VUn::FNearest => 4,
        VUn::FTrunc => 5,
        VUn::FCeil => 6,
        VUn::FFloor => 7,
        VUn::SToF => 8,
        VUn::FToS => 9,
    }
}

fn vshift_code(op: VShift) -> u8 {
    match op {
        VShift::Shl => 0,
        VShift::ShrS => 1,
        VShift::ShrU => 2,
    }
}

/// Public helper for custom superinstruction matchers to encode an 8-byte word.
pub fn encode_custom(op_id: u16, a: u8, b: u8, imm32: u32) -> u64 {
    enc_raw(op_id, a, b, imm32)
}
