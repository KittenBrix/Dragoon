//! Compiling regions, and keeping what depends on what.

use crate::{Context, EMPTYING, For, Hook, Inner, Kind, OPEN, ORIGINAL, ORIGINALLY, OWN, PASSING, Replacement, Slot};
use dragoon_ir::guest::Space;
use dragoon_ir::hash::{Map, Parts, Set};
use dragoon_ir::ir::{Cmp, Leave, Pc, Term, Type};
use dragoon_ir::{Around, Builder, Function, Guest, Shape};
use dragoon_runtime::{Arena, Backend, Exit, Layout, Linker, Memory, Region};
use std::cell::RefCell;
use std::collections::BTreeMap;
use std::collections::hash_map::Entry;
use std::ffi::c_void;
use std::fs::File;
use std::io::Write;
use std::ops::Range;
use std::path::PathBuf;
use std::sync::atomic::{AtomicU8, Ordering::*};
use std::sync::{Arc, LazyLock, Mutex, MutexGuard, TryLockError};
use std::time::Instant;

/// log2 of the guest bytes for which there is one list of regions.
const PAGE: u8 = 12;
/// Bytes that must be left in a compiler's memory. No region is larger.
const ROOM: usize = 512 << 10;
/// How often the context may turn out to be wrong at an instruction before that is left to the emulator for good.
const CHANGES: u32 = 4;
/// How often a merged check at an instruction may fail before that access is left unmerged when recompiling.
const CHECK_FAILS: u32 = 2;

/// Pcs that may only be the first of a region, and pcs whose accesses are left unmerged.
#[derive(Default)]
pub(crate) struct Alone {
    pub hooks: Map<u64, Hook>,
    /// Instructions for which the context changes again and again.
    pub restless: Set<u64>,
    /// Instructions whose merged memory check failed repeatedly and should keep their own checks.
    pub unmerged: Set<u64>,
    /// Changes with any of the above.
    pub version: u64,
}

impl Alone {
    fn has(&self, pc: u64) -> bool {
        self.hooks.contains_key(&pc) || self.restless.contains(&pc)
    }
}

/// A compiler, and the memory for what it compiles. One thread at a time has it.
pub(crate) struct Compiler {
    backend: Box<dyn Backend + Send>,
    memory: Memory,
    /// Its memory goes with these regions: see [`Shared::age`].
    age: u64,
}

/// What a region was made from.
#[derive(Default)]
struct Source {
    /// Pieces of guest code, in order: the first pc and the number of instructions.
    pieces: Vec<(u64, u32)>,
    hash: u64,
}

impl Source {
    fn new(mut words: Vec<(u64, u32)>) -> Self {
        words.sort_unstable();
        words.dedup();
        let mut s = Self::default();
        for (pc, word) in words {
            s.hash = mix(s.hash, word);
            match s.pieces.last_mut() {
                Some((first, n)) if *first + u64::from(*n) * 4 == pc => *n += 1,
                _ => s.pieces.push((pc, 1)),
            }
        }
        s
    }

    fn pcs(&self) -> impl Iterator<Item = u64> {
        self.pieces.iter().flat_map(|&(first, n)| (0..u64::from(n)).map(move |i| first + i * 4))
    }

    fn overlaps(&self, first: u64, last: u64) -> bool {
        self.pieces.iter().any(|&(at, n)| at <= last && at + u64::from(n) * 4 > first)
    }

    fn pages(&self) -> Vec<u64> {
        let pages = |&(at, n): &(u64, u32)| at >> PAGE..=(at + u64::from(n) * 4 - 1) >> PAGE;
        let mut all: Vec<_> = self.pieces.iter().flat_map(pages).collect();
        all.dedup();
        all
    }
}

fn mix(hash: u64, word: u32) -> u64 {
    (hash.rotate_left(5) ^ u64::from(word)).wrapping_mul(0x9e37_79b9_7f4a_7c15)
}

/// The function of a [`Hook::Call`], for [`replacement`].
struct Called {
    function: Replacement,
    user: *mut c_void,
    layout: Layout,
}

unsafe impl Send for Called {}
unsafe impl Sync for Called {}

/// What compiled code calls for a [`Hook::Call`].
pub(crate) unsafe extern "C" fn replacement(s: *mut u8, exit: *const Exit, at: u64, _: u64, _: u64, _: u64) -> u64 {
    let (called, exit) = unsafe { (&*(at as *const Called), &*exit) };
    unsafe {
        exit.apply(s, &called.layout);
        let to = (called.function)(called.user, s, exit.pc.expect("a hook has one pc"));
        exit.resume(s, &called.layout);
        to
    }
}

/// A region and what it depends on.
pub(crate) struct Compiled {
    region: Region,
    source: Source,
    context: Option<Context>,
    /// Whether the guest or the emulator wanted it, and not only a region that goes on there.
    asked: bool,
    /// Compiled code has its address.
    _called: Option<Box<Called>>,
}

/// All regions. One thread at a time changes them.
pub(crate) struct Shared {
    arena: Arc<Arena>,
    /// Whether the arena maps executable pages.
    executable: bool,
    /// How often all regions have gone. Those that belong to an earlier time must not come back.
    age: u64,
    regions: Parts<(u64, Kind), Arc<Compiled>>,
    /// The regions with code from each page.
    pages: Map<u64, Vec<Arc<Compiled>>>,
    linker: Linker,
    /// Regions that are out of use. Some thread may still be in them, so they stay until none is in any.
    old: Vec<Arc<Compiled>>,
    /// Where the machine code of each region starts, how many bytes it has, and the region's first pc. Those out of use stay.
    code: BTreeMap<usize, (usize, u64)>,
    /// Memory without room for more.
    full: Vec<Memory>,
    /// How often the context was wrong at an instruction.
    changes: Map<u64, u32>,
    /// How often a merged memory check failed at an instruction.
    check_fails: Map<u64, u32>,
}

impl Shared {
    /// Where there may be something that all code reaches.
    pub(crate) fn before(&self) -> Range<usize> {
        self.arena.before()
    }

    pub(crate) fn new(memory: usize, near: u64, executable: bool) -> Self {
        let arena =
            if executable { Arena::below(near as usize, memory) } else { Arena::below_data(near as usize, memory) };
        Self {
            arena,
            executable,
            age: 0,
            regions: Parts::default(),
            pages: Map::default(),
            linker: Linker::default(),
            old: vec![],
            code: BTreeMap::new(),
            full: vec![],
            changes: Map::default(),
            check_fails: Map::default(),
        }
    }

    pub(crate) fn whose(&self, code: usize) -> Option<u64> {
        let (start, &(bytes, pc)) = self.code.range(..=code).next_back()?;
        (code - start < bytes).then_some(pc)
    }

    /// The regions with code from `first` to `last`, both included.
    fn from(&self, first: u64, last: u64) -> Vec<Arc<Compiled>> {
        let (from, to) = (first >> PAGE, last >> PAGE);
        let lists: Vec<_> = if to - from < self.pages.len() as u64 {
            (from..=to).filter_map(|p| self.pages.get(&p)).collect()
        } else {
            self.pages.iter().filter(|p| (from..=to).contains(p.0)).map(|p| p.1).collect()
        };
        let mut all: Vec<_> = lists.into_iter().flatten().filter(|c| c.source.overlaps(first, last)).cloned().collect();
        all.sort_unstable_by_key(Arc::as_ptr);
        all.dedup_by(|a, b| Arc::ptr_eq(a, b));
        all
    }
}

/// Tells `perf` which guest code a region is, if the environment variable `DRAGOON_PERF` is set. If it names a directory
/// that has a file `<pc>.ir`, the IR of the region for that pc is written there, and its machine code to `<pc>.bin`.
fn perf_map() -> Option<&'static (PathBuf, Mutex<File>)> {
    static TO: LazyLock<Option<(PathBuf, Mutex<File>)>> = LazyLock::new(|| {
        let to = PathBuf::from(std::env::var_os("DRAGOON_PERF")?);
        let map = File::create(format!("/tmp/perf-{}.map", std::process::id())).ok()?;
        Some((to, Mutex::new(map)))
    });
    TO.as_ref()
}

fn name_hook(region: &Region, pc: u64) {
    let Some((_, map)) = perf_map() else { return };
    let (at, bytes) = (region.address, region.cost.bytes);
    _ = writeln!(map.lock().unwrap(), "{at:x} {bytes:x} guest_{pc:08x}");
}

fn name(region: &Region, f: &Function, guest: &Guest) {
    let Some((to, map)) = perf_map() else { return };
    let (at, bytes) = (region.address, region.cost.bytes);
    // Nothing depends on this, so it may fail.
    _ = writeln!(map.lock().unwrap(), "{at:x} {bytes:x} guest_{:08x}", f.entry);
    let ir = to.join(format!("{:08x}.ir", f.entry));
    if ir.exists() {
        let code = unsafe { std::slice::from_raw_parts(at as *const u8, bytes) };
        _ = std::fs::write(ir.with_extension("bin"), code);
        _ = std::fs::write(ir, format!("{at:x}\n{}", f.display(guest)));
    }
}

/// Where the guest goes on after this region, as far as that is known: where it jumps to, what it calls, and where that returns
/// to.
fn onward(f: &Function) -> Vec<(u64, Kind)> {
    let mut to = vec![];
    for block in &f.blocks {
        let Term::Leave(how, snap) = &block.term else { continue };
        let at = &f.snaps[snap.0 as usize];
        match (how, at.pc) {
            (Leave::Call(ORIGINAL), Pc::Const(own)) => to.push((own - OWN, Kind::Original)),
            (Leave::Call(back), pc) => {
                to.push((*back, Kind::Usual));
                if let Pc::Const(pc) = pc {
                    to.push((pc, Kind::Usual));
                }
            }
            (Leave::Jump, Pc::Const(pc)) if at.next.is_none() => to.push((pc, Kind::Usual)),
            _ => {}
        }
    }
    to.extend(f.onward.iter().map(|&pc| (pc, Kind::Usual)));
    to
}

impl Inner {
    /// The region for `pc`, compiled now if there is none. This thread counts as inside compiled code then. None if there is
    /// no code.
    pub(crate) unsafe fn find(&self, slot: &Slot, state: *mut u8, pc: u64, kind: Kind) -> Option<usize> {
        for tries in 0.. {
            {
                let shared = self.shared.lock().unwrap();
                if let Some(code) = shared.regions.at(pc).get(&(pc, kind)).and_then(|c| c.region.at(pc)) {
                    // Only this lock's owner closes the door.
                    let open = self.enter(slot, state);
                    assert!(open);
                    return Some(code);
                }
            }
            let start = Instant::now();
            let context = unsafe { self.decoder.context(state) };
            let Some(onward) = self.build(pc, kind, &[], Some(context), For::Guest(tries)) else { break };
            if !onward.is_empty() && self.config.threads > 0 {
                self.queue().next.push((onward, context));
                self.more.notify_one();
            }
            let mut stats = self.stats.lock().unwrap();
            stats.late += 1;
            stats.late_time += start.elapsed();
        }
        None
    }

    /// Compiles a region. None if there is no code. `wanted` is for [`Around::wanted`].
    ///
    /// Gives the pcs without a region where the guest goes on after this one. A function that is too long for one region
    /// has more of them, and the guest should not have to wait for each when it gets there.
    pub(crate) fn build(
        &self,
        pc: u64,
        kind: Kind,
        wanted: &[u64],
        context: Option<Context>,
        whom: For,
    ) -> Option<Vec<(u64, Kind)>> {
        let start = Instant::now();
        let mut compiler = self.compiler();
        let mut fast_hook: Option<(Region, u64)> = None;
        let built = {
            let alone = self.alone.read().unwrap();
            let hook = alone.hooks.get(&pc).filter(|_| kind != Kind::Original).cloned();
            if let Some(hook) = hook {
                let try_fast = if self.seen.get().is_none() {
                    match &hook {
                        Hook::Call(function, user) => compiler.backend.compile_hook(
                            pc,
                            pc + OWN,
                            *function,
                            *user,
                            None,
                            None,
                            &mut compiler.memory,
                        ),
                        Hook::CallRanges { function, user, reads, writes } => compiler.backend.compile_hook(
                            pc,
                            pc + OWN,
                            *function,
                            *user,
                            reads.as_deref(),
                            writes.as_deref(),
                            &mut compiler.memory,
                        ),
                        Hook::Stop(_) => None,
                    }
                } else {
                    None
                };
                if let Some(region) = try_fast {
                    fast_hook = Some((region, alone.version));
                    None
                } else {
                    let (function, called) = self.hooked(pc, hook);
                    Some((function, Source::default(), None, called, alone.version))
                }
            } else {
                let context = context.filter(|_| !alone.restless.contains(&pc));
                let words = RefCell::new(vec![]);
                let fetch = |at| {
                    if at != pc && (alone.has(at) || self.table.get(at).is_none()) {
                        return None;
                    }
                    let word = self.fetch(at)?;
                    words.borrow_mut().push((at, word));
                    Some(word)
                };
                if self.table.get(pc).is_none() || fetch(pc).is_none() {
                    drop(alone);
                    self.compilers.lock().unwrap().push(compiler);
                    return None;
                }
                let around = Around { taken: &|at| self.table.get(at).is_some_and(|code| code != 0), wanted };
                let one = Shape { size: 1, follow: false, entries: false, ..self.config.shape };
                let quarters = match whom {
                    // Other threads compile the rest of a function while the guest runs its beginning. And if a region is out
                    // of date again and again before it is ready, one that takes less time has a better chance.
                    For::Guest(tries) => tries.saturating_sub(1) + u32::from(self.config.threads > 0),
                    For::Emulator | For::Region => 0,
                };
                let size = (self.config.shape.size >> (2 * quarters).min(16)).max(1);
                let join_entries = self.config.shape.join_entries
                    && (self.config.layout.counts || self.setup.guest.spaces.iter().all(Space::flat));
                let shape =
                    if kind == Kind::Original { one } else { Shape { size, join_entries, ..self.config.shape } };
                let mut f = self.decoder.lift(&self.setup.guest, &fetch, &around, context.as_ref(), pc, shape);
                if !self.config.layout.counts {
                    dragoon_ir::polls::uncount(&mut f, self.config.layout.limit().is_some());
                }
                self.check(&f);
                if kind == Kind::Usual {
                    let merges = |s: &Space| s.piece().is_some() || s.open() && (!s.flat() || s.dirty.is_some());
                    if self.setup.guest.spaces.iter().any(merges) {
                        dragoon_ir::checks::merge(&self.setup.guest, &mut f, &|at| alone.unmerged.contains(&at));
                        if self.config.isolated {
                            if self.setup.guest.spaces.iter().any(|s| s.guarded) {
                                dragoon_ir::forward::forward_guarded(&self.setup.guest, &mut f);
                            } else {
                                dragoon_ir::forward::forward(&self.setup.guest, &mut f);
                            }
                        }
                    }
                    if let Some(least) = self.config.polls.filter(|_| self.config.layout.counts) {
                        dragoon_ir::polls::merge(&mut f, least);
                    }
                    self.check(&f);
                }
                Some((f, Source::new(words.into_inner()), context, None, alone.version))
            }
        };
        if let Some((region, version)) = fast_hook {
            assert!(region.cost.bytes < ROOM, "a region with {} bytes of code", region.cost.bytes);
            let took = start.elapsed();
            let (code, tables) = (region.cost.bytes, region.cost.tables);
            let new = Compiled {
                region,
                source: Source::default(),
                context: None,
                asked: whom != For::Region,
                _called: None,
            };
            name_hook(&new.region, pc);
            let good = self.install(pc, kind, new, compiler.age, version);
            self.compilers.lock().unwrap().push(compiler);

            let mut stats = self.stats.lock().unwrap();
            stats.regions += 1;
            stats.code += code as u64;
            stats.tables += tables as u64;
            stats.wasted += u64::from(!good);
            stats.time += took;
            stats.longest = stats.longest.max(took);
            drop(stats);

            let mut onward = if self.setup.layout.patch { vec![(pc, Kind::Original)] } else { vec![] };
            onward.retain(|&(pc, kind)| self.lacks(pc, kind));
            if !good || onward.is_empty() || !self.spare(&self.shared.lock().unwrap()) {
                onward.clear();
            }
            return Some(onward);
        }
        let (mut function, source, context, called, version) = built.expect("built");
        if let Some(seen) = self.seen.get() {
            function.note(|spot| seen.missing(spot));
        }
        let region = compiler.backend.compile(&function, &mut compiler.memory);
        assert!(region.cost.bytes < ROOM, "a region with {} bytes of code", region.cost.bytes);
        let took = start.elapsed();
        let (code, tables, instructions) = (region.cost.bytes, region.cost.tables, source.pcs().count());
        let new = Compiled { region, source, context, asked: whom != For::Region, _called: called };
        name(&new.region, &function, &self.setup.guest);
        let good = self.install(pc, kind, new, compiler.age, version);
        self.compilers.lock().unwrap().push(compiler);

        let mut stats = self.stats.lock().unwrap();
        stats.regions += 1;
        stats.instructions += instructions as u64;
        stats.code += code as u64;
        stats.tables += tables as u64;
        stats.wasted += u64::from(!good);
        stats.time += took;
        stats.longest = stats.longest.max(took);
        drop(stats);

        let mut onward = onward(&function);
        onward.retain(|&(pc, kind)| self.lacks(pc, kind));
        if !good || onward.is_empty() || !self.spare(&self.shared.lock().unwrap()) {
            onward.clear();
        }
        Some(onward)
    }

    /// Whether there is memory for what might be needed. It must not take the place of what is.
    fn spare(&self, shared: &Shared) -> bool {
        shared.arena.left() >= self.config.memory / 2
    }

    /// Whether there could be such a region and is none.
    pub(crate) fn lacks(&self, pc: u64, kind: Kind) -> bool {
        match kind {
            Kind::Usual => self.table.get(pc) == Some(0),
            _ => !self.shared.lock().unwrap().regions.at(pc).contains_key(&(pc, kind)),
        }
    }

    fn check(&self, f: &Function) {
        if cfg!(debug_assertions) {
            let guest = &self.setup.guest;
            dragoon_ir::verify::verify(guest, f).unwrap_or_else(|e| panic!("{e}\n{}", f.display(guest)));
        }
    }

    fn fetch(&self, pc: u64) -> Option<u32> {
        let ((fetch, user), mut word) = (self.config.fetch, 0);
        unsafe { fetch(user, pc, &mut word) }.then_some(word)
    }

    /// A region that has a hook instead of guest code.
    fn hooked(&self, pc: u64, hook: Hook) -> (Function, Option<Box<Called>>) {
        let mut b = Builder::new(&self.setup.guest, pc);
        b.at(pc);
        let (function, user) = match hook {
            Hook::Stop(reason) => {
                b.leave(Leave::Stop(reason));
                return (b.finish(), None);
            }
            Hook::Call(function, user) | Hook::CallRanges { function, user, .. } => (function, user),
        };
        let called = Box::new(Called { function, user, layout: self.setup.layout.clone() });
        let at = b.iconst(Type::I64, &raw const *called as u64);
        let to = b.call(self.replace, &[at]).unwrap();
        let original = b.iconst(Type::I64, ORIGINAL);
        let stay = b.cmp(Cmp::Eq, to, original);
        let (yes, no) = (b.block(), b.block());
        b.branch(stay, yes, no);
        b.switch(yes);
        if self.setup.layout.patch {
            b.at(pc + OWN);
            b.leave(Leave::Call(ORIGINAL));
        } else {
            b.leave(Leave::Stop(ORIGINALLY));
        }
        b.switch(no);
        b.poll_at(to);
        b.leave_to(Leave::Return, to);
        (b.finish(), Some(called))
    }

    /// A compiler with enough memory.
    fn compiler(&self) -> Compiler {
        let mut spare = self.compilers.lock().unwrap().pop();
        loop {
            let mut shared = self.shared.lock().unwrap();
            if let Some(c) = spare.take_if(|c| c.age == shared.age && c.memory.left() >= ROOM) {
                return c;
            }
            let piece = (self.config.memory / 32).clamp(1 << 20, 8 << 20).next_multiple_of(32);
            let Some(mut memory) = shared.arena.take(piece) else {
                let age = shared.age;
                drop(shared);
                self.flush(Some(age));
                continue;
            };
            let mut backend = match spare.take() {
                Some(c) => {
                    if c.age == shared.age {
                        shared.full.push(c.memory);
                    }
                    c.backend
                }
                None => self.fresh.lock().unwrap().pop().unwrap_or_else(|| {
                    let mut b = (self.config.backend)(self.setup.clone());
                    b.set_link_epoch(self.link_epoch.clone());
                    b
                }),
            };
            self.entry.store(backend.entry(&mut memory).0 as usize, Release);
            return Compiler { backend, memory, age: shared.age };
        }
    }

    /// Makes a new region known, unless it is of no use any more.
    fn install(&self, pc: u64, kind: Kind, new: Compiled, age: u64, version: u64) -> bool {
        let shared = &mut *self.shared.lock().unwrap();
        // Everything it was made from has to be as it was. Whoever changes any of that from now on finds the region here.
        let same = shared.age == age
            && self.alone.read().unwrap().version == version
            && self.hash(&new.source) == Some(new.source.hash);
        if !same || shared.regions.at(pc).contains_key(&(pc, kind)) {
            return false;
        }
        let new = Arc::new(new);
        shared.code.insert(new.region.address, (new.region.cost.bytes, new.region.entries[0].0));
        unsafe { shared.linker.add(&new.region) };
        for page in new.source.pages() {
            shared.pages.entry(page).or_default().push(new.clone());
        }
        for &(pc, code) in &new.region.entries {
            if let Entry::Vacant(place) = shared.regions.at_mut(pc).entry((pc, kind)) {
                place.insert(new.clone());
                self.known(&mut shared.linker, pc, kind, Some(code));
            }
        }
        true
    }

    /// Lets other regions go to this one from now on, or no more.
    fn known(&self, linker: &mut Linker, pc: u64, kind: Kind, code: Option<usize>) {
        let to = match kind {
            Kind::Usual => pc,
            Kind::Original => pc + OWN,
            Kind::Careful => return,
        };
        if kind == Kind::Usual {
            let prev = self.table.get(pc);
            self.table.set(pc, code.unwrap_or(0));
            if prev.is_some_and(|p| p != 0) {
                self.link_epoch.fetch_add(1, std::sync::atomic::Ordering::Release);
            }
        }
        unsafe { linker.link(to, code) };
    }

    /// The hash of what a region's code is now.
    fn hash(&self, source: &Source) -> Option<u64> {
        source.pcs().try_fold(0, |hash, pc| Some(mix(hash, self.fetch(pc)?)))
    }

    /// Makes sure that nobody goes to these regions any more.
    fn remove(&self, shared: &mut Shared, gone: Vec<Arc<Compiled>>) {
        if !gone.is_empty() && self.setup.layout.limit().is_some() {
            // Calls that these have made come back to them, until their thread leaves compiled code.
            self.closed.store(PASSING, SeqCst);
            for slot in self.slots.lock().unwrap().iter() {
                let state = slot.inside.load(SeqCst);
                if !state.is_null() {
                    // As in `flush`: its thread waits for this one's lock before it does anything else.
                    unsafe { self.stop(state) };
                }
            }
            self.closed.store(OPEN, SeqCst);
        }
        for gone in gone {
            for &(pc, _) in &gone.region.entries {
                for kind in [Kind::Usual, Kind::Careful, Kind::Original] {
                    let Entry::Occupied(place) = shared.regions.at_mut(pc).entry((pc, kind)) else { continue };
                    if Arc::ptr_eq(place.get(), &gone) {
                        place.remove();
                        self.known(&mut shared.linker, pc, kind, None);
                    }
                }
            }
            unsafe { gone.region.retire() };
            for page in gone.source.pages() {
                if let Entry::Occupied(mut list) = shared.pages.entry(page) {
                    list.get_mut().retain(|c| !Arc::ptr_eq(c, &gone));
                    if list.get().is_empty() {
                        list.remove();
                    }
                }
            }
            shared.old.push(gone);
        }
    }

    /// The regions, for a thread that wants to drop some. A replacement may want that, too. If all of them are about to go,
    /// that thread must not wait here, because someone is waiting for it. It gets nothing, but leaves compiled code as soon as
    /// the replacement is done.
    fn regions(&self) -> Option<MutexGuard<'_, Shared>> {
        let state = self.slot().inside.load(Relaxed);
        if state.is_null() {
            return Some(self.shared.lock().unwrap());
        }
        loop {
            match self.shared.try_lock() {
                Ok(shared) => return Some(shared),
                Err(TryLockError::WouldBlock) if self.closed.load(SeqCst) == EMPTYING => {
                    unsafe { self.stop(state) };
                    return None;
                }
                Err(TryLockError::WouldBlock) => std::thread::yield_now(),
                Err(e) => panic!("{e}"),
            }
        }
    }

    unsafe fn stop(&self, state: *mut u8) {
        unsafe { AtomicU8::from_ptr(state.offset(self.stop as isize)) }.store(1, Relaxed);
    }

    /// Drops the regions with code from this range, or only those whose code is not the same any more.
    pub(crate) fn invalidate(&self, start: u64, bytes: u64, compare: bool) -> usize {
        let Some(last) = bytes.checked_sub(1).map(|n| start.saturating_add(n)) else { return 0 };
        let Some(mut shared) = self.regions() else { return 0 };
        let mut gone = shared.from(start, last);
        if compare {
            gone.retain(|c| self.hash(&c.source) != Some(c.source.hash));
        }
        let n = gone.len();
        self.remove(&mut shared, gone);
        self.stats.lock().unwrap().changed += n as u64;
        n
    }

    /// The pcs that the regions of the guest's code were asked for, without their other entries.
    pub(crate) fn begins(&self) -> Vec<u64> {
        let shared = self.shared.lock().unwrap();
        let first =
            |((pc, kind), c): &(&(u64, Kind), &Arc<Compiled>)| *kind == Kind::Usual && c.region.entries[0].0 == *pc;
        let known = |c: &Compiled| c.asked && !c.source.pieces.is_empty();
        shared.regions.iter().filter(first).filter(|(_, c)| known(c)).map(|(at, _)| at.0).collect()
    }

    pub(crate) fn hook(&self, pc: u64, hook: Option<Hook>) {
        let mut shared = self.regions();
        {
            let mut alone = self.alone.write().unwrap();
            alone.version += 1;
            match hook {
                Some(hook) => alone.hooks.insert(pc, hook),
                None => alone.hooks.remove(&pc),
            };
        }
        if let Some(shared) = &mut shared {
            // Those with the guest's code there, and the one for the hook before.
            let mut gone = shared.from(pc, pc);
            gone.extend(shared.regions.at(pc).get(&(pc, Kind::Usual)).filter(|c| c.source.pieces.is_empty()).cloned());
            // The code is still the same, so the guest will need them again.
            let mut again = vec![(pc, Kind::Usual)];
            for c in &gone {
                let all = c.region.entries.iter().flat_map(|e| [(e.0, Kind::Usual), (e.0, Kind::Original)]);
                again.extend(all.filter(|at| shared.regions.at(at.0).get(at).is_some_and(|r| Arc::ptr_eq(r, c))));
            }
            let context = gone.iter().find_map(|c| c.context);
            let any = !gone.is_empty();
            self.remove(shared, gone);
            if any && self.config.threads > 0 && self.spare(shared) {
                self.queue().next.push((again, context.unwrap_or_default()));
                self.more.notify_all();
            }
        }
    }

    /// Drops the regions with the instruction at `pc` that were compiled for another context. False if there are none.
    pub(crate) fn outdated(&self, pc: u64, context: &Context) -> bool {
        let shared = &mut *self.shared.lock().unwrap();
        let mut gone = shared.from(pc, pc);
        gone.retain(|c| c.context.is_some_and(|c| c != *context));
        if gone.is_empty() {
            return false;
        }
        let changes = shared.changes.entry(pc).or_default();
        *changes += 1;
        if *changes == CHANGES {
            let mut alone = self.alone.write().unwrap();
            alone.version += 1;
            alone.restless.insert(pc);
            gone = shared.from(pc, pc);
        }
        self.stats.lock().unwrap().context += gone.len() as u64;
        self.remove(shared, gone);
        true
    }

    /// Records a merged memory check failure at `pc`. Once it happens [`CHECK_FAILS`] times, marks `pc` unmerged and drops
    /// regions containing it so future executions run compiled code without leaving on that check.
    pub(crate) fn check_failed(&self, pc: u64) {
        let shared = &mut *self.shared.lock().unwrap();
        let fails = shared.check_fails.entry(pc).or_default();
        if *fails >= CHECK_FAILS {
            return;
        }
        *fails += 1;
        if *fails == CHECK_FAILS {
            {
                let mut alone = self.alone.write().unwrap();
                alone.version += 1;
                alone.unmerged.insert(pc);
            }
            let gone = shared.from(pc, pc);
            self.remove(shared, gone);
        }
    }

    /// Records a guarded memory fault at `pc`. Immediately marks `pc` unmerged and drops regions containing it so future
    /// executions use a software check (and any quick store/pipe path) instead of taking repeated page faults.
    pub(crate) fn faulted(&self, pc: u64) {
        let shared = &mut *self.shared.lock().unwrap();
        let inserted = {
            let mut alone = self.alone.write().unwrap();
            let inserted = alone.unmerged.insert(pc);
            if inserted {
                alone.version += 1;
            }
            inserted
        };
        if inserted {
            let gone = shared.from(pc, pc);
            self.remove(shared, gone);
        }
    }

    /// Drops all regions and their memory, if they are still those of this age.
    pub(crate) fn flush(&self, age: Option<u64>) {
        let shared = &mut *self.shared.lock().unwrap();
        if age.is_some_and(|age| age != shared.age) {
            return;
        }
        self.closed.store(EMPTYING, SeqCst);
        for slot in self.slots.lock().unwrap().iter() {
            loop {
                let state = slot.inside.load(SeqCst);
                if state.is_null() {
                    break;
                }
                // Its thread cannot go on without this lock, so the state is still there.
                unsafe { self.stop(state) };
                std::thread::yield_now();
            }
        }
        shared.regions.iter().for_each(|((pc, _), _)| self.table.set(*pc, 0));
        self.link_epoch.fetch_add(1, std::sync::atomic::Ordering::Release);
        let changes = std::mem::take(&mut shared.changes);
        let check_fails = std::mem::take(&mut shared.check_fails);
        let executable = shared.executable;
        *shared = Shared {
            age: shared.age + 1,
            changes,
            check_fails,
            ..Shared::new(self.config.memory, self.table.links().start, executable)
        };
        self.compilers.lock().unwrap().clear();
        self.stats.lock().unwrap().flushes += 1;
        self.closed.store(OPEN, SeqCst);
    }
}
