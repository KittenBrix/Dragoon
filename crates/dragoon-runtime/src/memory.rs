use crate::faults::{self, Sites};
use crate::os::{LARGE, PAGE, Reserved, Rights};
use std::ops::Range;
use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering::Relaxed};

/// Memory for all threads that compile. Each takes pieces of it, so that they do not wait for each other.
///
/// Executable arenas are writable and executable at once; data arenas (for bytecode interpreters) are read-write only
/// and never allocate executable memory.
#[derive(Debug)]
pub struct Arena {
    space: Reserved,
    /// Where the first huge page is in there.
    first: usize,
    size: usize,
    /// Whether pages in this arena may be executed as machine code.
    executable: bool,
    /// Bytes that belong to pieces.
    taken: AtomicUsize,
}

/// A piece of an [`Arena`]. Code is only ever added. The arena goes when all pieces have.
#[derive(Debug)]
pub struct Memory {
    arena: Arc<Arena>,
    start: *mut u8,
    size: usize,
    used: usize,
    /// Where the code may fault.
    sites: Sites,
}

unsafe impl Send for Memory {}

/// How far 32-bit distances go.
const REACH: usize = 2 << 30;

impl Arena {
    /// Reserves `size` bytes, less than 2 GiB because regions jump to each other with 32-bit distances.
    pub fn new(size: usize) -> Arc<Self> {
        Self::from(Reserved::new(Self::whole(size)), size, true)
    }

    /// Reserves `size` bytes of read-write data memory (never executable), for backends that do not emit machine code.
    pub fn new_data(size: usize) -> Arc<Self> {
        Self::from(Reserved::new(Self::whole(size)), size, false)
    }

    /// The same, but if there is room not far below this address, so that code reaches what is there with 32-bit distances.
    pub fn below(end: usize, size: usize) -> Arc<Self> {
        match Reserved::within(end.saturating_sub(REACH)..end, Self::whole(size)) {
            Some(space) => Self::from(space, size, true),
            None => Self::new(size),
        }
    }

    /// Like [`Self::below`], for read-write data memory that is never executable.
    pub fn below_data(end: usize, size: usize) -> Arc<Self> {
        match Reserved::within(end.saturating_sub(REACH)..end, Self::whole(size)) {
            Some(space) => Self::from(space, size, false),
            None => Self::new_data(size),
        }
    }

    fn whole(size: usize) -> usize {
        assert!(size < REACH, "too much executable memory");
        size.next_multiple_of(PAGE) + LARGE
    }

    fn from(space: Reserved, size: usize, executable: bool) -> Arc<Self> {
        let whole = size.next_multiple_of(PAGE);
        // Game code is spread over several megabytes, more than the processor knows small pages for.
        let first = space.start().align_offset(LARGE);
        if cfg!(unix) {
            let rights = if executable { Rights::Execute } else { Rights::Write };
            space.allow(first..first + whole, rights);
        }
        space.prefer_large(first..first + whole);
        Arc::new(Self { space, first, size, executable, taken: AtomicUsize::new(0) })
    }

    /// Whether this arena maps executable pages.
    pub fn is_executable(&self) -> bool {
        self.executable
    }

    /// The addresses before it that all of its code reaches with 32-bit distances.
    pub fn before(&self) -> Range<usize> {
        let start = self.space.start() as usize;
        (start + self.space.size()).saturating_sub(REACH)..start
    }

    /// Bytes that no piece has yet.
    pub fn left(&self) -> usize {
        self.size - self.taken.load(Relaxed)
    }

    /// Takes a piece of `size` bytes, a multiple of 32, if there is as much left.
    pub fn take(self: &Arc<Self>, size: usize) -> Option<Memory> {
        assert_eq!(size % 32, 0);
        let more = |taken: usize| taken.checked_add(size).filter(|&t| t <= self.size);
        let at = self.taken.try_update(Relaxed, Relaxed, more).ok()?;
        if cfg!(windows) {
            // Memory only for what is in use: Windows counts all that could be touched.
            let pages = at / PAGE * PAGE..(at + size).next_multiple_of(PAGE);
            let rights = if self.executable { Rights::Execute } else { Rights::Write };
            self.space.allow(self.first + pages.start..self.first + pages.end, rights);
        }
        let start = unsafe { self.space.start().add(self.first + at) };
        let sites = Sites::default();
        faults::add(start as usize, &sites);
        Some(Memory { arena: self.clone(), start, size, used: 0, sites })
    }
}

impl Memory {
    /// Reserves `size` bytes for one thread.
    pub fn new(size: usize) -> Self {
        Arena::new(size).take(size).unwrap()
    }

    /// Reserves `size` bytes of read-write data memory (never executable) for one thread.
    pub fn new_data(size: usize) -> Self {
        Arena::new_data(size).take(size).unwrap()
    }

    /// The arena this is from.
    pub fn arena(&self) -> &Arc<Arena> {
        &self.arena
    }

    /// Bytes left.
    pub fn left(&self) -> usize {
        self.size - self.used
    }

    /// Notes where the code just added may fault, and where it goes on then: pairs of addresses in that code, in order.
    pub fn faults(&mut self, pairs: impl Iterator<Item = (usize, usize)>) {
        let from_start = |at: usize| u32::try_from(at - self.start as usize).expect("too much code");
        self.sites.write().unwrap().extend(pairs.map(|(at, to)| (from_start(at), from_start(to))));
    }

    /// Where the next [`Self::add`] will put its code.
    pub fn next(&self) -> usize {
        self.start as usize + self.used
    }

    /// Copies `code` in and gives its address. For code from elsewhere, or to move what follows.
    pub fn add(&mut self, code: &[u8]) -> *const u8 {
        assert!(self.used + code.len() <= self.size, "out of code memory");
        let at = unsafe { self.start.add(self.used) };
        unsafe { at.copy_from_nonoverlapping(code.as_ptr(), code.len()) };
        self.used = (self.used + code.len()).next_multiple_of(32);
        at
    }

    /// Bytes in use.
    pub fn used(&self) -> usize {
        self.used
    }
}

impl Drop for Memory {
    fn drop(&mut self) {
        faults::remove(self.start as usize);
    }
}
