//! Memory from the operating system.
//!
//! Linux gives address space and memory in one step, and takes real memory only for the pages somebody touches. Windows
//! wants to be told which pages of a [`Reserved`] shall have memory, and counts them all at once. So whoever takes a lot but
//! uses little needs [`Sparse`].

use std::ops::Range;

/// What may be done with memory.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Rights {
    /// Nothing: every access faults.
    None,
    /// Read and write.
    Write,
    /// That, and run it as code.
    Execute,
}

/// Bytes in a page (16 KiB on iOS and some Android devices, 4 KiB elsewhere; the larger one is right for both of Android's).
#[cfg(any(target_os = "ios", target_os = "android"))]
pub const PAGE: usize = 16384;
/// Bytes in a page.
#[cfg(not(any(target_os = "ios", target_os = "android")))]
pub const PAGE: usize = 4096;
/// The same for a large one.
pub(crate) const LARGE: usize = 2 << 20;

/// Address space. It goes when this is dropped.
#[derive(Debug)]
pub struct Reserved {
    start: *mut u8,
    size: usize,
}

// Who may touch what is up to the owner.
unsafe impl Send for Reserved {}
unsafe impl Sync for Reserved {}

impl Reserved {
    /// Reserves `size` bytes, a multiple of [`PAGE`]. Nothing can be touched yet.
    pub fn new(size: usize) -> Self {
        Self::reserve(0, size).unwrap_or_else(|| panic!("no address space: {}", std::io::Error::last_os_error()))
    }

    /// The same. None if there is not as much address space: [`std::io::Error::last_os_error`] says more.
    pub fn try_new(size: usize) -> Option<Self> {
        Self::reserve(0, size)
    }

    /// The same at this address, a multiple of 64 KiB. None if something is there.
    pub fn at(address: usize, size: usize) -> Option<Self> {
        Self::reserve(address, size)
    }

    /// The same somewhere in this range, as far up as there is room.
    pub fn within(range: Range<usize>, size: usize) -> Option<Self> {
        const STEP: usize = 64 << 20;
        let last = range.end.checked_sub(size)? / LARGE * LARGE;
        let places = (0..=last / STEP).map(|i| last - i * STEP).take_while(|&at| at > 0 && at >= range.start);
        places.take(32).find_map(|at| Self::at(at, size))
    }

    /// The first byte.
    pub fn start(&self) -> *mut u8 {
        self.start
    }

    /// How many bytes there are.
    pub fn size(&self) -> usize {
        self.size
    }

    /// Changes what may be done with some whole pages. They are zero the first time, and keep what is in them from then on.
    pub fn allow(&self, pages: Range<usize>, access: Rights) {
        assert!(pages.start <= pages.end && pages.end <= self.size, "not part of this space");
        assert!(pages.start.is_multiple_of(PAGE) && pages.end.is_multiple_of(PAGE), "not whole pages");
        if !pages.is_empty() {
            let done = unsafe { allow(self.start.add(pages.start), pages.len(), access) };
            assert!(done, "no memory: {}", std::io::Error::last_os_error());
        }
    }

    /// Says that these bytes are used so much that large pages would help. Only a hint: small ones work as well.
    pub(crate) fn prefer_large(&self, bytes: Range<usize>) {
        #[cfg(any(target_os = "linux", target_os = "android"))]
        unsafe {
            libc::madvise(self.start.add(bytes.start).cast(), bytes.len(), libc::MADV_HUGEPAGE);
        }
        // Windows only gives them to users with a special right.
        #[cfg(not(any(target_os = "linux", target_os = "android")))]
        let _ = bytes;
    }
}

#[cfg(unix)]
impl Reserved {
    fn reserve(address: usize, size: usize) -> Option<Self> {
        let mut kind = libc::MAP_PRIVATE | libc::MAP_ANONYMOUS;
        #[cfg(any(target_os = "linux", target_os = "android"))]
        (kind |= libc::MAP_NORESERVE);
        if address != 0 {
            // Without it (the libc crate has no such name for Android) the address is a wish, and what is given is checked below.
            #[cfg(target_os = "linux")]
            (kind |= libc::MAP_FIXED_NOREPLACE);
        }
        // Anywhere: the system only promises its own page (4 KiB on most Android phones), but offsets into the space are
        // counted in PAGE (16 KiB there) and must give whole pages. So ask for one page more and give back the edges.
        let spare = if address == 0 { PAGE } else { 0 };
        let start = unsafe { libc::mmap(address as *mut _, size + spare, libc::PROT_NONE, kind, -1, 0) };
        let mut given = Some(start).filter(|&s| s != libc::MAP_FAILED)?;
        if spare != 0 {
            let at = given as usize;
            let aligned = at.next_multiple_of(PAGE);
            unsafe {
                if aligned > at {
                    libc::munmap(at as *mut _, aligned - at);
                }
                let end = at + size + spare;
                if end > aligned + size {
                    libc::munmap((aligned + size) as *mut _, end - (aligned + size));
                }
            }
            given = aligned as *mut _;
        }
        // Dropped if it is somewhere else.
        let space = Self { start: given.cast(), size };
        (address == 0 || given as usize == address).then_some(space)
    }
}

#[cfg(unix)]
impl Drop for Reserved {
    fn drop(&mut self) {
        unsafe { libc::munmap(self.start.cast(), self.size) };
    }
}

#[cfg(unix)]
unsafe fn allow(at: *mut u8, size: usize, access: Rights) -> bool {
    let access = match access {
        Rights::None => libc::PROT_NONE,
        Rights::Write => libc::PROT_READ | libc::PROT_WRITE,
        #[cfg(target_os = "ios")]
        Rights::Execute => unreachable!("executable memory is disallowed on iOS"),
        #[cfg(not(target_os = "ios"))]
        Rights::Execute => libc::PROT_READ | libc::PROT_WRITE | libc::PROT_EXEC,
    };
    unsafe { libc::mprotect(at.cast(), size, access) == 0 }
}

#[cfg(windows)]
use windows_sys::Win32::System::Memory as memory;

#[cfg(windows)]
impl Reserved {
    fn reserve(address: usize, size: usize) -> Option<Self> {
        let start =
            unsafe { memory::VirtualAlloc(address as *const _, size, memory::MEM_RESERVE, memory::PAGE_NOACCESS) };
        let space = Self { start: start.cast(), size };
        if start.is_null() {
            std::mem::forget(space);
            return None;
        }
        (address == 0 || start as usize == address).then_some(space)
    }
}

#[cfg(windows)]
impl Drop for Reserved {
    fn drop(&mut self) {
        unsafe { memory::VirtualFree(self.start.cast(), 0, memory::MEM_RELEASE) };
    }
}

#[cfg(windows)]
unsafe fn allow(at: *mut u8, size: usize, access: Rights) -> bool {
    let access = match access {
        Rights::None => memory::PAGE_NOACCESS,
        Rights::Write => memory::PAGE_READWRITE,
        Rights::Execute => memory::PAGE_EXECUTE_READWRITE,
    };
    // For pages that have memory already, this only changes what may be done with them.
    unsafe { !memory::VirtualAlloc(at.cast(), size, memory::MEM_COMMIT, access).is_null() }
}

/// Zeroed memory that is only there where somebody has touched it. Any thread may read and write any of it at any time.
#[derive(Debug)]
pub struct Sparse(Reserved);

impl Sparse {
    /// `size` bytes, a multiple of [`PAGE`].
    pub fn new(size: usize) -> Self {
        Self::from(Reserved::new(size))
    }

    /// The same at this address, a multiple of 64 KiB. None if something is there.
    pub fn at(address: usize, size: usize) -> Option<Self> {
        Reserved::at(address, size).map(Self::from)
    }

    /// The same somewhere in this range, if there is room.
    pub fn within(range: Range<usize>, size: usize) -> Option<Self> {
        Reserved::within(range, size).map(Self::from)
    }

    fn from(space: Reserved) -> Self {
        #[cfg(unix)]
        space.allow(0..space.size, Rights::Write);
        #[cfg(windows)]
        touched::add(&space);
        Self(space)
    }

    /// The first byte.
    pub fn start(&self) -> *mut u8 {
        self.0.start
    }

    /// How many bytes there are.
    pub fn size(&self) -> usize {
        self.0.size
    }
}

#[cfg(windows)]
impl Drop for Sparse {
    fn drop(&mut self) {
        touched::remove(&self.0);
    }
}

/// On Windows, touching a page without memory is an access violation. A handler gives it some, and the access goes on.
#[cfg(windows)]
mod touched {
    use super::{Reserved, Rights, allow};
    use std::sync::{Once, RwLock};
    use windows_sys::Win32::Foundation::EXCEPTION_ACCESS_VIOLATION;
    use windows_sys::Win32::System::Diagnostics::Debug::{
        AddVectoredExceptionHandler, EXCEPTION_CONTINUE_EXECUTION, EXCEPTION_CONTINUE_SEARCH, EXCEPTION_POINTERS,
    };

    /// Where the memories start, and their sizes. Nobody touches one while they hold this lock.
    static ALL: RwLock<Vec<(usize, usize)>> = RwLock::new(vec![]);
    /// Bytes that get memory at a time. Neighbors often follow.
    const BLOCK: usize = 64 << 10;

    pub fn add(space: &Reserved) {
        static ONCE: Once = Once::new();
        ONCE.call_once(|| assert!(!unsafe { AddVectoredExceptionHandler(1, Some(handle)) }.is_null()));
        ALL.write().unwrap().push((space.start as usize, space.size));
    }

    pub fn remove(space: &Reserved) {
        ALL.write().unwrap().retain(|a| a.0 != space.start as usize);
    }

    unsafe extern "system" fn handle(what: *mut EXCEPTION_POINTERS) -> i32 {
        let record = unsafe { &*(*what).ExceptionRecord };
        if record.ExceptionCode != EXCEPTION_ACCESS_VIOLATION {
            return EXCEPTION_CONTINUE_SEARCH;
        }
        let at = record.ExceptionInformation[1];
        let there = |&&(start, size): &&(usize, usize)| (start..start + size).contains(&at);
        let Some((start, size)) = ALL.read().ok().and_then(|all| all.iter().find(there).copied()) else {
            return EXCEPTION_CONTINUE_SEARCH;
        };
        let block = (at - start) / BLOCK * BLOCK;
        // Another thread may have done the same just now, which does no harm.
        let done = unsafe { allow((start + block) as *mut u8, BLOCK.min(size - block), Rights::Write) };
        if done { EXCEPTION_CONTINUE_EXECUTION } else { EXCEPTION_CONTINUE_SEARCH }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn spaces() {
        let space = Reserved::new(4 * PAGE);
        space.allow(PAGE..3 * PAGE, Rights::Write);
        let byte = |i: usize| unsafe { &mut *space.start().add(i) };
        assert_eq!((*byte(PAGE), *byte(3 * PAGE - 1)), (0, 0));
        *byte(2 * PAGE) = 7;
        // What is there stays, whatever may be done with it.
        space.allow(2 * PAGE..3 * PAGE, Rights::None);
        space.allow(PAGE..3 * PAGE, Rights::Execute);
        assert_eq!(*byte(2 * PAGE), 7);

        let address = 0x51_0000_0000;
        let there = Reserved::at(address, 16 * PAGE).unwrap();
        assert_eq!(there.start() as usize, address);
        assert!(Reserved::at(address, 16 * PAGE).is_none());
        drop(there);
        assert!(Reserved::at(address, 16 * PAGE).is_some());
    }

    #[test]
    fn sparse_memory() {
        // (One page more than whole blocks.)
        const SIZE: usize = (64 << 30) + PAGE;
        let all: Vec<_> = (0..4).map(|_| Sparse::new(SIZE)).collect();
        std::thread::scope(|s| {
            for thread in 0..8u8 {
                let all = &all;
                s.spawn(move || {
                    for (i, memory) in all.iter().enumerate() {
                        for at in [0, 1 << 20, 5 << 30, SIZE - 64].map(|at| at + usize::from(thread)) {
                            let byte = unsafe { &mut *memory.start().add(at) };
                            assert_eq!(*byte, 0);
                            *byte = thread + i as u8 + 1;
                            assert_eq!(*byte, thread + i as u8 + 1);
                        }
                    }
                });
            }
        });
        drop(all);
    }
}
