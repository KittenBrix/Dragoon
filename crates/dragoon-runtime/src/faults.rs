//! Faults in compiled code.
//!
//! In a guarded memory space (`Space::guarded`), compiled code does not check whether an address is right. If it is not, the
//! processor raises a fault, and the operating system turns that into a signal, or an exception on Windows. Its handler
//! lets the code go on at the access's slow path, as if a check had failed. That takes about a microsecond, so an emulator
//! should compile an access that has done so once with a check of its own.

use crate::os::{Reserved, Rights};
use dragoon_ir::guest::REACH;
use std::sync::{Arc, RwLock};

/// Where compiled code may fault, and where it goes on then. In order, as offsets from the start of its memory.
pub(crate) type Sites = Arc<RwLock<Vec<(u32, u32)>>>;

/// All memories with such places. A handler only gets to know the address that failed.
static ALL: RwLock<Vec<(usize, Sites)>> = RwLock::new(vec![]);

pub(crate) fn add(start: usize, sites: &Sites) {
    ALL.write().unwrap().push((start, sites.clone()));
}

pub(crate) fn remove(start: usize) {
    ALL.write().unwrap().retain(|m| m.0 != start);
}

/// Where compiled code goes on after a fault at this machine address. None if it is not an access that may fault, which
/// means that something else is wrong. For emulators with a handler of their own; all others can use [`catch`].
///
/// It takes locks, which is fine in a handler: compiled code holds none.
pub fn recover(pc: usize) -> Option<usize> {
    ALL.read().ok()?.iter().find_map(|(start, sites)| {
        let (at, sites) = (u32::try_from(pc.checked_sub(*start)?).ok()?, sites.read().ok()?);
        let i = sites.binary_search_by_key(&at, |s| s.0).ok()?;
        Some(start + sites[i].1 as usize)
    })
}

/// Handles faults in compiled code from now on, on all threads. Leaves all other faults to whoever handled them before.
#[cfg(all(windows, target_arch = "x86_64"))]
pub fn catch() {
    use windows_sys::Win32::Foundation::EXCEPTION_ACCESS_VIOLATION;
    use windows_sys::Win32::System::Diagnostics::Debug::{
        AddVectoredExceptionHandler, EXCEPTION_CONTINUE_EXECUTION, EXCEPTION_CONTINUE_SEARCH, EXCEPTION_POINTERS,
    };

    unsafe extern "system" fn handle(what: *mut EXCEPTION_POINTERS) -> i32 {
        let (record, context) = unsafe { (&*(*what).ExceptionRecord, &mut *(*what).ContextRecord) };
        if record.ExceptionCode == EXCEPTION_ACCESS_VIOLATION
            && let Some(to) = recover(context.Rip as usize)
        {
            context.Rip = to as u64;
            return EXCEPTION_CONTINUE_EXECUTION;
        }
        EXCEPTION_CONTINUE_SEARCH
    }

    static ONCE: std::sync::Once = std::sync::Once::new();
    ONCE.call_once(|| assert!(!unsafe { AddVectoredExceptionHandler(1, Some(handle)) }.is_null()));
}

/// Nothing catches faults here, so there is no guarded memory.
#[cfg(not(all(any(windows, target_os = "linux"), target_arch = "x86_64")))]
pub fn catch() {
    unimplemented!("guarded memory needs x86-64 Linux or Windows");
}

/// Handles faults in compiled code from now on, on all threads. Leaves all other faults to whoever handled them before.
#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
pub fn catch() {
    use libc::{c_int, c_void, siginfo_t};
    use std::mem::MaybeUninit;
    use std::sync::OnceLock;

    static BEFORE: OnceLock<libc::sigaction> = OnceLock::new();

    unsafe extern "C" fn handle(signal: c_int, info: *mut siginfo_t, context: *mut c_void) {
        let pc = unsafe { &mut (*context.cast::<libc::ucontext_t>()).uc_mcontext.gregs[libc::REG_RIP as usize] };
        if let Some(to) = recover(*pc as usize) {
            *pc = to as i64;
            return;
        }
        let before = BEFORE.get().unwrap();
        match before.sa_sigaction {
            // Without a handler, the same instruction faults again and ends the process.
            libc::SIG_DFL | libc::SIG_IGN => unsafe { _ = libc::signal(signal, libc::SIG_DFL) },
            f if before.sa_flags & libc::SA_SIGINFO != 0 => unsafe {
                std::mem::transmute::<usize, extern "C" fn(c_int, *mut siginfo_t, *mut c_void)>(f)(
                    signal, info, context,
                )
            },
            f => unsafe { std::mem::transmute::<usize, extern "C" fn(c_int)>(f)(signal) },
        }
    }

    static ONCE: std::sync::Once = std::sync::Once::new();
    ONCE.call_once(|| unsafe {
        let mut before = MaybeUninit::<libc::sigaction>::zeroed();
        // Asks first, so that the old handler is known as soon as the new one can run.
        assert_eq!(libc::sigaction(libc::SIGSEGV, std::ptr::null(), before.as_mut_ptr()), 0);
        BEFORE.set(before.assume_init()).unwrap();
        let mut ours = MaybeUninit::<libc::sigaction>::zeroed().assume_init();
        ours.sa_sigaction = handle as *const () as usize;
        ours.sa_flags = libc::SA_SIGINFO | libc::SA_ONSTACK;
        assert_eq!(libc::sigaction(libc::SIGSEGV, &ours, std::ptr::null_mut()), 0);
    });
}

/// Zeroed memory for a guarded memory space: nothing around it can be touched.
#[derive(Debug)]
pub struct Guarded {
    /// Plain memory starts `offset` bytes in, surrounded by inaccessible guard pages.
    space: Reserved,
    offset: usize,
    /// Fixed address below 2 GiB if placed in low memory (so x86-64 can drop the base register).
    low: Option<i32>,
}

impl Guarded {
    /// Memory of `size` bytes, a multiple of the size of a page. What surrounds it takes address space, but no memory.
    pub fn new(size: usize) -> Self {
        let reach = REACH as usize;
        let space = Reserved::new(2 * reach + size);
        space.allow(reach..reach + size, Rights::Write);
        space.prefer_large(reach..reach + size);
        Self { space, offset: reach, low: None }
    }

    /// Memory of `size` bytes (a nonzero multiple of a page) for a 32-bit guarded space starting at guest address
    /// `check_value`.
    ///
    /// Tries to place plain memory below 2 GiB while reserving the entire positive host range reachable by
    /// `zero_ext(base: u32) + (low - check_value) + offset` (`|offset| < 1 GiB`) as inaccessible guard pages. Falls back
    /// to [`Self::new`] if low address space is unavailable.
    pub fn for_32bit(size: usize, check_value: u32) -> Self {
        assert!(size > 0 && size.is_multiple_of(crate::os::PAGE), "guarded size must be a nonzero multiple of a page");
        if let Some(g) = Self::try_low_32bit(size, check_value) {
            return g;
        }
        Self::new(size)
    }

    fn try_low_32bit(size: usize, check_value: u32) -> Option<Self> {
        if usize::BITS < 64 {
            return None;
        }
        // Linux default `mmap_min_addr` and Windows allocation granularity both forbid mappings below 64 KiB.
        const FLOOR: usize = 0x0001_0000;
        const FAR: i64 = 1 << 30;
        for low in [0x1000_0000usize, 0x2000_0000, 0x0800_0000, 0x4000_0000] {
            let end = low.checked_add(size)?;
            if low <= FLOOR || end > i32::MAX as usize {
                continue;
            }
            let bias = (low as i64) - i64::from(check_value);
            if i32::try_from(bias).is_err() {
                continue;
            }
            // Highest positive host address reachable by `base (<= u32::MAX) + bias + offset (< 1 GiB)`.
            let max_host = i64::from(u32::MAX) + bias + FAR;
            let hi = ((max_host.max(end as i64) as usize) + crate::os::PAGE - 1) & !(crate::os::PAGE - 1);
            if hi <= end {
                continue;
            }
            if let Some(space) = Reserved::at(FLOOR, hi - FLOOR) {
                let offset = low - FLOOR;
                space.allow(offset..offset + size, Rights::Write);
                space.prefer_large(offset..offset + size);
                return Some(Self { space, offset, low: Some(low as i32) });
            }
        }
        None
    }

    /// The first byte of plain memory.
    pub fn start(&self) -> *mut u8 {
        unsafe { self.space.start().add(self.offset) }
    }

    /// The fixed address below 2 GiB, if placed in low memory.
    pub fn low(&self) -> Option<i32> {
        self.low
    }

    /// All of it, with what surrounds the plain memory.
    pub fn space(&self) -> &Reserved {
        &self.space
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn guarded_32bit_places_and_guards() {
        let size = 64 << 20;
        let check_value = 0x8000_0000u32;
        let g = Guarded::for_32bit(size, check_value);
        let start = g.start();
        assert!(!start.is_null() && (start as usize).is_multiple_of(crate::os::PAGE));
        unsafe {
            assert_eq!(*start, 0);
            assert_eq!(*start.add(size - 1), 0);
            *start = 0x5a;
            *start.add(size - 1) = 0xa5;
            assert_eq!(*start, 0x5a);
            assert_eq!(*start.add(size - 1), 0xa5);
        }
        if let Some(low) = g.low() {
            assert!(low > 0);
            assert_eq!(low as usize, start as usize);
            assert!(i32::try_from(i64::from(low) - i64::from(check_value)).is_ok());
            assert_eq!(g.space().start() as usize, 0x0001_0000);
            assert!(g.space().start() as usize + g.space().size() >= (low as usize) + size + (1 << 30));
        }
    }
}
