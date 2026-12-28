//! With too little address space for the table of all code, an interpreter gives NULL, and one for less code still works.
//! (On its own, as it takes nearly all address space of the process.)
#![cfg(all(unix, target_pointer_width = "64"))]
#![allow(unsafe_code)]

use dragoon_capi::*;
use dragoon_runtime::Exit;
use dragoon_runtime::os::Reserved;
use std::ffi::c_void;
use std::ptr::null;

unsafe extern "C" fn fetch(_: *mut c_void, _: u64, _: *mut u32) -> bool {
    false
}

unsafe extern "C" fn estimate(_: *mut u8, _: *const Exit, x: u64, _: u64, _: u64, _: u64) -> u64 {
    x
}

#[test]
fn too_little_address_space_gives_null() {
    let layout = Offsets { cycles: 0, deadline: 8, pc: 16, next: 24, stop: 39, table: 40, memory: 48, calls: 0 };
    let options = Options {
        layout,
        user: std::ptr::null_mut(),
        fetch,
        memory: 32 << 20,
        threads: 0,
        margin: false,
        uncounted: false,
        begin: None,
        isolated: true,
        liveness: 0,
    };
    let registers =
        Registers { gpr: 64, fpr: 192, cr: 704, lr: 736, ctr: 740, ca: 744, gqr: 748, reserve: 780, reserved: 784 };
    let new = |link_start, link_count| {
        let extra = InterpOptions { fast_window: null(), chains: null(), chain_count: 0, link_start, link_count };
        unsafe { dragoon_ppc_interp_memory_new_ex(&options, &registers, &[estimate; 2], null(), &extra) }
    };

    // 4 GiB stay free, half of what the whole table takes.
    let kept = Reserved::new(4 << 30);
    let mut taken = vec![];
    for shift in (31..47).rev() {
        while let Some(space) = Reserved::try_new(1 << shift) {
            taken.push(space);
        }
    }
    drop(kept);
    let (all, some) = (new(0, 0), new(0x8000_0000, 1 << 27));
    drop(taken);
    assert!(all.is_null());
    assert!(!some.is_null());
    unsafe { dragoon_free(some) };
    let all = new(0, 0);
    assert!(!all.is_null());
    unsafe { dragoon_free(all) };
}
