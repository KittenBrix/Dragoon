//! Builds the C threaded interpreter runtime with Clang (`musttail` + `preserve_none`).

use std::env;
use std::path::{Path, PathBuf};
use std::process::Command;

fn main() {
    let manifest_dir = PathBuf::from(env::var("CARGO_MANIFEST_DIR").unwrap());
    let out_dir = PathBuf::from(env::var("OUT_DIR").unwrap());
    let target_arch = env::var("CARGO_CFG_TARGET_ARCH").unwrap_or_default();
    let target_os = env::var("CARGO_CFG_TARGET_OS").unwrap_or_default();

    let c_dir = manifest_dir.join("c");
    let inc_dir = manifest_dir.join("include");
    for file in ["c/interp.c", "c/cold.c", "c/ops.h", "c/fused.h", "include/dragoon_interp.h"] {
        println!("cargo:rerun-if-changed={}", manifest_dir.join(file).display());
    }
    println!("cargo:rerun-if-env-changed=DRAGOON_CC");
    println!("cargo:rerun-if-env-changed=CC");
    println!("cargo:rerun-if-env-changed=DRAGOON_INTERP_PROFILE");

    let cc = env::var("DRAGOON_CC")
        .or_else(|_| env::var("CC"))
        .ok()
        .filter(|c| c.contains("clang"))
        .unwrap_or_else(|| "clang".to_owned());

    let mut flags: Vec<String> = vec![
        "-O3".into(),
        "-std=c11".into(),
        "-Wall".into(),
        "-Wextra".into(),
        "-Wno-unused-parameter".into(),
        "-fno-math-errno".into(),
        "-fno-trapping-math".into(),
        "-fno-strict-aliasing".into(),
        "-I".into(),
        inc_dir.display().to_string(),
        "-I".into(),
        c_dir.display().to_string(),
    ];

    if target_arch == "x86_64" {
        flags.push("-march=x86-64-v3".into());
        flags.push("-fPIC".into());
    } else if target_arch == "aarch64" {
        flags.push("-fPIC".into());
    }

    if let Ok(target) = env::var("TARGET") {
        // Only pass --target when cross-compiling (host != target).
        if env::var("HOST").ok().as_deref() != Some(target.as_str()) {
            flags.push(format!("--target={target}"));
        }
    }
    if env::var("DRAGOON_INTERP_PROFILE").is_ok() {
        flags.push("-DDRAGOON_INTERP_PROFILE=1".into());
    }
    if target_os == "windows" {
        flags.push("-D_CRT_SECURE_NO_WARNINGS".into());
    }

    let obj_interp = out_dir.join("interp.o");
    let obj_cold = out_dir.join("cold.o");
    compile(&cc, &flags, &c_dir.join("interp.c"), &obj_interp);
    compile(&cc, &flags, &c_dir.join("cold.c"), &obj_cold);

    let lib = out_dir.join("libdragoon_interp_c.a");
    let ar = env::var("AR").unwrap_or_else(|_| "ar".to_owned());
    let status = Command::new(&ar)
        .args(["crs"])
        .arg(&lib)
        .arg(&obj_interp)
        .arg(&obj_cold)
        .status()
        .unwrap_or_else(|e| panic!("failed to run {ar}: {e}"));
    assert!(status.success(), "{ar} failed building {}", lib.display());

    println!("cargo:rustc-link-search=native={}", out_dir.display());
    println!("cargo:rustc-link-lib=static=dragoon_interp_c");
}

fn compile(cc: &str, flags: &[String], src: &Path, obj: &Path) {
    let status = Command::new(cc)
        .args(flags)
        .arg("-c")
        .arg(src)
        .arg("-o")
        .arg(obj)
        .status()
        .unwrap_or_else(|e| panic!("failed to run {cc} on {}: {e}", src.display()));
    assert!(status.success(), "{cc} failed compiling {}", src.display());
}
