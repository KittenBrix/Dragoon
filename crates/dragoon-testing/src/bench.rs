//! Compares ways of compiling the same guest code. See `docs/registers.md`.

#![allow(unsafe_code)]

use crate::{How, Linking, Mode, Totals};
use dragoon_ir::polls::LEAST;
use dragoon_ir::{Live, Shape};
use std::path::Path;
use std::process::Command;

/// Something to run: a state to start from, which ends by itself.
pub trait Program {
    /// How many guest instructions it runs.
    fn count(&self) -> u64;
    /// Gets ready to run it, with the machine code moved on by `shift` bytes.
    fn prepare(&self, mode: &Mode, shift: usize) -> Box<dyn Run + '_>;
}

/// A program and its compiled code.
pub trait Run {
    /// Goes back to the start, but keeps the compiled code.
    fn reset(&mut self);
    /// Runs it, and compiles what is missing.
    fn run(&mut self);
    /// Panics if the end is not the right one.
    fn check(&self, what: &dyn std::fmt::Display);
    /// What everything took so far.
    fn totals(&self) -> Totals;
}

/// Where code and data land changes the speed of the same code by up to 80%, so every mode is compiled again this many
/// times, each time somewhere else.
fn layouts() -> usize {
    std::env::var("LAYOUTS").map_or(32, |n| n.parse().unwrap())
}

fn sh(program: &str, args: &[&str]) -> String {
    let out = Command::new(program).args(args).output().unwrap_or_else(|e| panic!("{program}: {e}"));
    assert!(out.status.success(), "{program}: {}", String::from_utf8_lossy(&out.stderr));
    String::from_utf8(out.stdout).unwrap()
}

/// The kernels, small C programs that begin at 0x80010000 with a table of their addresses. The last ones need floating
/// point, and `-DFLOATS`.
pub const KERNELS: [&str; 11] =
    ["crc", "copy", "lz", "sort", "matrix", "list", "display", "script", "skin", "bounce", "mix"];

/// Builds the kernels for a guest, with these flags for Clang. Gives the bytes, and the address where their code ends.
pub fn build(guest: &str, flags: &str) -> (Vec<u8>, u32) {
    let here = Path::new(env!("CARGO_MANIFEST_DIR"));
    let out = here.join("../../build/kernels");
    std::fs::create_dir_all(&out).unwrap();
    let path = |dir: &Path, name: &str| dir.join(name).to_str().unwrap().to_owned();
    let [c, script] = ["kernels.c", "link.ld"].map(|name| path(&here.join("kernels"), name));
    let [object, elf, bin] = ["o", "elf", "bin"].map(|kind| path(&out, &format!("{guest}.{kind}")));
    let mut args: Vec<&str> = flags.split(' ').collect();
    args.extend(["-O2", "-ffreestanding", "-fno-pic", "-fno-vectorize", "-c", &c, "-o", &object]);
    sh("clang", &args);
    sh("ld.lld", &["-e", "0x80010000", "-T", &script, &object, "-o", &elf]);
    sh("llvm-objcopy", &["-O", "binary", &elf, &bin]);
    let symbols = sh("llvm-nm", &[&elf]);
    let end = symbols.lines().find(|l| l.ends_with(" code_end")).unwrap();
    (std::fs::read(bin).unwrap(), u32::from_str_radix(&end[..8], 16).unwrap())
}

/// Counts the CPU cycles of this thread. Unlike time, they do not depend on the clock speed of the moment.
#[cfg(any(target_os = "linux", target_os = "android"))]
struct Cycles(i32);

#[cfg(any(target_os = "linux", target_os = "android"))]
impl Cycles {
    fn new() -> Self {
        // `perf_event_attr`: hardware event 0, counting only user code.
        let mut attr = [0u64; 16];
        attr[0] = 128 << 32;
        attr[5] = 1 << 5 | 1 << 6;
        let fd = unsafe { libc::syscall(libc::SYS_perf_event_open, attr.as_ptr(), 0, -1, -1, 0) };
        assert!(fd >= 0, "no cycle counter: {}", std::io::Error::last_os_error());
        Self(fd as i32)
    }

    fn now(&self) -> u64 {
        let mut n = 0u64;
        assert_eq!(unsafe { libc::read(self.0, (&raw mut n).cast(), 8) }, 8);
        n
    }
}

/// macOS and iOS have no such counter for programs without rights to it, so comparing speeds is not possible there. The rest
/// of this crate, which the tests use, is.
#[cfg(all(unix, not(any(target_os = "linux", target_os = "android"))))]
struct Cycles;

#[cfg(all(unix, not(any(target_os = "linux", target_os = "android"))))]
impl Cycles {
    fn new() -> Self {
        panic!("no cycle counter on this system");
    }

    fn now(&self) -> u64 {
        0
    }
}

/// The same. Windows also counts what the system does for this thread.
#[cfg(windows)]
struct Cycles;

#[cfg(windows)]
impl Cycles {
    fn new() -> Self {
        Self
    }

    fn now(&self) -> u64 {
        use windows_sys::Win32::System::{Threading::GetCurrentThread, WindowsProgramming::QueryThreadCycleTime};
        let mut n = 0;
        assert_ne!(unsafe { QueryThreadCycleTime(GetCurrentThread(), &mut n) }, 0);
        n
    }
}

/// Reads modes like `sync/64/unmerged`. Each word changes something about the best one.
fn modes() -> Vec<(String, Mode)> {
    let text = std::env::var("MODES").unwrap_or("best,sync,live,block,64,inline0,unmerged,table,cl,quick".into());
    let mode = |name: &str| {
        let (mut cranelift, mut interp, mut optimize, mut thorough_registers) = (false, false, false, true);
        let mut pinned = [None, None];
        let (mut shape, mut link, mut merge, mut polls) = (Shape::BEST, Linking::Patch, true, Some(LEAST));
        let mut guard = false;
        let number = |n: &str| n.parse::<f64>().unwrap_or_else(|_| panic!("unknown mode {name}"));
        for word in name.split('/') {
            match word {
                "best" => {}
                // Where registers stay in host registers: nowhere, or in the whole region.
                "sync" => shape.live = Live::Nowhere,
                "live" => shape.live = Live::Everywhere,
                // The most instructions in a function that is compiled into its callers. The number alone is that in a region.
                n if n.starts_with("inline") => shape.inline = number(&n[6..]) as usize,
                "block" => shape.follow = false,
                "unmerged" => (merge, polls) = (false, None),
                // From how many on polls are merged.
                "allpolls" => polls = None,
                n if n.starts_with("polls") => polls = Some(number(&n[5..])),
                // Leaves wrong addresses to faults.
                "guard" => guard = true,
                "table" => link = Linking::Table,
                "calls" => link = Linking::Calls,
                "unlinked" => link = Linking::Never,
                "cl" => cranelift = true,
                "interp" => interp = true,
                n if n.starts_with("pin") => {
                    for (i, part) in n[3..].split('-').take(2).enumerate() {
                        if !part.is_empty() {
                            let r: u16 = part.parse().unwrap_or_else(|_| panic!("bad pin in {name}"));
                            pinned[i] = Some(dragoon_ir::guest::Reg(r));
                        }
                    }
                }
                "opt" => optimize = true,
                "quick" => thorough_registers = false,
                size => shape.size = number(size) as usize,
            }
        }
        let how = if interp {
            How::Interp(dragoon_interp::Tuning { pinned })
        } else if cranelift {
            How::Cranelift(dragoon_cranelift::Tuning { optimize, thorough_registers })
        } else {
            assert!(!optimize, "only Cranelift has an optimizer");
            How::X64(dragoon_x64::Tuning { thorough_registers })
        };
        (name.to_owned(), Mode { shape, merge, guard, polls, link, how })
    };
    text.split(',').map(mode).collect()
}

/// Measures the programs in every mode that the environment variable `MODES` has, and prints a table.
pub fn compare(programs: &[(String, Box<dyn Program>)]) {
    let (modes, cycles, layouts) = (modes(), Cycles::new(), layouts());
    // More of them only help a profiler.
    let runs_each = std::env::var("RUNS").map_or(3, |n| n.parse().unwrap());
    // For each mode and layout: the logarithm of each program's cycles, and the compile times.
    let mut logs = vec![vec![vec![]; layouts]; modes.len()];
    let mut totals = vec![vec![Totals::default(); layouts]; modes.len()];
    println!(
        "One line per program: thousands of guest instructions, instructions between regions, how many of 1000 are"
    );
    println!(
        "interpreted and how many merged checks fail in as many; then for each mode CPU cycles per guest instruction,"
    );
    println!("mean over {layouts} code and data layouts (lowest to highest).\n");
    print!("{:9} {:>5} {:>7} {:>5} {:>5}", "", "k", "/entry", "int.", "fail");
    modes.iter().for_each(|m| print!(" {:>18}", m.0));
    println!();
    let mut seed = 1u32;
    for (name, program) in programs {
        let count = program.count() as f64;
        let mut seen = Totals::default();
        let mut runs = vec![vec![]; modes.len()];
        for layout in 0..layouts {
            for i in 0..modes.len() {
                // A different order each time, forwards and backwards, so that no mode always follows the same one.
                let i = (layout + if layout % 2 == 0 { i } else { modes.len() - i }) % modes.len();
                let (mode, m) = &modes[i];
                seed = seed.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
                let gap = vec![1u8; (seed >> 12) as usize];
                let mut run = program.prepare(m, seed as usize >> 8 & 0xfff0);
                drop(gap);
                run.run();
                if layout == 0 {
                    run.check(&format_args!("{name}, {mode}"));
                }
                let first = run.totals();
                (seen.entered, seen.stepped) = (first.entered, first.stepped);
                seen.failed = seen.failed.max(first.failed);
                let once = |_| {
                    run.reset();
                    let begin = cycles.now();
                    run.run();
                    (cycles.now() - begin) as f64 / count
                };
                let best = (0..runs_each).map(once).fold(f64::MAX, f64::min);
                runs[i].push(best);
                logs[i][layout].push(best.ln());
                totals[i][layout].add(&run.totals());
            }
        }
        print!(
            "{name:9} {:5.0} {:7.0} {:5.1} {:5.1}",
            count / 1e3,
            count / seen.entered.max(1) as f64,
            seen.stepped as f64 * 1e3 / count,
            seen.failed as f64 * 1e3 / count
        );
        for r in &mut runs {
            r.sort_by(f64::total_cmp);
            print!(" {:6.3} ({:4.2}-{:4.2})", r.iter().sum::<f64>() / layouts as f64, r[0], r[layouts - 1]);
        }
        println!();
    }
    print!("{:35}", "geometric mean");
    for l in &logs {
        // Each layout gives one mean over the kernels, so their spread says how sure this is.
        let means: Vec<f64> = l.iter().map(|x| x.iter().sum::<f64>() / x.len() as f64).collect();
        let mean = means.iter().sum::<f64>() / layouts as f64;
        let variance = means.iter().map(|x| (x - mean).powi(2)).sum::<f64>() / (layouts - 1) as f64;
        print!(" {:6.3} (+-{:4.1}%)  ", mean.exp(), 200.0 * (variance / layouts as f64).sqrt());
    }
    println!("\n\nCompiling everything that ran, median of the same {layouts}");
    println!(
        "{:14} {:>7} {:>8} {:>8} {:>8} {:>8} {:>9} {:>7} {:>8} {:>9} {:>9}",
        "", "regions", "lift us", "lower us", "regs us", "rest us", "all us", "IR", "machine", "code", "tables"
    );
    for ((name, _), t) in modes.iter().zip(&mut totals) {
        let us = |d: std::time::Duration| d.as_secs_f64() * 1e6;
        t.sort_by_key(Totals::time);
        let t = &t[layouts / 2];
        println!(
            "{:14} {:7} {:8.0} {:8.0} {:8.0} {:8.0} {:9.0} {:7} {:8} {:9} {:9}",
            name,
            t.regions,
            us(t.lift),
            us(t.cost.lower),
            us(t.cost.registers),
            us(t.cost.codegen - t.cost.registers),
            us(t.time()),
            t.ir,
            t.cost.insts,
            t.cost.bytes,
            t.cost.tables
        );
    }
}
