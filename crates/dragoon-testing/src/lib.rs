//! What the tests and benchmarks of the decoders share.

pub mod bench;

use dragoon_ir::Shape;
use dragoon_runtime::{Backend, Cost, Setup};
use std::time::Duration;

/// Random numbers that are the same every time.
pub struct Rng(pub u64);

impl Rng {
    /// Any number.
    pub fn any(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = self.0;
        z = (z ^ z >> 30).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ z >> 27).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^ z >> 31
    }

    /// One from 0 to `n - 1`.
    pub fn below(&mut self, n: u64) -> u64 {
        self.any() % n
    }

    /// The same for 32 bits.
    pub fn below32(&mut self, n: u32) -> u32 {
        self.below(n.into()) as u32
    }

    /// One of these.
    pub fn pick(&mut self, from: &[u32]) -> u32 {
        from[self.below(from.len() as u64) as usize]
    }
}

/// A backend and its settings.
#[derive(Clone, Copy, Debug)]
pub enum How {
    /// Cranelift.
    Cranelift(dragoon_cranelift::Tuning),
    /// Our own.
    X64(dragoon_x64::Tuning),
    /// Fast threaded C interpreter.
    Interp(dragoon_interp::Tuning),
}

impl How {
    /// The compiler.
    pub fn compiler(self, setup: Setup) -> Box<dyn Backend> {
        match self {
            How::Cranelift(t) => Box::new(dragoon_cranelift::Compiler::new(setup, t)),
            How::X64(t) => Box::new(dragoon_x64::Compiler::new(setup, t)),
            How::Interp(t) => Box::new(dragoon_interp::Compiler::new(setup, t)),
        }
    }
}

/// How regions may jump to each other.
#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Debug)]
pub enum Linking {
    /// Not at all.
    Never,
    /// Through the emulator's table.
    Table,
    /// Directly, or through the table if the pc is computed.
    Patch,
    /// The same, but guest calls and returns are calls and returns of the host.
    Calls,
}

/// How to compile.
#[derive(Clone, Copy, Debug)]
pub struct Mode {
    /// The regions.
    pub shape: Shape,
    /// Whether to merge checks.
    pub merge: bool,
    /// Whether merged checks may leave wrong addresses to faults, if the guest's memory is guarded.
    pub guard: bool,
    /// Whether to merge polls as well, and from how many on.
    pub polls: Option<f64>,
    /// How regions may jump to each other.
    pub link: Linking,
    /// The backend.
    pub how: How,
}

impl Mode {
    /// The same without what the backend cannot do.
    pub fn possible(mut self) -> Self {
        self.shape.entries &= matches!(self.how, How::X64(_) | How::Interp(_));
        self
    }
}

/// What compiling and running took.
#[derive(Clone, Copy, Default, Debug)]
pub struct Totals {
    /// Regions compiled.
    pub regions: usize,
    /// Time from guest code to IR.
    pub lift: Duration,
    /// IR instructions.
    pub ir: usize,
    /// The backend's part.
    pub cost: Cost,
    /// Regions entered from outside.
    pub entered: u64,
    /// Instructions left to the interpreter.
    pub stepped: u64,
    /// Merged checks that failed.
    pub failed: u64,
    /// Accesses that faulted, and have a check of their own since.
    pub faulted: u64,
}

/// Writes a region's IR and machine code to the directory that the environment variable `DUMP` names, if there is one.
/// `tools/profile/hot.py` shows them with the CPU time of each instruction.
#[expect(unsafe_code)]
pub fn dump(guest: &dragoon_ir::Guest, f: &dragoon_ir::Function, region: &dragoon_runtime::Region) {
    static TO: std::sync::LazyLock<Option<std::path::PathBuf>> =
        std::sync::LazyLock::new(|| std::env::var_os("DUMP").map(Into::into));
    if let Some(to) = &*TO {
        let code = unsafe { std::slice::from_raw_parts(region.address as *const u8, region.cost.bytes) };
        let path = |kind| to.join(format!("{:x}.{kind}", region.address));
        std::fs::write(path("bin"), code).unwrap();
        std::fs::write(path("ir"), f.display(guest).to_string()).unwrap();
    }
}

impl Totals {
    /// Adds a region.
    pub fn region(&mut self, f: &dragoon_ir::Function, lift: Duration, cost: Cost) {
        self.regions += 1;
        self.lift += lift;
        self.ir += f.blocks.iter().map(|b| b.insts.len() + 1).sum::<usize>();
        self.cost += cost;
    }

    /// Adds what another program took.
    pub fn add(&mut self, o: &Self) {
        self.regions += o.regions;
        self.lift += o.lift;
        self.ir += o.ir;
        self.cost += o.cost;
        self.entered += o.entered;
        self.stepped += o.stepped;
        self.failed += o.failed;
        self.faulted += o.faulted;
    }

    /// All time spent compiling.
    pub fn time(&self) -> Duration {
        self.lift + self.cost.lower + self.cost.codegen
    }
}
