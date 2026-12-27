# A fast interpreter

`crates/dragoon-interp` is a threaded C interpreter backend for Dragoon IR, built for platforms where a process may not
allocate executable memory (such as iOS). It implements `dragoon_runtime::Backend` and runs the same optimized IR,
linking, hooks, invalidation, and background `precompile` machinery as [the x86-64 backend](x64.md), while emitting
bytecode into read-write data memory (`Backend::executable() == false`).

**Goal:** at most 2.5 times the cycles of the [x86-64 backend](x64.md) on the same game code.

## Architecture

1. **Optimize first, then interpret.** `dragoon_interp::Compiler` runs after all IR passes (`Shape::BEST`, forwarding,
   liveness). Linear-time intra-block adjacency scheduling sinks single-use pure SSA ops immediately before their
   consumer without ever moving guest memory accesses or barriers. Exact CFG block-level liveness, lifetime-hole phi
   coalescing, `ZExt` / safe `Trunc(I64 -> I32)` alias elision, and single-predecessor `Tick` hoisting minimize bytecode
   and slot traffic.
2. **No central loop.** Bytecode handlers live in C (`crates/dragoon-interp/c/interp.c`, `fused.h`, `cold.c`), compiled
   with Clang using `__attribute__((preserve_none))` and `__attribute__((musttail))`. Every instruction ends with a
   direct tail-call jump to the next handler with zero stack frame. Every conditional guest branch has separate taken
   and fallthrough tail-call dispatch sites so the branch predictor tracks each path independently.
3. **8-byte 1-load computed-dispatch bytecode.** Each instruction is one 64-bit word (`[15:0]=handler_offset`,
   `[23:16]=a`, `[31:24]=b`, `[63:32]=imm32` or `c,d,hi16`), stored in non-executable data arenas (`Arena::new_data`).
   All built-in and emulator-supplied handlers are placed in one contiguous linker section (`dragoon_interp` on ELF,
   `__TEXT,__dragoon_interp` on Mach-O, `.di$a` on PE) aligned to 8 bytes. The low 16 bits of each instruction encode
   `(handler_addr - handler_base) >> 3`, eliminating the dependent dispatch-table load (`handler_base + (op << 3)`).
4. **Hot values stay in CPU registers and direct guest-register shadow slots:**
   - `acc_i` and `acc_f`: the last integer and floating-point result (zero-store forwarding skips writing `vregs` when
     the next handler consumes `acc_i`/`acc_f` directly, avoiding the 6.4-cycle store-to-load forwarding penalty on
     Apple M1–M4)
   - `pin0` and `pin1`: up to two guest registers configured via `Tuning::pinned` (e.g. `r1` alone for 32-bit PowerPC so
     `r3` avoids pin-to-vreg spill traffic on general ALU/load/branch ops)
   - **Direct guest-register shadowing:** scalar guest registers are shadowed directly in `frame.vregs[0..shadow_count]`
     across region execution, synced in contiguous runs via `di_shadow_load`/`di_shadow_store` (AVX2-vectorized on
     x86-64, 4-wide auto-vectorized elsewhere) only at entry, exit, and helper calls. Write-back coalescing writes
     single-block results directly into a register's shadow slot when safe across intervening exits.
   - `cyc` (cycles minus deadline), `ram` (biased Space 0 base), `pc`, `state`, `vregs`, `handler_base`, and `insn`
5. **Direct in-place links.** Direct region jumps hold a target bytecode pointer that `set_jump` atomically patches in
   place (`Ordering::Release`) because bytecode lives in read-write data memory. Computed jumps use inline leaf
   `LinkDirectTbl` / `LinkHashedTbl` handlers with cold miss tailcalls.
6. **Hot handler fast paths and out-of-line cold work.** Single-piece 32-bit range checks use a 1-compare, 0-frame-load
   check (`start = base + (lo - check_value); if (start > piece - len) cold`). Range check + dirty marks (`Tables2`)
   emit two unconditional marks with no loop when `end - lo1 <= 1 << shift`. Inline checked and dirty stores mark both
   boundary blocks branchlessly (safe for `beyond = 0`). `fwiden` uses direct float-to-double conversion with only NaNs
   tail-calling cold, and fused `f32 -> f64` ops stay zero-frame via cold NaN tailcalls. Slow exits, devices,
   `FastWindow` / write-gather pipe fallbacks, and rare FP edge cases live in `DRAGOON_INTERP_COLD` `preserve_none`
   tailcalls (`c/cold.c`). Pure expressions used only on cold exits (`VLoc::ColdOnly`) are omitted from the hot bytecode
   stream and rematerialized on exit by `eval_cold_temps`.
7. **Guest-agnostic core + emulator superinstructions and direct chains.** Dragoon itself names no guest
   (`interpreter_names_no_guest`). Built-in handlers in `c/fused.h` cover generic IR fusions. Downstream emulators plug
   in profile-selected, game-specific superinstructions (`CustomOp`) and 2-op / 3-op direct-chained handlers
   (`CustomChain`, `DRAGOON_INTERP_CHAIN_TO`) via `include/dragoon_interp.h` without encoding game or console details
   into Dragoon. Direct-chained handlers execute the first op's body and branch directly (`jmp` / ARM64 `b`) to the next
   handler without an indirect dispatch.
8. **Zero executable memory.** `Engine::new` queries `backend.executable()` and maps read-write data arenas when
   `false`; `dragoon_interp_enter` is a static C function in `.text`. Verified on Linux against `/proc/self/maps`
   (`no_executable_memory_anywhere` and `ppc_interp_capi_matches_jit`). Cross-compiles cleanly with
   `clang --target=aarch64-apple-ios -ffreestanding -O3`.
9. **C API.** `dragoon_ppc_interp_new`, `dragoon_ppc_interp_memory_new`, and `dragoon_ppc_interp_memory_new_ex` in
   `crates/dragoon-capi/include/dragoon.h` expose the interpreter for PowerPC (pinning `r1`) with checked memory, dirty
   marks, write-gather pipe, fast-store, `FastWindow`, MSR, hooks, `precompile`, and emulator-supplied `chains`.
10. **Exact.** Verified bit-for-bit against the reference interpreters across `dragoon-interp`, `dragoon-ppc` (plain,
    pinned, 4-core self-modifying + atomic `lwarx`/`stwcx.`, engine hooks/flushes), `dragoon-mips` (plain, pinned, edge
    cases), and `dragoon-capi`, plus 26 deliberate mutants in `tools/mutants.py`.

## Measurements

### Real-game 32-bit PowerPC rollback replay benchmark (Emissary, 3 alternating rounds per replay)

Measured on x86-64 (pinned cores `8-15,24-31`, rollback distance 4, frames `[600, 2400)`, 3 alternating rounds of
`dragoon-x64` JIT vs `dragoon-interp` with emulator-owned 340 2-op + 45 3-op direct chains and pure-leaf HLEs; mean
with min–max range across rounds).

**Status against the 2.5× goal:** **not yet met on game code.** Two different measures are reported below:

1. **Measured-frame simulation time (`[600, 2400)`):** reflects game execution directly. Across the three replays the
   interpreter is **3.85×** slower than `dragoon-x64` on full rollback updates (**3.53×** on shown frames, **4.38×** on
   resimulated frames). Resimulated frames account for ~62% of the interpreter's update time and have the largest gap,
   making them the primary target for further work. Reaching 2.5× on updates (~7.4 ms mean) still requires ~35% speedup.
2. **Whole-process `perf stat` user cycles:** counts the entire process from launch through exit, including boot,
   loading, and shared non-CPU work that costs the same in both engines, so its ratio (**2.075×**) understates the
   interpreter's overhead on game code alone.

#### Frame times during measured gameplay (`[600, 2400)`)

| Replay | `x64` update (ms) | `interp` update (ms) | Update ratio | Shown ratio | Resim ratio | `interp` p95 (ms) | Updates > 16.67 ms | Checksum mismatches |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `8175b1a7dd5d` | 2.744 (2.732–2.752) | 10.601 (10.594–10.617) | **3.86×** | 3.61× | 4.33× | 14.09 (14.07–14.12) | 0.54% (0.44–0.61%) | 0 / 6,832 |
| `9cd3ced6f809` | 3.014 (3.007–3.027) | 11.630 (11.626–11.634) | **3.86×** | 3.52× | 4.37× | 15.36 (15.34–15.41) | 2.70% (2.67–2.72%) | 0 / 6,799 |
| `a7126322e6c0` | 3.090 (3.086–3.097) | 11.868 (11.865–11.871) | **3.84×** | 3.46× | 4.44× | 16.87 (16.81–16.95) | 5.59% (5.44–5.72%) | 0 / 6,799 |
| **geometric mean** | — | — | **3.85×** | **3.53×** | **4.38×** | — | — | **0 / 20,430** |

#### Whole-process `perf stat` counters (includes boot and shared work)

| Replay | `x64` cycles | `interp` cycles | Whole-process ratio | `interp` branch misses | `interp` shown / resim (ms) |
| --- | ---: | ---: | ---: | ---: | ---: |
| `8175b1a7dd5d` | 79.86B (79.21–81.05B) | 167.41B (167.32–167.54B) | 2.096× | 1.865B (1.861–1.868B) | 3.792 / 2.190 |
| `9cd3ced6f809` | 88.57B (88.38–88.67B) | 181.61B (180.80–182.92B) | 2.051× | 1.983B (1.977–1.990B) | 4.121 / 2.419 |
| `a7126322e6c0` | 88.85B (88.66–89.18B) | 184.65B (184.49–184.75B) | 2.078× | 2.080B (2.079–2.081B) | 4.171 / 2.476 |
| **geometric mean** | — | — | 2.075× | — | — |

### Microbenchmarks (16 alternating layouts, baseline before direct shadowing & emulator chains)

Measured with 16 alternating code and data layouts (`LAYOUTS=16`) on x86-64 (CPU cycles per guest instruction, mean
with min–max range):

### 32-bit PowerPC kernels (`dragoon-ppc --example kernels`)

| Kernel | `best` (x86-64) | `interp` | `interp/pin1-3` | `pin1-3 / x64` |
| --- | ---: | ---: | ---: | ---: |
| `crc` | 1.421 (1.40–1.43) | 3.001 (2.95–3.17) | 3.003 (2.95–3.14) | 2.11× |
| `copy` | 0.514 (0.51–0.52) | 3.681 (3.65–3.72) | 3.676 (3.64–3.72) | 7.15× |
| `lz` | 1.128 (1.11–1.17) | 7.284 (7.25–7.32) | 7.244 (7.18–7.28) | 6.42× |
| `sort` | 1.012 (0.98–1.05) | 6.387 (6.33–6.44) | 6.437 (6.38–6.50) | 6.36× |
| `matrix` | 0.787 (0.78–0.80) | 6.492 (6.12–6.80) | 6.376 (6.00–6.67) | 8.10× |
| `list` | 0.950 (0.94–0.96) | 10.321 (10.19–11.18) | 9.825 (9.76–9.89) | 10.34× |
| `display` | 0.623 (0.59–0.67) | 5.857 (5.74–6.02) | 5.700 (5.65–5.89) | 9.15× |
| `script` | 0.635 (0.63–0.64) | 7.954 (7.90–8.13) | 7.964 (7.90–8.23) | 12.54× |
| `skin` | 0.735 (0.73–0.75) | 6.101 (6.05–6.17) | 5.998 (5.97–6.07) | 8.16× |
| `bounce` | 1.036 (1.00–1.09) | 8.783 (8.67–8.91) | 8.824 (8.75–8.93) | 8.52× |
| `mix` | 1.017 (1.02–1.02) | 4.363 (4.27–4.49) | 4.462 (4.27–4.76) | 4.39× |
| **geometric mean** | **0.860 (± 0.3%)** | **6.017 (± 0.3%)** | **5.973 (± 0.3%)** | **6.95×** |

Compile time (19 regions, 6,762 IR insts, median of 16): `best` 7.69 ms (54.5 KB code) vs `interp/pin1-3` **4.66 ms**
(47.4 KB bytecode).

### MIPS real game captures (`dragoon-mips --example bench`, 727 regions)

| Capture | `best` (x86-64) | `interp` | `interp/pin29-2` | `interp / x64` |
| --- | ---: | ---: | ---: | ---: |
| state 1 | 0.917 (0.87–1.15) | 19.236 (18.45–21.02) | 19.777 (19.36–20.59) | 21.0× |
| state 2 | 0.941 (0.92–0.97) | 25.661 (24.93–26.74) | 26.822 (26.08–27.89) | 27.3× |
| state 4 | 0.987 (0.91–1.52) | 24.745 (23.69–28.27) | 25.631 (24.56–28.47) | 25.1× |
| state 5 | 0.886 (0.86–0.91) | 23.113 (22.52–23.82) | 24.536 (23.73–28.78) | 26.1× |
| state 7 | 0.915 (0.88–1.30) | 17.079 (16.70–17.62) | 18.155 (17.78–18.70) | 18.7× |
| state 9 | 1.005 (0.95–1.31) | 25.395 (24.56–27.04) | 26.454 (25.76–27.59) | 25.3× |
| state 12 | 0.847 (0.83–0.86) | 19.035 (18.38–19.40) | 20.254 (19.43–22.58) | 22.5× |
| state 14 | 0.906 (0.89–0.93) | 15.583 (15.16–17.06) | 16.413 (16.04–16.91) | 17.2× |
| **geometric mean** | **0.922 (± 1.1%)** | **20.887 (± 0.6%)** | **21.911 (± 0.4%)** | **22.7×** |

Compile time (727 regions, 350,872 IR insts, median of 16): `best` 286.4 ms (2.83 MB code) vs `interp` **213.2 ms**
(3.25 MB bytecode).

### Why direct chains and Apple Silicon matter

- **Indirect branch prediction dominates large code:** without emulator-supplied direct chains, indirect dispatch across
  large game code overflows the CPU's indirect branch predictor (~2.9B branch misses on the Project+ replay). Plugging
  in 340 2-op + 45 3-op direct chains from the emulator via `CustomChain` (`DRAGOON_INTERP_CHAIN_TO`) cuts branch misses
  by 36% (to ~1.86B) and reduces full-update time by ~18% (from 12.88 ms to 10.60 ms on `8175b1a7dd5d`) with zero game
  knowledge inside Dragoon.
- **Apple Silicon (M1–M4) vs x86-64:** x86-64 hides much of what `acc_i`/`acc_f` forwarding and pinned registers save
  because store-to-load forwarding takes ~1 cycle on Zen vs 6.4 cycles on M1
  ([Ertl](https://www.complang.tuwien.ac.at/anton/memdep/)). Cross-compilation with `clang --target=aarch64-apple-ios
  -ffreestanding -O3` confirms hot built-in handlers and emulator direct chains compile to tight ARM64 code with direct
  `b` branches and zero stack frames; hardware profiling on Apple Silicon can further tune FP register handling and
  chain selection.
