# A fast interpreter

`crates/dragoon-interp` is a threaded C interpreter backend for Dragoon IR, built for platforms where a process may not
allocate executable memory (such as iOS). It implements `dragoon_runtime::Backend` and runs the same optimized IR,
linking, hooks, invalidation, and background `precompile` machinery as [the x86-64 backend](x64.md), while emitting
bytecode into read-write data memory (`Backend::executable() == false`).

**Goal:** at most 2.5 times the cycles of the [x86-64 backend](x64.md) on the same game code (4× original target).

## Architecture

1. **Optimize first, then interpret.** `dragoon_interp::Compiler` runs after all IR passes (`Shape::BEST`, forwarding,
   liveness). Exact CFG block-level liveness and lifetime-hole phi coalescing assign virtual register slots, `ZExt` /
   safe `Trunc(I64 -> I32)` aliases are elided, and common `Tick` counts are hoisted across single-predecessor branches.
2. **No central loop.** Bytecode handlers live in C (`crates/dragoon-interp/c/interp.c`, `fused.h`, `cold.c`), compiled
   with Clang using `__attribute__((preserve_none))` and `__attribute__((musttail))`. Every instruction ends with a
   direct tail-call jump to the next handler with zero stack frame.
3. **8-byte table-threaded bytecode.** Each instruction is one 64-bit word (`[15:0]=opcode`, `[23:16]=a`, `[31:24]=b`,
   `[63:32]=imm32` or `c,d,hi16`), stored in non-executable data arenas (`Arena::new_data`).
4. **Hot values stay in CPU registers across tail calls:**
   - `acc_i` and `acc_f`: the last integer and floating-point result (zero-store forwarding skips writing `vregs` when
     the next handler consumes `acc_i`/`acc_f` directly, avoiding the 6.4-cycle store-to-load forwarding penalty on
     Apple M1–M4)
   - `pin0` and `pin1`: two guest registers configured via `Tuning::pinned` (e.g. `r1` and `r3` for 32-bit PowerPC)
   - `cyc` (cycles minus deadline), `ram` (biased Space 0 base), `pc`, `state`, `vregs`, `table`, and `insn`
5. **Direct in-place links.** Direct region jumps hold a target bytecode pointer that `set_jump` atomically patches in
   place (`Ordering::Release`) because bytecode lives in read-write data memory. Computed jumps use inline leaf
   `LinkDirectTbl` / `LinkHashedTbl` handlers with cold miss tailcalls.
6. **Rare work out of the way.** Slow exits, slow memory devices, pipe/fast-store fallbacks, and rare floating-point
   edge cases (midway `fma_single`, subnormals, NaN payload rules) live in `DRAGOON_INTERP_COLD` `preserve_none`
   tailcalls (`c/cold.c`). Pure expressions used only on cold exits (`VLoc::ColdOnly`) are omitted from the hot bytecode
   stream and rematerialized on exit by `eval_cold_temps`.
7. **Guest-agnostic core + emulator superinstructions.** Dragoon itself names no guest (`interpreter_names_no_guest`).
   Built-in handlers in `c/fused.h` cover generic IR fusions (add+cmp+branch, poll+tick+move+jump, masked/indexed
   loads, widened FP loads, cut FP stores, register gather/scatter). Downstream emulators plug in profile-selected,
   game-specific superinstructions via `include/dragoon_interp.h` and `dragoon_interp::CustomOp` (`encode_custom`,
   `base_handler`) without encoding game or console details into Dragoon.
8. **Zero executable memory.** `Engine::new` queries `backend.executable()` and maps read-write data arenas when
   `false`; `dragoon_interp_enter` is a static C function in `.text`. Verified on Linux against `/proc/self/maps`
   (`no_executable_memory_anywhere` and `ppc_interp_capi_matches_jit`).
9. **C API.** `dragoon_ppc_interp_new` and `dragoon_ppc_interp_memory_new` in `crates/dragoon-capi/include/dragoon.h`
   expose the interpreter for PowerPC (pinning `r1` and `r3`) with full checked memory, dirty marks, write-gather pipe,
   fast-store, MSR, hooks, and `precompile` support.
10. **Exact.** Verified bit-for-bit against the reference interpreters across `dragoon-interp`, `dragoon-ppc` (plain,
    pinned, 4-core self-modifying + atomic `lwarx`/`stwcx.`, engine hooks/flushes), `dragoon-mips` (plain, pinned, edge
    cases), and `dragoon-capi`.

## Measurements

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

### Why game captures lag kernels (and next steps on Apple Silicon)

- **Indirect branch prediction dominates large code:** across 727 game regions (~290k bytecode ops), indirect dispatch
  between generic handlers overflows the CPU's indirect branch predictor (~1.7 branch misses per guest instruction on
  x86-64). Profile-selected game superinstructions plugged in by the emulator via `CustomOp` (`include/dragoon_interp.h`)
  halve dynamic dispatches and collapse indirect-branch pressure.
- **Apple Silicon (M1–M4) vs x86-64:** x86-64 hides much of what `acc_i`/`acc_f` forwarding and pinned registers save
  because store-to-load forwarding takes ~1 cycle on Zen vs 6.4 cycles on M1
  ([Ertl](https://www.complang.tuwien.ac.at/anton/memdep/)). Cross-compilation with `clang --target=aarch64-apple-ios
  -O3` confirms hot handlers such as `_h_add32_ai_a` and `_h_add32_p0i_a` compile to 6 ARM64 instructions with zero
  stack frame and zero `vregs` memory traffic; real hardware profiling on Apple Silicon is needed to tune superinstruction
  selection for the 2.5× target.
