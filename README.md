# Dragoon

An optimizing JIT library for emulators, written in Rust with a C/C++ API.

Dragoon is deliberately designed as a "Tier 1.5" compiler rather than a full multi-tier optimizing JIT. Console games are already compiled by optimizing C and C++ compilers, so heavy general-purpose optimization passes spend compile time redoing work that has already been done. Instead, Dragoon keeps compilation linear and spends its budget on the problems unique to emulation: whole-function regions, good register allocation across guest blocks, merged memory checks, coalesced dirty marks, and cheap exit boundaries.

Dragoon provides a specified [IR](docs/ir.md) with a reference evaluator, guest decoders for **MIPS R4300**, **PowerPC**,
and **AArch64**, a custom x86-64 backend, and an [engine](docs/engine.md) that handles region compilation, background precompilation, linking, hooking, and code invalidation.

It runs on x86-64 [Linux and Windows](docs/platforms.md); an AArch64 host backend is planned, but not yet started.

## Why Dragoon?

Rollback netcode demands two things ordinary JITs treat as afterthoughts: sub-millisecond resimulation and cheap,
fine-grained dirty-memory tracking. Copying all of guest RAM on every frame does not scale, and OS write-protection
traps (`mprotect` / `VirtualProtect`) are coarse (4 KiB pages) and expensive when hit every frame.

Dragoon makes rollback memory tracking a first-class part of the IR and code generator. Stores write directly to a flat
dirty-byte table, so snapshot save and restore copy only the lines that actually changed. Because the compiler understands guest memory spaces, adjacent loads and stores from the same base register share [merged address checks](docs/x64.md#memory-checks) and coalesced dirty marks, recovering more than half the cost of per-access bounds and table updates.

Just as importantly for netplay, timing never changes results. Compiled code, slow paths, and single-instruction
fallback produce the exact same state, stores, cycles, and polls regardless of when a region is compiled, evicted, or
dropped. Region hashing lets rollback restores and self-modifying code drop only regions whose bytes actually
changed rather than flushing the cache. Compile time scales linearly with code size, background engine threads compile
whole functions ahead of the guest so fights do not hitch, and inline `Call` hooks invoke emulator HLEs directly from
compiled code without exiting the engine.

The goal of Dragoon is to make it easy to have performance on par or better than native gcc/clang -o3 compiled code while having extremely cheap rollback memory tracking.

## Integrations

To validate the Dragoon works, I built several emulators/runtimes with rollback to evaluate that it was both fast and useful.

| Project | Guest | Status & Measured Results |
| --- | --- | --- |
| [Greedent64](docs/greedent64.md) | MIPS R4300 (N64) | Runs games including online rollback; cuts Smash Remix fight mean from 2.21 to 1.57 ms (1.54 to 1.64 ms), p99 from 7.8 to 3.0 ms, and rollback resim frames from 0.61 to 0.28 ms |
| [Emissary-Dragoon](https://github.com/AlephZeroChill/Emissary-Dragoon) | PowerPC (Wii) | Replaces static recompilation in EmissaryRecomp for Brawl / Project+; across 3 replays with 4f rollback depth, 3.067 ms (2.810 to 3.257 ms) per update and 0.551 ms per resim frame vs 3.748 ms / 0.696 ms for static recomp and 5.148 ms / 1.023 ms for Dolphin |
| [Cemu-Poyo](docs/cemu.md) | PowerPC (Wii U) | Runs Super Smash Bros. for Wii U at comparable speed |
| [OpenSmash-Dragoon](docs/opensmash.md) | AArch64 (Switch) | Replaces static recompilation for Super Smash Bros. Ultimate at comparable speeds without recompilation |

Licensed under [MIT](LICENSE).
