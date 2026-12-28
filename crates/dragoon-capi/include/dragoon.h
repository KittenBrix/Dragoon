/* Dragoon for emulators in C and C++. docs/engine.md describes how to use it.
 *
 * All functions may be called from any thread, except where they say otherwise. */
#ifndef DRAGOON_H
#define DRAGOON_H

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/* Compiles, keeps, links and runs guest code. */
typedef struct dragoon_engine dragoon_engine;

/* Guarded plain memory surrounded by inaccessible pages. */
typedef struct dragoon_guarded dragoon_guarded;

/* Sparse zeroed memory whose untouched pages take no physical memory. */
typedef struct dragoon_sparse dragoon_sparse;

/* Where the emulator's state structure has what the engine needs, as byte offsets. */
typedef struct dragoon_layout {
    int32_t cycles;   /* uint64_t: cycles so far, below 2^63 */
    int32_t deadline; /* uint64_t: the guest stops at the first poll with more cycles than this. Below 2^63 */
    int32_t pc;       /* uint64_t: exact whenever dragoon_run is not running */
    int32_t next;     /* uint64_t: DRAGOON_NO_NEXT */
    int32_t stop;     /* uint8_t: another thread may set it to 1 to make dragoon_run come back */
    int32_t table;    /* uint64_t*: dragoon_table */
    int32_t memory;   /* uint8_t*: the host address of guest address 0. Not for 64-bit Arm */
    /* uint64_t, for compiled code's own use, or 0 if there is none. With it guest calls and returns become calls and returns
     * of the processor, which knows then where each one goes. dragoon_run then needs up to 16 KiB more of the stack. */
    int32_t calls;
} dragoon_layout;

#define DRAGOON_NO_NEXT UINT64_MAX

/* Which registers compiled code may skip writing back to the guest state when nothing will read them. */
typedef enum dragoon_liveness {
    /* Default: write back every changed register at every exit and sync (exact guest state everywhere). */
    DRAGOON_LIVE_EXACT = 0,
    /* Omit registers that later instructions in the same region are sure to overwrite before reading.
     * Requires that slow paths, hooks, and self-modifying stores do not observe omitted dead registers. */
    DRAGOON_LIVE_REGION = 1,
    /* As DRAGOON_LIVE_REGION, and also assume guest functions and hooks follow the guest calling convention:
     * for 32-bit PowerPC, r0, cr0, cr5..cr7, ca, ctr, f0, f9..f13 are dead at calls, and r0, r5..r12, cr0, cr1,
     * cr5..cr7, ca, ctr, lr, f0, f2..f13 are dead at returns (direct calls to hooked, unknown, or r11-based
     * register-save helpers keep all registers live). */
    DRAGOON_LIVE_CALLING = 2,
} dragoon_liveness;

typedef struct dragoon_options {
    dragoon_layout layout;
    /* The first argument of `fetch` and `begin`. */
    void *user;
    /* Reads the instruction at `pc`, on any thread. False if there is none. It must not call any function from here. */
    bool (*fetch)(void *user, uint64_t pc, uint32_t *word);
    /* Bytes for machine code, less than 2 GiB. All regions go when they are full. */
    uint64_t memory;
    /* How many threads dragoon_precompile has. */
    uint32_t threads;
    /* Not for 64-bit Arm. True if an access near one end of the 4 GiB may reach up to 64 KiB beyond it, instead of going round to the other end.
     * Either the guest never does this, or host memory has the same there as at the other end. Makes the code smaller. */
    bool margin;
    /* True if nobody needs the cycles. They are not counted then, dragoon_run ends only for the other reasons, and `cycles` and
     * `deadline` in the layout mean nothing. Makes the code smaller. With `calls`, the seven bytes before `stop` then
     * belong to Dragoon too, and all eight must be aligned. */
    bool uncounted;
    /* What each of dragoon_precompile's threads calls first, or NULL. For example, it gives them a lower priority. */
    void (*begin)(void *user);
    /* True if no other thread or device modifies plain memory while dragoon_run is running (single core, taking turns, or
     * rounds between polls). Lets Dragoon forward fast stores to later fast loads in the same block. */
    bool isolated;
    /* dragoon_liveness (default DRAGOON_LIVE_EXACT = 0). Off by default: omitting dead registers means dead
     * registers in the guest state may hold stale values at exits. */
    uint32_t liveness;
} dragoon_options;

/* Why dragoon_run came back. The state is exact. */
typedef enum dragoon_event_kind {
    /* The deadline has passed. */
    DRAGOON_DEADLINE = 0,
    /* The stop byte was set, and is clear again. The engine sets it as well now and then, so just go on if nobody else did. */
    DRAGOON_STOPPED = 1,
    /* The emulator must run the instruction at the pc. Then it should call dragoon_run again, whatever the deadline says. */
    DRAGOON_INTERPRET = 2,
    /* The guest has come to a hook of dragoon_hook_stop. */
    DRAGOON_HOOK = 3,
} dragoon_event_kind;

typedef struct dragoon_event {
    uint32_t kind; /* dragoon_event_kind */
    uint32_t reason; /* the hook's */
} dragoon_event;

/* A function that runs in place of guest code. The state is exact. It may change all of it, and gives the pc where the guest
 * goes on, or DRAGOON_ORIGINAL to have the guest's own code run after all. It must not call dragoon_run, switch stacks,
 * throw exceptions or jump out. */
typedef uint64_t (*dragoon_replacement)(void *user, void *state, uint64_t pc);

#define DRAGOON_ORIGINAL UINT64_MAX

/* Computes something from the bits of a number. The first two and the last three arguments mean nothing. */
typedef uint64_t (*dragoon_compute)(void *, const void *, uint64_t number, uint64_t, uint64_t, uint64_t);

typedef struct dragoon_stats {
    uint64_t regions;      /* compiled, hooks included */
    uint64_t instructions; /* guest instructions in them */
    uint64_t code;         /* bytes of machine code */
    uint64_t tables;       /* bytes of exit tables */
    uint64_t wasted;       /* regions that were out of date before they were done */
    uint64_t changed;      /* regions dropped because their code changed */
    uint64_t context;      /* regions dropped because a quantization register changed */
    uint64_t flushes;      /* how often all regions went */
    uint64_t nanoseconds;  /* spent compiling, on all threads together */
    uint64_t longest;      /* nanoseconds for the slowest region */
    uint64_t entered;      /* how often compiled code was entered */
    uint64_t waiting;      /* regions that are still to be compiled ahead */
    uint64_t late;         /* regions that the guest had to wait for, because they were not compiled ahead */
    uint64_t late_nanoseconds; /* how long it waited, on all of its threads together */
} dragoon_stats;

/* Where to note what the guest has written: every fast store sets the byte at `table + (address >> shift)` to 1.
 * That stands for the 1 << shift bytes of memory whose entry it is, and also for `beyond` bytes after them, less than one
 * entry has. For 64-bit Arm, `table` is in the lower 2 GiB of this process (entry 0 may be left out and even negative), and
 * it needs one entry for every address the guest writes to and one more on each side. For 32-bit PowerPC, `table` is an
 * offset from the state structure, or from `memory` when `dirty_in_memory` is set.
 *
 * A store's mark may come before the store. So to take marks back, the emulator clears them, waits until every guest thread
 * has been outside of compiled code since, and only then reads the memory. What it writes itself it has to mark itself. */
typedef struct dragoon_marks {
    int32_t table;
    uint32_t shift;
    uint32_t beyond;
} dragoon_marks;

/* What a slow load gives back to compiled code. */
typedef struct dragoon_loaded {
    uint64_t value;
    /* True to leave dragoon_run with DRAGOON_INTERPRET at this instruction. */
    bool leave;
} dragoon_loaded;

/* A load or store that missed the fast path of a checked memory space. The state is exact. `bytes` is 1, 2, 4 or 8; `big`
 * is true for big-endian. Must not call dragoon_run, switch stacks, throw exceptions or jump out. */
typedef dragoon_loaded (*dragoon_slow_load)(void *user, void *state, uint64_t address, uint32_t bytes, bool big);
typedef bool (*dragoon_slow_store)(void *user, void *state, uint64_t address, uint64_t value, uint32_t bytes, bool big);

/* A stateless slow store called directly from compiled code without flushing live guest registers to `state`. `acc` packs
 * `bytes | (big ? 0x100 : 0)`. Return 0 to resume compiled code, or nonzero to leave with DRAGOON_INTERPRET (exact state).
 * Must not touch guest registers or call dragoon_run, switch stacks, throw exceptions or jump out. */
typedef uint64_t (*dragoon_fast_store)(void *user, uint64_t address, uint64_t value, uint32_t acc);

/* A memory-mapped write-gather pipe. Slow stores whose address satisfies `(address & mask) == value` append their bytes in
 * guest byte order to `*cur` and advance `cur` by `bytes` while `cur < end` (`cur` and `end` are byte offsets in the state
 * structure of `uint8_t*` pointers; leave at least 8 bytes past `end`). When full or unmatched, the store falls through. */
typedef struct dragoon_pipe {
    uint64_t mask;
    uint64_t value;
    int32_t cur;
    int32_t end;
} dragoon_pipe;

/* Where the state structure has the registers of a 32-bit PowerPC with paired singles, as byte offsets. */
typedef struct dragoon_ppc_registers {
    uint32_t gpr;      /* uint32_t[32] */
    uint32_t fpr;      /* double[32][2] */
    uint32_t cr;       /* uint64_t[8]: see dragoon_ppc_field */
    uint32_t lr;       /* uint32_t */
    uint32_t ctr;      /* uint32_t */
    uint32_t ca;       /* uint32_t: XER's carry bit, 0 or 1 */
    uint32_t gqr;      /* uint32_t[8] */
    uint32_t reserve;  /* uint32_t: the address that lwarx has reserved, or DRAGOON_PPC_NONE */
    uint32_t reserved; /* uint32_t: what was there */
} dragoon_ppc_registers;

#define DRAGOON_PPC_NONE 1u

/* A checked memory window, optional dirty marks, and optional MSR register for 32-bit PowerPC. An access takes the fast path
 * when `(address & check_mask) == check_value`, touching `memory + (address & offset_mask)`. Everything else calls `load` or
 * `store` without leaving compiled code, or leaves with DRAGOON_INTERPRET if NULL. `dirty` may be NULL. When `has_msr` is set,
 * `mfmsr` and EE-only `mtmsr` run in compiled code using the 32-bit MSR at `msr` (stopping with DRAGOON_INTERPRET if any
 * non-EE bit changes, or if EE goes 0 -> 1 while `has_pending` is false or the 32-bit flag at `pending` is nonzero).
 *
 * When `guarded` is set, compiled code omits range checks for checked RAM accesses and lets hardware faults catch wrong
 * addresses (installing Dragoon's fault handler and learning on the first fault). Requires a single-piece window with
 * `check_value <= 0x80000000`, `memory` backed by `dragoon_guarded_new`, and any `dirty` table in the state structure
 * (`!dirty_in_memory`) sized for all 4 GiB of addresses plus one entry.
 *
 * When `low` is nonzero, it is the fixed host address below 2 GiB of `memory` (from `dragoon_guarded_low`), letting x86-64
 * address RAM directly without a base register. */
typedef struct dragoon_ppc_memory {
    uint32_t check_mask;
    uint32_t check_value;
    uint32_t offset_mask;
    dragoon_slow_load load;
    dragoon_slow_store store;
    dragoon_fast_store fast_store;
    const dragoon_pipe *pipe;
    const dragoon_marks *dirty;
    bool dirty_in_memory;
    bool has_msr;
    uint32_t msr;
    bool has_pending;
    uint32_t pending;
    bool guarded;
    uint32_t low;
} dragoon_ppc_memory;

/* An engine for such a processor. Every address is plain memory, in one window of 4 GiB. `estimates` are what fres and
 * frsqrte give. The host's floating-point unit must round to nearest whenever dragoon_run is called. */
dragoon_engine *dragoon_ppc_new(const dragoon_options *options, const dragoon_ppc_registers *registers,
                                const dragoon_compute estimates[2]);

/* Like dragoon_ppc_new, with a checked memory window, slow-path handlers and optional dirty marks. `memory` may be NULL for
 * the same open 4 GiB space as dragoon_ppc_new. */
/* (Without a JIT for the host processor, which is x86-64 now, these two give NULL.) */
dragoon_engine *dragoon_ppc_memory_new(const dragoon_options *options, const dragoon_ppc_registers *registers,
                                       const dragoon_compute estimates[2], const dragoon_ppc_memory *memory);

/* An additional contiguous host-memory window for Space 0 in the threaded interpreter (e.g. scratchpad / locked cache).
 * Accesses in `[base, base + len)` read/write `memory + host_offset + (addr - base)` inline without slow callbacks. */
typedef struct dragoon_fast_window {
    uint32_t base;
    uint32_t len;
    int32_t host_offset;
} dragoon_fast_window;

/* A direct-chained handler registered by an emulator: executes `first_op` and direct-tailcalls `second_op`
 * (or a 2-op chain when `third_op != UINT16_MAX`). `handler` must be a `DRAGOON_INTERP_HANDLER` function pointer. */
typedef struct dragoon_interp_chain {
    uint16_t first_op;
    uint16_t second_op;
    uint16_t third_op;
    uint16_t _pad;
    const void *handler;
} dragoon_interp_chain;

/* Extra options for the threaded interpreter (all fields optional; NULL pointers / zero counts disable each feature). */
typedef struct dragoon_interp_options {
    const dragoon_fast_window *fast_window;
    const dragoon_interp_chain *chains;
    size_t chain_count;
    /* Where the guest's code can be, if not everywhere: the first pc (a multiple of 4), and the number of instructions, 0 for
     * all 4 GiB. dragoon_table takes 8 bytes of address space for each, so 8 GiB for all, which is more than iOS gives an app.
     * At a pc outside, dragoon_run returns DRAGOON_INTERPRET, even if there is a hook. dragoon_table's first entry is then
     * for `link_start`. */
    uint32_t link_start;
    uint32_t link_count;
} dragoon_interp_options;

/* Like dragoon_ppc_new and dragoon_ppc_memory_new, using the threaded C interpreter backend. Emits bytecode into
 * non-executable data memory (never allocates executable memory) and pins r1 and r3 in host CPU registers. These give NULL
 * if the process has no address space for the table (see `link_count`) and `memory`: ask for less then. */
dragoon_engine *dragoon_ppc_interp_new(const dragoon_options *options, const dragoon_ppc_registers *registers,
                                       const dragoon_compute estimates[2]);
dragoon_engine *dragoon_ppc_interp_memory_new(const dragoon_options *options, const dragoon_ppc_registers *registers,
                                              const dragoon_compute estimates[2], const dragoon_ppc_memory *memory);
dragoon_engine *dragoon_ppc_interp_memory_new_ex(const dragoon_options *options, const dragoon_ppc_registers *registers,
                                                 const dragoon_compute estimates[2], const dragoon_ppc_memory *memory,
                                                 const dragoon_interp_options *interp);

/* A field of the condition register as four bits, from less (8) to summary overflow (1), and the other way round. */
uint32_t dragoon_ppc_field(uint64_t field);
uint64_t dragoon_ppc_from_field(uint32_t bits);

/* Where the state structure has the registers of a 64-bit Arm processor, as byte offsets. */
typedef struct dragoon_arm64_registers {
    uint32_t x;         /* uint64_t[31] */
    uint32_t sp;        /* uint64_t */
    uint32_t v;         /* uint64_t[32][2], the lower half first */
    uint32_t flags;     /* uint8_t[4]: negative, zero, carry and overflow, each 0 or 1 */
    uint32_t fpcr;      /* uint32_t */
    uint32_t fpsr;      /* uint32_t */
    uint32_t tpidr;     /* uint64_t: TPIDR_EL0 */
    uint32_t tpidrro;   /* uint64_t: TPIDRRO_EL0 */
    uint32_t exclusive; /* uint64_t: the address of the last exclusive load, or DRAGOON_ARM64_NOTHING */
    uint32_t value;     /* uint64_t[2]: what was there */
} dragoon_arm64_registers;

#define DRAGOON_ARM64_NOTHING UINT64_MAX

/* An engine for such a processor. Its addresses are those of this process, and nothing checks them. Code is only compiled in
 * the 4 GiB from `code` on: dragoon_run comes back with DRAGOON_INTERPRET everywhere else. The host's floating-point unit must
 * round to nearest whenever it is called. `marks` may be NULL: then nothing is noted.
 * The flags are only right where code that follows the calling convention could look at them, so not at a function's start or
 * after it has returned. Code that was made small may break that rule. `passes` tells whether the code at `pc` does, and there
 * the flags are right in both places as well. Its first argument is the options' `user`, any thread may call it, and it
 * must always say the same. NULL if no code does.
 * `data` reads four bytes from the guest's memory, as `fetch` does for its code, or gives false if there is none. It finds the
 * cases of a `switch` in the table that the code reads, so that they are compiled ahead with the rest of the function. It
 * only saves time, so it need not be right. Its first argument is `user` as well, and any thread may call it. May be NULL. */
dragoon_engine *dragoon_arm64_new(const dragoon_options *options, const dragoon_arm64_registers *registers,
                                  const dragoon_marks *marks, uint64_t code, bool (*passes)(void *user, uint64_t pc),
                                  bool (*data)(void *user, uint64_t address, uint32_t *word));

/* What dragoon_arm64_interpret has found. */
typedef enum dragoon_arm64_kind {
    DRAGOON_ARM64_DONE = 0,
    /* `svc` with this number. The pc is behind it. */
    DRAGOON_ARM64_SYSTEM = 1,
    /* `brk` with this number. The pc is still there. */
    DRAGOON_ARM64_BREAK = 2,
    /* The instructions in this line of 64 bytes may be others now. The pc is behind the instruction that says so. */
    DRAGOON_ARM64_CHANGED = 3,
    /* Not done: it is not known, or it reads something that only the emulator has, such as the time. */
    DRAGOON_ARM64_UNKNOWN = 4,
} dragoon_arm64_kind;

typedef struct dragoon_arm64_step {
    uint32_t kind; /* dragoon_arm64_kind */
    uint32_t number;
    uint64_t line;
} dragoon_arm64_step;

/* Runs the instruction `word` at `*pc`, for DRAGOON_INTERPRET. `marks` is as for the engine. */
dragoon_arm64_step dragoon_arm64_interpret(const dragoon_arm64_registers *registers, const dragoon_marks *marks, void *state,
                                           uint64_t *pc, uint32_t word);

/* No thread may use the engine any more. */
void dragoon_free(dragoon_engine *engine);

/* What the state must have at `layout.table`. */
uint64_t *dragoon_table(const dragoon_engine *engine);

/* Has compiled code note where the guest comes by, so that code compiled later has everything else out of the way. That is
 * quicker, because less code goes through the processor's caches. Gives the first of `count` bytes, one for each instruction
 * from `start` on. They say what has run. An emulator can keep them in a file, and put the same ones there the next time. Zero is
 * right for what nobody knows, but noting it takes time. No byte ever changes what the guest does. Dragoon uses the lowest three
 * bits, the others are free. `count` should be no more than 2 GB less the memory for code, or noting takes longer still.
 * Only the first call for an engine counts, and it has to come before anything is compiled. Bytes from a file have to come
 * before the code there is compiled. */
uint8_t *dragoon_seen(const dragoon_engine *engine, uint64_t start, uint64_t count);

/* Runs the guest until something happens that the emulator has to see to. Nothing of the engine is on the stack after that,
 * so the emulator may do anything before it calls this again, or never call it again for this state. */
dragoon_event dragoon_run(const dragoon_engine *engine, void *state);
/* The same, but begins with the guest's own code if there is a hook at the pc. For after DRAGOON_HOOK. */
dragoon_event dragoon_run_original(const dragoon_engine *engine, void *state);

/* Puts a hook at `pc`. dragoon_run then comes back with this reason, which must be neither 0 nor UINT32_MAX. */
void dragoon_hook_stop(const dragoon_engine *engine, uint64_t pc, uint32_t reason);
/* A byte range inside the emulator's state structure, used by dragoon_hook_call_ranges. */
typedef struct dragoon_state_range {
    uint32_t offset;
    uint32_t size;
} dragoon_state_range;

/* Puts a hook at `pc` that calls a function without leaving compiled code. */
void dragoon_hook_call(const dragoon_engine *engine, uint64_t pc, dragoon_replacement function, void *user);
/* Like dragoon_hook_call, declaring which byte ranges of `state` the replacement reads and writes.
 * Backends that keep guest registers cached may sync only overlapping registers around the call.
 * Passing NULL for `reads` or `writes` syncs all registers on that side. */
void dragoon_hook_call_ranges(const dragoon_engine *engine, uint64_t pc, dragoon_replacement function, void *user,
                              const dragoon_state_range *reads, size_t read_count,
                              const dragoon_state_range *writes, size_t write_count);
/* Takes the hook away. */
void dragoon_unhook(const dragoon_engine *engine, uint64_t pc);

/* Drops all regions with code from this range, because it has changed. Gives their number. */
uint64_t dragoon_invalidate(const dragoon_engine *engine, uint64_t start, uint64_t bytes);
/* Drops only those whose code is not what it was. */
uint64_t dragoon_check(const dragoon_engine *engine, uint64_t start, uint64_t bytes);

/* Compiles regions at these pcs on other threads, and those where these go on. `context` is what the guest will have in the
 * registers that code is compiled for: the 8 quantization registers. NULL for 64-bit Arm. */
void dragoon_precompile(const dragoon_engine *engine, const uint64_t *pcs, size_t count, const uint32_t context[8]);
/* Waits until all of that is done. */
void dragoon_wait(const dragoon_engine *engine);
/* Writes the pcs that the guest or dragoon_precompile wanted regions for, of those that there are now: at most `room` of them
 * and in no order. Gives their number. An emulator can keep them in a file and give them to dragoon_precompile the next
 * time. */
size_t dragoon_regions(const dragoon_engine *engine, uint64_t *pcs, size_t room);

/* Drops all regions. Waits until no thread is in compiled code. */
void dragoon_flush(const dragoon_engine *engine);

dragoon_stats dragoon_get_stats(const dragoon_engine *engine);

/* The first pc of the region with this machine code, or UINT64_MAX. For crash reports. */
uint64_t dragoon_whose(const dragoon_engine *engine, const void *code);

/* Zeroed memory of `size` bytes (a nonzero multiple of 4096) for a 32-bit guarded space starting at `check_value`, surrounded
 * by inaccessible guard pages. Tries to place it below 2 GiB so x86-64 can drop the memory base register, falling back to
 * high memory if that address space is unavailable. */
dragoon_guarded *dragoon_guarded_new(size_t size, uint32_t check_value);
/* The first byte of plain memory. */
uint8_t *dragoon_guarded_start(const dragoon_guarded *memory);
/* The fixed host address below 2 GiB if placed in low memory, or 0 otherwise. */
uint32_t dragoon_guarded_low(const dragoon_guarded *memory);
/* Releases guarded memory. No engine may still use it. */
void dragoon_guarded_free(dragoon_guarded *memory);

/* Zeroed sparse memory of `size` bytes (a multiple of 4096). Untouched pages take no physical memory. Suitable for a 4 GiB
 * dirty-mark table placed directly after the guest state structure. */
dragoon_sparse *dragoon_sparse_new(size_t size);
/* The first byte of sparse memory. */
uint8_t *dragoon_sparse_start(const dragoon_sparse *memory);
/* Releases sparse memory. */
void dragoon_sparse_free(dragoon_sparse *memory);

#ifdef __cplusplus
}
#endif

#endif
