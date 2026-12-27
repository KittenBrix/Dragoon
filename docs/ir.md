# The IR and its contract with the runtime

Step 2 of the [plan](proposal.md#plan), version 0. `crates/dragoon-ir` is its executable form: `verify.rs` checks the
rules and `eval.rs` defines what every operation does. If this text and the evaluator disagree, one of them has a bug.

## An example

`do { r4 += r5; r5 = r3[4]; r3 += 1 } while (r3 != r6)` on a guest with 32-bit registers, big-endian memory and one
cycle per instruction. A test checks that this is exactly what the printer produces.

```
region 0x80001000
b0():
    v17:i32 = get r6
    v19:i32 = get r3
    v20:i32 = get r5
    v21:i32 = get r4
    jump b1(v21, v20, v19)
b1(v0:i32, v1:i32, v3:i32):
    v2:i32 = add v0, v1
    v4:i32 = load.32be [v3 + 16]  exit=s0
    v5:i32 = const 4
    v6:i32 = add v3, v5
    v8:i1 = cmp.ne v6, v17
    tick 4
    branch v8, b2(), b3()
b2():
    poll  exit=s1
    jump b1(v2, v4, v6)
b3():
    leave  exit=s2
s0: pc=0x80001004, cycles+1, r3=v3, r4=v2, r5=v1, others=clean
s1: pc=0x80001000, cycles+0, r3=v6, r4=v2, r5=v4, others=clean
s2: pc=0x80001010, cycles+0, r3=v6, r4=v2, r5=v4, others=clean
```

- **`b0` reads the guest registers once.** Inside the loop they are ordinary values, passed as block parameters.
- **`v4` is the whole load.** If it leaves the fast path, `s0` says how to rebuild the guest state: the pc of the load,
  one cycle that has run but not been added yet, and three registers. `r4` is `v2`, because the addition came first.
- **`others=clean` includes `r6`.** The region never writes it, so the guest state still holds it.

## Regions

A region is a graph of blocks in SSA form with block parameters. A value has type `i1`, `i32`, `i64` or
[`v128`](#vectors).
Every operation has a defined result for every input: shifts take their amount modulo the width, and division by zero
gives a fixed answer (`ir.rs`). A guest that needs something else tests for it first. A condition (`i1`) can only be
combined with `and`, `or` and `xor`, tested for equality, selected and converted. Helpers do not take or return any.

The emulator describes its guest once, as plain data (`guest.rs`):

- **Registers:** name, type and offset in the emulator's state structure. Anything the guest can observe and a region
  can change is a register, except the pc, the pending branch of a delay slot and the cycle counter.
- **Memory spaces:** how to recognize plain memory, where it is, and its dirty and protection tables.
- **Helpers:** functions compiled code may call, with the registers each may change.

### Several entries

A region can have more entries than its own, for places the guest comes back to. `b0` then ends in `enter`, which goes to
the block for the pc. This is `r4 += r5; r4 += 1`, where the guest may also begin with the second instruction:

```
region 0x80001000
b0():
    enter 0x80001000: b1(), 0x80001004: b2()
b1():
    v0:i32 = get r4
    v1:i32 = get r5
    v2:i32 = add v0, v1
    sync  exit=s0
    tick 1
    jump b2()
b2():
    v5:i32 = get r4
    v6:i32 = const 1
    v7:i32 = add v5, v6
    leave  exit=s1
s0: pc=0x80001000, cycles+1, r4=v2, others=clean
s1: pc=0x80001008, cycles+1, r4=v7, others=clean
```

- **An entry's block reads its registers from the guest state,** so other blocks must `sync` before they go there.
- **`shape.rs` chooses the entries:** the code after a call or after an instruction that the emulator runs, loops, and
  blocks where paths join (`join_entries`; an engine that counts no cycles leaves those out unless memory is flat, so that
  merged checks hold across branches). A real game showed that they are [necessary](registers.md#several-entries).
- **If a function is too large, a region has the part right behind its entry,** with both sides of the branches there. That
  keeps regions of one function from having the same code ([why](registers.md#how-large-should-regions-be)).
- **`Function::code` lists the region's guest instructions,** without delay slots, so an emulator knows which code is compiled already.

### What has run

`Function::begins` says for each block which guest code it begins with, its `Spot`: an instruction, or one side of the branch
there. The decoder gives that with `Builder::at` and `Builder::sides`. A backend may put code that has never run out of the
way of the rest. For that, `Function::note` asks about every spot. A block whose spot has not run before gets a `Note`, a bit in
memory that it sets when it runs. A block that only goes on for the one before it, as in an instruction with several blocks, has
the note of that one. Notes never change what the guest does.

### An exchange and a computing helper

`r4 = half(r5)`, then `r4` goes to memory if `r5` is there. `r5` gets what was there:

```
region 0x80001000
b0():
    v0:i32 = get r5
    v1:i32 = compute half(v0)
    v2:i32 = get r3
    v3:i32 = cas.32be [v2], v0 -> v1  exit=s0
    leave  exit=s1
s0: pc=0x80001004, cycles+1, r4=v1, others=clean
s1: pc=0x80001008, cycles+2, r4=v1, r5=v3, others=clean
```

## Floating point

A floating-point value is its IEEE 754 bit pattern: single precision in an `i32`, double precision in an `i64`. So
registers, snapshots and memory need nothing new, and moving a value never changes it.

- **Rounding** is as the emulator has told the processor. That must not change while a region runs. An operation that
  always rounds in one way says so in its name.
- **NaN:** the guest chooses one of two rules (`Guest::nan`).
  - `First`: the result is the first operand that is NaN, made quiet, or else the negative default NaN. That is what
    x86-64 does, so it costs nothing there.
  - `Signaling`: a signaling NaN comes before a quiet one, the number that is added comes before the factors, and the
    default NaN is positive. That is AArch64's rule. On x86-64 every result is then tested for NaN, which is one
    comparison and a jump that is never taken. Only a NaN goes on to a function that finds the right one.
- **Fused multiply-add** rounds once, even from double operands to a single result. That differs from rounding to double
  and then to single, and it is what a guest needs that keeps single numbers in double registers. Subtracting does not
  change a NaN's sign.
- **Conversion to an integer** gives the closest one if the number does not fit, and 0 for NaN.
- **Tiny numbers,** smaller than all normal ones, are ordinary numbers. But an emulator may tell the processor to take
  them for zero, as operands, results or both, and must then do so for its interpreter as well. That must not change
  while a region runs either.
- **Nothing is folded:** no floating-point operation becomes a constant, because only the processor that runs the region
  knows its rounding and what it does with tiny numbers.
- **Copies are exact.** `fwiden` and `fcut` go between single and double precision for guests that keep single numbers in
  double registers, as PowerPC does. No bit of a single number is lost on the way there and back, not even in a tiny
  number or a signaling NaN. The one condition: the processor must not take tiny *operands* for zero.

A guest with other rules has to test for the cases that differ and leave them to the emulator, and likewise for
exceptions. The R4300 decoder does **not** do so yet: it records no exceptions, and it leaves writes to FCR31 that change
how the processor treats tiny numbers to the emulator. That was enough to follow Smash Remix's own path. Conversions to an
integer follow the guest's rounding mode.

## Vectors

A `v128` is 128 bits. Each operation says how it divides them: into lanes of 8, 16, 32 or 64 bits. Lane 0 has the lowest
bits and comes first in memory.

There are few operations, and they are chosen to have one instruction on x86-64 and AArch64, or nearly. A decoder builds
the rest from them. `and`, `or`, `xor` and `select` work on whole vectors.

| | |
| --- | --- |
| `add.8 a, b` and the like | For each pair of lanes: sums, products, minimum, maximum, comparisons (all bits set or none), and floating point |
| `shl.16 a, 3` | Every lane shifted by the same constant |
| `shl.32 a, b`, `shru.32 a, b` | Each lane of `a` shifted by the number in the same lane of `b`, which has no sign. From the width on, the result is zero. Only for lanes of 32 and 64 bits |
| `fma.32 a, b, c` | As above, for each lane |
| `splat`, `extract`, `insert` | A number into all lanes, or out of and into one of them. Small lanes are zero-extended |
| `shuffle PATTERN, a, b` | Each byte is one of the 32 in both vectors, or zero, and the pattern is a constant. The backend knows which patterns have an instruction |
| `lookup a, b` | Each byte of `b` replaced by the byte of `a` with that number, or by zero from 16 on |
| `zext`, `trunc` | A number in the lowest lane with zeros above it, and back |

- **`fmin` is `a < b ? a : b`,** which is not symmetric for NaN and zeros. Guests with their own rules need a few more
  operations around it.
- **A vector access has 16 bytes and is little-endian.** It may start anywhere the space allows. It has no slow path that
  resumes: if it leaves the fast path, the emulator runs the instruction.
- **Helpers take no vectors.** They can read and change those that are guest registers.

Cranelift, which is there only to check the backend, does not support them here. The tests compare with the evaluator
instead, which computes each lane in plain Rust.

## Registers, dirty and clean

The emulator's state structure is the guest state. Inside a region a register is **clean** if the guest state holds its
current value, and **dirty** if it may not.

- All registers are clean at the entry.
- A decoder writes registers through the builder, which makes them dirty. Nothing is stored at that point.
- `get` reads a register from the guest state. It must be clean.
- A register stays dirty until a helper call, a `sync` or an exit brings the state up to date.

So a store to the guest state exists only where an exit needs it, and the backend chooses where to put it.

A decoder can also choose to pass registers between blocks through the guest state. `sync` writes all dirty registers
back, and the builder's `reload` makes a block read its registers with `get`. Every way into such a block must end in a
`sync`. This is the better way so far where [paths join](registers.md).

**A block that only one other goes to needs neither.** The builder's `pass` lets it go on with that one's registers and
pending cycles, as if both were one block. That needs one more condition: the block must know every register that is
dirty by now (`complete`). A block inside a loop may not, as some of them come from the blocks before it. Then it has to
`sync` first. The builder refuses to `pass` otherwise.

## Exits

Every operation that can leave the region names an entry in the exit table, a **snapshot**: the guest pc, the cycles
that have run but are not in the counter, and the value of every register that may be dirty. It describes the state
**before** the guest instruction, so the emulator can always run that instruction itself.

In a delay slot the pc is not enough. The snapshot then also has `next`, where the guest goes after the instruction at
the pc.

| Operation | Leaves when |
| --- | --- |
| `load`, `store` | the access leaves the fast path and the slow path asks to |
| `cas` | the access leaves the fast path. The emulator then runs the instruction itself |
| `guard` | the condition is 0 |
| `check` | something is wrong with memory that several accesses share |
| `check.cycles` | the deadline is closer than this many cycles |
| `poll` | the counter is past the deadline |
| `leave` | always. It ends a block |

After an exit the guest state is exact, unless the emulator opts into dead-register omission (`Builder::live`,
`Function::partial_exits`). When opted in, a decoder may tell the builder which registers later code may still read;
registers outside that set need not be written back at exits or `sync`s (helper calls still write back every dirty
register). The emulator promises that nothing observes the omitted dead registers — neither slow paths, nor hooks, nor
code after the region, nor a self-modifying store that rewrites upcoming instructions of the same region.
Calling-convention rules that treat scratch registers as dead at calls or returns belong outside `dragoon-ir` in the
guest decoder and are off by default: enabling them is an explicit exception to "every way of running a guest gives the
same state", and tests may ignore only the registers those rules name as dead.

`leave` also says why: `jump`, `call` with the expected return address, `return`, or `stop` with a reason for the
emulator. The first three are hints for prediction. Treating all of them as `jump` is always correct.

## Memory

An access takes the fast path if it is naturally aligned and `address & check_mask == check_value`. It then touches host
memory at `address & offset_mask`. A store also needs a zero protection entry, and sets its dirty entry to 1. Byte order
belongs to the access, so one guest may use both. The two tables are in the emulator's state structure or, if several
cores share the memory, at a fixed distance from it. [Flat memory](#flat-memory) has its dirty table at a place of its own.

A dirty entry can stand for some more bytes behind its own (`beyond`). Then a small store needs one mark, wherever it starts,
and so do several stores close together. Whoever reads the marks has to look at that part of the next entry's memory too.

Everything else goes to the emulator's **slow path**, which receives the exact state from the snapshot and either:

- **resumes**, giving the loaded value. It may change memory, add cycles or move the deadline, but not registers or the
  pc. Compiled code must therefore reload the counter and the deadline.
- **leaves**. It may then change anything, for example to raise a guest exception.

Guest accesses happen exactly as written: no pass may reorder, merge, split or drop them. One guest core would not
notice most such changes, but [several cores](memory-ordering.md) would.

Devices see exact cycle counts, because the snapshot's pending cycles are in the counter while they run.

### Exchanges

`cas` writes a value only if another one is there, and gives what was there. No other thread can come in between, so it is
what guests with several cores build their locks from. It must be aligned, also in spaces where other accesses need not
be, and marks its dirty entry even if it writes nothing. There is no slow path that resumes: these are rare in memory that
is not plain, so the emulator runs the instruction.

### Open spaces

A space can let accesses start anywhere (`unaligned`). A store then looks at the entries of both its first and its last
byte, and marks them, unless the first one stands for all of it. Such an access reads on in host memory, even where the guest's addresses go round to the start. So the
emulator must have 7 more bytes behind plain memory, and one more entry behind each table.

If in addition no address needs a check, the space is **open**: `address & offset_mask` is always somewhere in its window.
Devices and unused addresses are then a matter of the tables. Stores to them take the slow path because their entries are
protected, and loads read whatever the emulator put there.

**A margin saves an instruction per access.** `address + offset` may go past the end of the addresses, and then it means one
at the other end. So compiled code adds the two and drops the carry before it touches memory. With `margin`, the emulator
says that it need not, for up to 64 KiB (`MARGIN`) on both sides: either host memory shows the other end there, or no guest
does this. Only an open space with all 32-bit addresses can have one.

### Flat memory

An emulator may give the guest its own addresses, as some do for a 64-bit guest whose programs can lie anywhere. That is an
open space where `offset_mask` has all bits set. An access is then a single instruction, without checks. An address like
`base + (index << 3) + 16` is part of it.

Wrong addresses fault. There is no protection table, so changed code must be noticed in another way, such as the guest's own
instructions for that.

**It can have dirty marks,** for savestates. As addresses may be anywhere, the table has a fixed place in the lower 2 GiB of
the emulator's memory (`Base::Zero`): the entry is at `offset + (address >> shift)`. The entry for address 0 may lie below
that, where nothing is. The emulator must have entries for all addresses the guest writes to and one more on each side, as a
merged check can mark an entry that only a neighboring store would need. A mark costs a store three more instructions.

### Fences

`fence` keeps all accesses before it in order with those after it, for other threads. Ordinary accesses have the order that
the host gives them. See [memory-ordering.md](memory-ordering.md).

### Merged checks

Most accesses go through few registers with small offsets, so one `check` can stand for many. `checks.rs` puts them in,
if the emulator asks for it:

- **`check.address`** says that a range around a register is plain memory and starts at a multiple of the alignment.
- **`check.tables`** says that such a range is unprotected, and marks it dirty. In flat memory it only marks, and never
  leaves.

An access that a check covers is *known*. It has no check of its own, and no exit either once both are established. The
accesses themselves stay where they are. Offsets of 1 GiB and more never share a check.

A check goes before the first access of its group and covers those it dominates. **If it fails, nothing has happened
yet,** and the region leaves with an exact state. The emulator then goes on at the same pc in a region that has not been
through this pass, or interprets. There every access takes its normal path, so device accesses and faults stay exact.
If a check at some pc fails repeatedly, the emulator may ask `checks::merge` (via `own`) to leave accesses at that pc and
others sharing its base unmerged when recompiling, so repeated device or slow-path accesses stay in compiled code.

This needs three promises from the emulator, because a check speaks for later accesses:

- **Plain memory stays plain** while a region runs.
- **Nothing becomes protected** while a region runs. Protect code before compiling it, outside of any region. With
  several cores this takes [more care](#what-the-emulator-must-do).
- **Nobody takes back a dirty mark while a region runs.** This includes handlers and helpers that return to the region. If
  another thread wants to take marks back while the guest runs, it clears them, waits until every guest thread has been
  outside of its region since, and only then reads the memory.

Dirty marks may come a little early, and may cover a little more than was written. That is safe for rollback and for
finding changed code, which both only need every written page to be marked.

Only a space whose plain memory is one piece without mirrors, of a power-of-two size up to 4 GiB, can have checks. An open
space needs only `check.tables`, for a range no longer than an entry. **The last protection entry of an open space must never be 0,** because that is what stops
a range from going past the window's end.

### Store-to-load forwarding (`forward.rs`)

When the emulator promises that no other thread or device modifies plain memory while a region runs (`Config::isolated`,
`isolated` in C — true for single-core guests, taking turns, or rounds between polls:
[memory-ordering.md](memory-ordering.md)), `forward::forward` may run after `checks::merge`.

- **All stores stay in place.** Guest memory contents, dirty marks and rollback snapshots do not change.
- **Only `known fast` loads in a single-piece space without mirrors are rewritten** (or, with `forward::forward_guarded`,
  unprotected `known address`/`known marked` accesses in a guarded space where faulting accesses leave without resuming):
  - Within a basic block, a load contained inside a recent fast store is forwarded directly in registers (exact
    reloads and wide-to-narrow slices).
  - A 64-bit load overlapping one or both 32-bit stores in the block is replaced by combining the stored values (loading any
    untracked half with a non-overlapping 32-bit load of the same `known` level).
  - Across blocks, a 64-bit load whose `(space, root, offset)` or `offset + 4` was written by a 32-bit fast store in the
    same region is split into two 32-bit loads of the same `known` level so hardware store-to-load forwarding succeeds
    without stalling.
- **Slow loads, non-fast stores, calls, `cas`, `fence` and `poll`** clear the tracked store window.

### Guarded spaces

Even a merged check costs time, and it almost always says yes. The emulator can let the processor find the wrong
addresses instead, by setting `guarded`. **It is off by default, and it changes only the speed, never a result.**

The emulator promises that **touching anything near plain memory faults**, from 6 GiB (`REACH`) before its start to 6 GiB
after it, except plain memory itself. It sends such a fault to the access's exit, and from there everything is as if a
check had failed: the slow path receives the exact state, and resumes or leaves.

`checks.rs` then asks less:

| What it knows about the base register | What it asks |
| --- | --- |
| Nothing | `check.near`: is it a sign-extended 32-bit number, and is the range aligned? |
| It is such a number, as after any 32-bit MIPS instruction (`signed.rs`) | `check.align`: is the range aligned? |
| The same, and all accesses are bytes | Nothing |

- **Why this is enough:** two sign-extended 32-bit numbers are less than 4 GiB apart. With small offsets, the address is
  either in plain memory or in the guarded part around it.
- **Known accesses keep their exits,** because they may fault: loads and stores as `known address`, or stores whose
  tables are done as `known marked`. Constant addresses are decided when compiling, so they never fault.
- **An access with a check of its own** never faults. It works as in any other space.

This takes more from the emulator:

- **A space that fits:** 64-bit addresses whose plain memory is one piece starting at a sign-extended 32-bit number, or
  32-bit addresses whose plain memory is one piece (`Space::piece`) starting at `<= 0x8000_0000`; in both cases
  `check_value & offset_mask == 0` and tables live in the state structure (`Base::State`), so not shared by several cores.
  For 32-bit spaces, every base is already in `[0, 2^32)`, so `checks.rs` needs no `check.near` (only `check.align` when
  `!unaligned`).
- **Tables for all 4 GiB of addresses,** plus one more entry. A check of the tables may look at and mark the entries of
  wrong addresses before the access faults. What those say does not matter. With lines of 1 KiB that is 4 MiB per table,
  of which only the touched pages take memory.
- **A handler for faults.** `dragoon_runtime::faults::catch` installs one on x86-64 Linux and Windows, and `Guarded` reserves the
  memory (`Guarded::for_32bit` can also place a 32-bit space below 2 GiB while guarding the entire reachable positive
  range, letting x86-64 drop the memory base register and use short addressing). An emulator with a handler of its own asks
  `faults::recover` where to go on.
- **Learning from faults.** A fault takes about 50 times as long as an ordinary slow path. So once an access has faulted,
  the emulator should compile its region again and tell `merge` that this pc needs a check of its own. After that the
  access is about as fast as in any other space. (`dragoon-engine` does this automatically on the first `Why::Fault`.)

## Cycles and polls

`tick` adds to the cycle counter. The builder adds up cycles within a block and places one `tick` at its end; exits
before that carry the difference.

`poll` is where a region gives control back for events and rollback. Two rules keep every way of running
the guest in step:

1. **The guest's path decides where polls are**, for example every backward branch. The interpreter polls at the same
   points. Region boundaries, compile levels and links never add or remove one.
2. **Events happen at polls.** An interrupt or a transfer by a device waits for the next poll, whichever way the guest
   is running.

**Another thread** can make a region leave at its next poll by setting a byte in the state (`Layout::stop`). The emulator
clears it and goes on. When that happens depends on timing, so it must not change what the guest sees.

**Without counting:** if the emulator has no use for the cycles, `polls::uncount` takes every `tick` and all pending cycles
out. Polls stay only to ask whether another thread wants the guest to stop. If the backend asks there anyway when leaving
a region, polls before a region's end and polls that are not needed to break a loop go as well, while every loop still
keeps a poll.

Every loop must contain a poll. The verifier rejects a region without one. Loops through several regions are up to the
decoder: every guest loop must poll.

### Merged polls

Events are rare, so one question at the region's entry can stand for its polls. `polls.rs` asks it, if the emulator wants
that: **`check.cycles N`** says that the counter can grow by N without passing the deadline. N is the most that any path
adds before the last poll it covers. If that holds, those polls would do nothing, so they are gone.

- **It fails like a merged check:** nothing has happened yet, and the emulator goes on in a region that has not been
  through this pass. There every poll is in its place, so events still happen at the same points.
- **A region with several entries stays as it is.** It would need a check for each of them.
- **It covers no loops and nothing after them or after a helper call,** because nobody knows how many cycles those add.
- **It needs one more promise:** a slow path that adds cycles or brings the deadline nearer **leaves** instead of
  resuming, before it has done anything. The emulator then runs that instruction itself.
- **A stop request** from another thread is seen at the region's entry, not at the polls that are gone.

## Helpers

`call` brings the guest state up to date from its snapshot, then calls. The helper may read every register, add cycles,
move the deadline and change memory. It may change only the registers it declares, which are then read again with `get`.
A helper cannot leave the region. If it may need to, it returns a number, which a `cmp` and a `guard` test.

`compute` calls a helper that only computes something from its arguments, such as a reciprocal estimate from a table. It
gets no state and must not change anything, so nothing is written back for it, and a result that nobody uses needs no
call.

## Assumptions

`assume key == value` is a constant that holds only for now, such as a mode bit. Keys and values belong to the emulator.
The compiled region lists what it assumed. The emulator must not enter the region while any of it is false, and must end
the region at any instruction that could change it. Regions go to each other without asking, so **only link regions with
the same assumptions.** An emulator with a mode bit needs a table of links for each value of it.

The R4300 decoder uses one for the floating-point unit's mode, which most games set once.

## What the emulator must do

1. Enter a region only at one of its entries, with an exact guest state and its assumptions true.
2. Discard a region when its guest code changes. A guest store that changes compiled code must **leave** from its slow
   path, never resume. The emulator then runs the store itself and continues in fresh code, exactly as an interpreter
   would. Protection entries send such stores to the slow path. Stores that only share a page with code may resume.
   If regions jump to each other, a region must also be unlinked before it stops being valid.
3. Keep the slow path and helper rules above, and the promises for merged checks and merged polls if it uses them.
4. Interpret with the same results, cycle counts and polls. That includes an instruction that a slow path has run before it
   leaves: an event that is due still waits for the next poll.

**If several cores share compiled code,** each on its own thread, there are three more:

5. Before code changes, get every core out of compiled code: ask with the stop byte, then wait. Only then change the code
   and unlink its regions.
6. Before reading code to compile it, protect its page, **then wait until every core has been out of compiled code once.**
   Without that wait, a core may have looked at the page's entry just before it was protected, and store just after the
   code was read. A merged check makes that gap as long as a region, with slow devices in between. No core may read the
   page's code until the wait is over, even if it finds the page protected already.
7. Unlinking alone needs neither. A link is one 64-bit entry that is read once, or a jump whose distance is changed with
   one store, so it can change while others run. But they may still go to the old region a moment later, so keep its
   memory until all of them have left. Only one thread at a time may change links.

## Rules the verifier checks

- Every block is reachable, and nothing jumps to the first block.
- Only the first block ends in `enter`. Nothing in it can leave, the first entry is the region's own, and no pc is there
  twice.
- Every value is defined once, before its uses, with matching types.
- Snapshots list registers in order. When `partial_exits` is false, a register listed in one snapshot appears in every
  later one until a helper call or a `sync`. When `partial_exits` is true, omitted registers stay dirty across a `sync`
  that did not write them.
- `get` never reads a register that may be dirty.
- `poll` and `check.cycles` have no pending cycles.
- Every loop polls.
- Only a space that fits is guarded, and only there are `check.align`, `check.near` and `known marked`.

The verifier cannot tell that a snapshot forgot a register that no earlier one listed. The random tests catch that.

## Size

A region grows in step with its guest code: each guest instruction adds a bounded number of instructions and register
maps, and each join adds at most one parameter per guest register. Removing redundant parameters stops after a fixed
number of rounds. What is left over is correct, only slower.

## Not tested yet

The toy guest in `tests/toy` covers everything except delay slots, which the MIPS programs in `dragoon-mips` have, and
changing code and several cores, which the PowerPC programs in `dragoon-ppc` have. [Greedent64](greedent64.md) runs real
games with it, but on one core and without guarded spaces or merged polls.

## Not in version 0

- **Floating-point exceptions.** See [ppc.md](ppc.md#what-is-still-missing-for-poyo).
- **Carry and overflow.** Decoders compute them with ordinary operations so far.
- **Entry and link convention.** Each backend has its own. See [decisions.md](decisions.md#one-entry-convention).
- **Memory order between cores** on hosts weaker than x86-64. See [memory-ordering.md](memory-ordering.md).
- **Registers carried across links.** An optional experiment.
- **The C API.** `guest.rs` and the tables hold only plain data, ready for it.
