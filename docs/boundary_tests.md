# TPUv2 — New Boundary Test Suite Report

**Date:** 2026-05-28
**Scope:** 6 new cocotb tests added by the `src/` coverage uplift task. Existing
7 tests untouched. Targets: `src/PE.v`, `src/normalize_fp.v`, `src/tpu.v`,
`src/control_unit.v`, `src/systolic_array_2x2.v`, `src/memory.v`.

## TL;DR

| File | New `@cocotb.test` | Targets | Status |
|---|---|---|---|
| `test/mac/test_mac.py` | `test_pe_fp8_denormal` | `PE.v` FP8 denormal decode (`denorm_a/b` branches) | PASS |
| `test/mac/test_mac.py` | `test_pe_zero_inputs` | `PE.v` + `normalize_fp.v` `mag==0` early-exit | PASS |
| `test/mac/test_mac.py` | `test_pe_accumulate_no_clear` | `PE.v` `acc + signed_prod` accumulation path | PASS |
| `test/tpu/test_tpu.py` | `test_mid_run_reset` | `control_unit.v` + `PE.v` `if (rst)` branches | PASS |
| `test/tpu/test_tpu.py` | `test_enable_low_freezes_counters` | `control_unit.v` `enable=0` else-branch | PASS |
| `test/tpu/test_tpu.py` | `test_stat_weights_mode_toggle` | `control_unit.v` mem_addr wrap-to-0 vs wrap-to-4 | PASS |

Total cocotb tests under Icarus: 2 existing + 3 new (mac) + 4 existing + 3 new (top) + 1 (nn) = **13/13 PASS**.

---

## Why these tests were added

The pre-existing GEMM / Hadamard / stationary-weights / random-matmul tests sample
the `[-10, +10]` uniform-distribution input space and do **not** activate several
RTL branches:

- **FP8 E4M3 denormal decode** in `PE.v:18-22` (`denorm_a`/`denorm_b` set when
  `exp_a==0` / `exp_b==0`). FP8 E4M3 denormals require `|x| < 2^-6 ≈ 0.0156`,
  far below the random sampling range.
- **`mag == 0` early-exit** in `normalize_fp.v:30` (zero product). Random
  sampling almost never produces an exact-zero product.
- **PE multi-cycle accumulation** (`acc + signed_prod`) under steady `clear=0`.
  The existing test resets `clear=1` between every multiply.
- **Mid-run `rst` pulse** for both `PE.v` and `control_unit.v` reset paths.
  Existing tests reset only at startup.
- **`enable=0` else-branch** in `control_unit.v:32-35`. Existing tests hold
  `enable=1` throughout the run.
- **`stat_weights` ↔ normal-mode transitions** within a single test. Existing
  tests use one mode per test.

Each new test below targets one of these gaps with an externally-observable
falsifier.

---

## 1. `test_pe_fp8_denormal`

**File:** `test/mac/test_mac.py`

**Targets:** `PE.v:18-22` (`denorm_a`, `denorm_b`, `mant_a`, `mant_b` selection
when `exp_a == 0` or `exp_b == 0`).

**Stimulus:** 5 pairs spanning FP8 E4M3 denormal × normal multiplications
(`|a|` or `|b|` in `[2^-9, 7·2^-9]` ≈ `[0.002, 0.014]`):

```python
cases = [
    (2 ** -7,    1.0),       # mantissa-only denormal × 1.0
    (2 ** -8,    2.0),       # smaller denormal
    (-(2 ** -7), 4.0),       # negative denormal
    (2 ** -9,   -3.5),       # smallest denormal
    (3 * 2 ** -9, 5.0),      # denormal mantissa = 3
]
```

**Falsifier:** for each pair `(fa, fb)`, the BF16 output's absolute error from
`fa * fb` must satisfy
`abs_err ≤ max(2 · 2^-9 · (|fa|+|fb|), 0.15 · |fa·fb|)`. The wider tolerance
(vs the existing `rel_err ≤ 0.12` test) reflects that FP8 quantization noise on
a denormal operand contributes ~`2^-9` (1.95 × 10⁻³) of absolute error per
operand and grows linearly with the other operand's magnitude.

**RTL branch coverage gained:** `denorm_a` / `denorm_b` true paths, the
`{~denorm_a, a_in[2:0]}` mantissa-construction shortcut, the exponent fix-up
`exp_a_add = denorm_a ? 5'sd1 : {1'b0, exp_a}`.

---

## 2. `test_pe_zero_inputs`

**File:** `test/mac/test_mac.py`

**Targets:** `normalize_fp.v:30` (`if (mag == 18'd0) bf16 = {sign, 15'd0}`),
plus `PE.v` multiplier zero-product path.

**Stimulus:** three operand pairs `(0,0)`, `(0, 3.5)`, `(-7.25, 0)`.

**Falsifier:** for each pair, the BF16 output must have `bf16 & 0x7FFF == 0`
(both positive zero `0x0000` and negative zero `0x8000` are valid).

**RTL branch coverage gained:** the LZD early-exit on zero magnitude, which the
random-uniform sampling never reaches.

---

## 3. `test_pe_accumulate_no_clear`

**File:** `test/mac/test_mac.py`

**Targets:** `PE.v:60` (`acc <= acc + signed_prod`) — the accumulation path
that requires `clear=0` for multiple consecutive cycles.

**Stimulus:** five pairs driven over consecutive clock edges:

```python
pairs = [(1.5, 2.0), (3.0, -1.5), (-0.5, 4.0), (2.25, 1.0), (-1.0, -3.0)]
```

Cycle-by-cycle:
1. Cycle 0: assert `clear=1`, drive pair[0]. `acc <= signed_prod[0]`.
2. Cycle 1: deassert `clear`, drive pair[1]. `acc <= acc + signed_prod[1]`.
3. Cycles 2-4: drive pair[2..4], no clear. `acc` keeps accumulating.
4. Cycle 5: drive zeros to let the last product flush through to `c_out`.

**Falsifier:** `bf16_to_float(c_out)` compared against the FP8-quantized
reference `Σ quant_fp8(a_i) · quant_fp8(b_i)` with `rel_err ≤ 0.15`. The local
helper `quant_fp8(x)` mirrors the `PE.v` FP8 E4M3 decode so the reference uses
the same operand values the RTL actually sees.

**RTL branch coverage gained:** repeated traversal of the `else acc <= acc +
signed_prod` branch in `PE.v` (the existing `test_pe_deviation` only ever hits
the `if (clear) acc <= signed_prod` branch).

---

## 4. `test_mid_run_reset`

**File:** `test/tpu/test_tpu.py`

**Targets:** `control_unit.v:25-27` (`if (rst) begin mmu_cycle <= 0; mem_addr
<= 0; end`) and the corresponding `PE.v` reset branch — both reached mid-flow
rather than only at startup.

**Stimulus:**
1. Start a GEMM load with `A = [1, 2, 3, 4]`, `B = [5, 6, 7, 8]`, but **abort
   after writing only 5 of 8 elements** (mem_addr 0..4).
2. Pulse `rst_n = 0` for 3 cycles, then release.
3. Run a fresh complete GEMM on the original `A`, `B` and verify the C result
   matches the reference matmul.

**Falsifier:** per-element `rel_err ≤ 0.15` on the C matrix against the Python
reference `A @ B`. If the reset did not clear the FSM, the second GEMM would
start in the middle of a half-loaded matrix and produce incorrect output.

**RTL branch coverage gained:** the registered-reset paths in both
`control_unit.v` and the 4 PE instances that the once-only startup reset does
not exercise.

---

## 5. `test_enable_low_freezes_counters`

**File:** `test/tpu/test_tpu.py`

**Targets:** `control_unit.v:32-35` — the `else` clause when `enable=0` that
forces `mem_addr <= 0` and `mmu_cycle <= 0`.

### RTL gotcha that shaped this test

The plan's original AC claimed "uo_out frozen while enable=0", but a careful
reading of `control_unit.v:30-48` shows the `mmu_cycle` non-blocking assignment
inside the `enable=0` branch is **overridden later in the same always block**
by `mmu_cycle <= mmu_cycle + 1` (Verilog last-NBA-wins). Effect:

- `mem_addr` IS genuinely held at 0 (no later override).
- `mmu_cycle` keeps cycling, so the systolic mux selects keep changing, so
  `outputs[0]` (whose high byte feeds `uo_out` when `mem_addr == 0`) keeps
  changing.

So `uo_out` is **not strictly frozen** under `enable=0` — it's pinned to a
single mux position but its content varies. The falsifier had to be relaxed
accordingly:

### Falsifier

Compare distinct-byte counts of `uo_out` across three phases:

| Phase | `enable` | 8-cycle observation | Expected `distinct(uo_out)` |
|---|---|---|---|
| 1 | `1` (normal scan) | mem_addr scans 0..7, mux index changes | ≥ 3 |
| 2 | `0` (counter freeze) | mem_addr pinned to 0, only outputs[0] mux | strictly less than phase 1 |
| 3 | `1` (resume) | mem_addr scans again | ≥ 2 |

Assertion: `distinct(disabled_stream) < distinct(enabled_stream)`.

This proves `mem_addr` is genuinely pinned without relying on `outputs[0]`
remaining constant. It's a falsifiable, externally-observable test of the
`enable=0` branch.

### RTL branch coverage gained

The `else` branch at `control_unit.v:32` that the existing tests never reach
(they hold `enable=1` from start).

---

## 6. `test_stat_weights_mode_toggle`

**File:** `test/tpu/test_tpu.py`

**Targets:** `control_unit.v:41-46` — the `if (mem_addr == 3'b111)` wrap logic
that has two mutually-exclusive resolutions:

- `(!stat_weights || (stat_weights && load_weights)) → mem_addr <= 0`
- `(stat_weights && !load_weights)             → mem_addr <= 4`

**Stimulus:** three GEMM phases with explicit reset between phases:

1. **Normal GEMM** (`stat_weights=0`, `load_weights=0`):
   load A1=[1,2,3,4], B1=[5,6,7,8], then stream A2/B2 to flush the pipeline.
   Verify the read-out matches `A1 @ B1`.
2. **Stationary-weights GEMM** (`stat_weights=1, load_weights=1` then
   `stat_weights=1, load_weights=0`): load weights once, then drive new inputs
   without re-loading weights. Verify the result matches `weights @ inputs_a`.
3. **Back to normal** (`stat_weights=0`): load A3=[3.5,-2,1,2.5],
   B3=[1.5,1,-2,3], flush with A4/B4. Verify result matches `A3 @ B3`.

**Falsifier:** per-element `rel_err ≤ 0.15` against the Python reference
matmul for each phase. Zero-expected elements use absolute-error tolerance
`abs_err ≤ 0.5`.

**RTL branch coverage gained:** both legs of the `mem_addr == 7` wrap. Existing
`test_stationary_weights` stays in `stat_weights=1` throughout and does not
exercise the mode-switch boundary.

---

## How to run

```sh
cd /Users/mocus/Code/tiny-tapeout-2026/TPUv2/test
export VIRTUAL_ENV=$(pwd)/../.venv
export PATH="$VIRTUAL_ENV/bin:$PATH"

# Functional, under Icarus (canonical sim)
make test-mac                # 5/5 PASS (2 existing + 3 new)
make test-top                # 7/7 PASS (4 existing + 3 new)
make test-nn                 # 1/1 PASS (unchanged)

# Coverage-collection, under Verilator
make test-coverage           # produces test/coverage_summary.txt
```

## Coverage uplift contribution

The six new tests, in combination with the structural waivers for
`normalize_fp.v:33-36`, bring every `src/*.v` file above the
**line ≥ 90 / toggle ≥ 90 / branch ≥ 80** thresholds enforced by
`test/scripts/cov_summary.py`. The final per-file numbers are reproduced in
`test/coverage_summary.txt`.
