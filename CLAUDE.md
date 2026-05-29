# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project

A GF180MCU migration of the WilliamZhang20 TPUv2 design for Tiny Tapeout (2026). Top module `tt_um_tpu` (one `1x2` tile, 30 MHz, `CLOCK_PERIOD=33.33` ns) implements a 2×2 systolic FP8 matrix multiplier with BF16 accumulation/output. Originally based on commit `3716f15e` of the upstream TPUv2; clock was reduced from the upstream value to meet GF's process timing.

## Build / test commands

The Verilog `src/` files are byte-identity invariant — no inline `// verilator_*` pragmas. All lint and coverage policy is set externally via `test/verilator_config.vlt` and `test/coverage_waivers.txt`.

Cocotb-based simulation lives entirely under `test/` (Makefile is the single entry point — `test/requirements.txt` pins `cocotb==2.0.1`, `numpy==2.1.3`, `torch==2.9.0+cpu` on Linux, plain `torch==2.9.0` elsewhere). Invoke from `test/`:

```sh
make tests              # runs test-mac + test-nn + test-top under Icarus
make test-mac           # PE.v + normalize_fp.v MAC precision (tb in test/mac/)
make test-top           # full tt_um_tpu functional matmul (tb in test/tpu/)
make test-nn            # MNIST inference through tpu_torch (~160s wall clock)
make -B GATES=yes       # gate-level sim — requires gate_level_netlist.v copied in
```

Single cocotb test: `make test-top COCOTB_TEST_FILTER=test_matmul_faster_matches_reference` (cocotb 2.0 syntax). Waves land under `test/{mac,tpu}/wave/*.vcd`, timestamped by Eastern-time `TIMESTAMP`.

Coverage is **Verilator-only** (Icarus stays the authoritative functional sim):

```sh
export VIRTUAL_ENV=$(pwd)/../.venv   # cocotb VPI loader requires this set
export PATH="$VIRTUAL_ENV/bin:$PATH"
make test-coverage                   # coverage-mac + coverage-top + merge + summary
make coverage-clean                  # cov_build/ and coverage_summary.txt only
```

Coverage artifacts go to `test/cov_build/` (deliberately outside the `sim_build*` glob so `make clean` never wipes them). The summary at `test/coverage_summary.txt` enforces per-file thresholds via `scripts/cov_summary.py`: line ≥ 90, toggle ≥ 90, branch ≥ 80. Structural waivers (file:line + rationale) live in `test/coverage_waivers.txt` and require Architect review.

## Architecture

Datapath (see `src/tpu.v`):

```
ui_in (8b) → memory ─┬→ weights {0..3} ─┐
                     └→ inputs  {0..3} ─┤  → systolic_array_2x2 → outputs[0..3] (16b BF16)
                                        │       (PE × 4 + normalize_fp)
control_unit ─ mem_addr, clear, a/b_sel ┘                                   │
uio_in (control) ──────────────────────────────────────────────────────────┘
                                                                            ▼
                                  uo_out (high byte → low byte per cycle, mem_addr 0..7)
```

Key invariants — break any of these and silicon is dead:

- **Pin direction.** `uio_oe` and `uio_out` are **permanently 0**. `uio[0..6]` are control inputs only; `uio[7]` is unused. All 16-bit BF16 results stream byte-by-byte on `uo_out` (`mem_addr` 0..7 picks high/low of `outputs[0..3]`, with `tail_hold` buffering the last low byte). The original upstream design tri-stated `uio` to emit data and hit a real bus-direction conflict on silicon; the testbench `test/tpu/tb.v` exposes a pad mirror `uio_in_eff = (uio_oe & uio_out) | (~uio_oe & uio_in)` and `reset_dut` asserts `uio_oe == 0` so any regression to bidirectional uio is caught at test entry. See `docs/pin_direction_fix.md` for the full history.
- **Reserved control bits.** `uio[5] STATION_WEIGHTS` and `uio[6] LOAD_WEIGHTS` are accepted at the port for protocol compatibility but no longer steer the FSM (`control_unit.v` sinks them via `_unused_cu`). The old stationary-weight fast path was removed when the pin-direction conflict was fixed; stationary tests now cache weights Python-side and reuse the normal-mode load/read. Don't reintroduce a stationary FSM branch without redesigning the pin map.
- **Wrap unification.** `mem_addr` wraps `7 → 0` for both matmul and hadamard modes — one 8-entry mux serializes all four BF16 results.

`control_unit.v` is a tiny FSM: `mmu_cycle` indexes the three systolic-feed stages (`a/b_sel ∈ {0,1,2}`, where 2 means "drive 0" to flush). `clear = (mmu_cycle == 0)`. On `enable=0` everything resets to 0. `transpose` swaps `input1`/`input2` on the b-feed; `elemwise` (uio[3]) overrides the systolic feeds with parallel hadamard inputs and forces `clear`.

`normalize_fp.v` converts the 18-bit signed integer accumulator (`int18_to_bf16_lzd`) to BF16. The exponent envelope is bounded `[119, 136]` ⊂ `[1, 254]`, so the under/overflow branches at lines 33–36 are **structurally unreachable** and waived in `coverage_waivers.txt`. If you widen the accumulator or change `FRAC_BITS`, the envelope and the waivers both have to be revisited.

## Test layout

- `test/mac/` — testbench for one PE + normalize_fp (FP8 multiplication precision sweep, error heatmap at `test/fp8_multiplication_error_heatmap.png`).
- `test/tpu/` — full chip cocotb tests (`test_tpu.py` functional matmul, `train_mnist_net.py` end-to-end MNIST, `torch_backend.py` reference model). Stationary tests use the in-Python `_stationary_weights_cache` shim — there is no hardware stationary path.
- `test/scripts/cov_summary.py` — applies waivers and enforces per-file thresholds; called by `test-coverage`.
- `test/verilator_config.vlt` — Verilator lint suppressions (master); `coverage_waivers.txt`'s "Lint Notes" section is an audit-friendly mirror. If they drift, the `.vlt` wins.

## When editing `src/*.v`

- Update `info.yaml`'s `source_files` and `test/Makefile`'s `PROJECT_SOURCES` together.
- Keep files byte-identical to lint-clean Verilog — push waivers into `verilator_config.vlt` / `coverage_waivers.txt`, never inline.
- Don't touch `src/config.json` unless you understand the LibreLane flow (target density, clock period, hold margins, IO geometry — comments inside spell out what's safe).
- Re-run `make test-coverage` after any RTL change; structural-waivered lines must stay structurally unreachable.

## CI

`.github/workflows/{test,gds,docs,fpga}.yaml` cover RTL tests, ASIC hardening through LibreLane, datasheet rendering, and FPGA builds respectively. Status badges sit at the top of `README.md`.
