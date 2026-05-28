# Test Suite for TPU

This folder contains all code used to interface with the hardware in simulation, primarily for pre-silicon verification.

It uses [cocotb](https://docs.cocotb.org/en/stable/) to drive the Device-Under-Test (DUT) and check the outputs.
See below to get started or for more information, check the [website](https://tinytapeout.com/hdl/testing/).

## Setting up

1. Edit [Makefile](Makefile) and modify `PROJECT_SOURCES` to point to your Verilog files.
2. Edit [tb.v](tb.v) and replace `tt_um_example` with your module name.

## How to run

To run the RTL simulation:

```sh
make -B
```

To run gatelevel simulation, first harden your project and copy `../runs/wokwi/results/final/verilog/gl/{your_module_name}.v` to `gate_level_netlist.v`.

Then run:

```sh
make -B GATES=yes
```

If you wish to save the waveform in VCD format instead of FST format, edit tb.v to use `$dumpfile("tb.vcd");` and then run:

```sh
make -B FST=
```

This will generate `tb.vcd` instead of `tb.fst`.

## Coverage (Verilator-only)

Icarus stays the authoritative functional sim. Verilator + `--coverage` is used
ONLY for collecting line/toggle/branch coverage on `src/*.v`. Run:

```sh
export VIRTUAL_ENV=$(pwd)/../.venv     # cocotb VPI loader needs this
export PATH="$VIRTUAL_ENV/bin:$PATH"
make test-coverage                     # full pipeline: coverage-mac, coverage-top, merge, summary
```

Sub-targets are individually runnable for failure isolation:

```sh
make coverage-mac       # PE.v + normalize_fp.v under Verilator
make coverage-top       # full tt_um_tpu under Verilator
```

Artifacts land in `test/cov_build/` (outside `sim_build*`, preserved across
Icarus invocations). The summary lands at `test/coverage_summary.txt` with
three columns per file: line% / toggle% / branch%. Per-file thresholds enforced
by `scripts/cov_summary.py`: line >= 90, toggle >= 90, branch >= 80.

Structural waivers live in `test/coverage_waivers.txt` (file:line format with
written rationale). Verilator lint suppressions live in
`test/verilator_config.vlt` and are mirrored in the waiver file's "Lint Notes"
section. `src/*.v` must stay byte-identical — no inline pragmas.

To clean coverage artifacts only: `make coverage-clean`.

## How to view the waveform file

Using GTKWave

```sh
gtkwave tb.fst tb.gtkw
```

Using Surfer

```sh
surfer tb.fst
```
