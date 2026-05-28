# Makefile
# See https://docs.cocotb.org/en/stable/quickstart.html for more info

# defaults
SIM ?= icarus
TOPLEVEL_LANG ?= verilog
SRC_DIR = $(PWD)/../src

TIMESTAMP = $(shell TZ=US/Eastern date +%Y%m%d_%H:%M:%S)
WAVES_ROOT = $(PWD)
COMPILE_ARGS += -DTIMESTAMP=\"$(TIMESTAMP)\"

PROJECT_SOURCES = tpu.v \
					systolic_array_2x2.v \
					control_unit.v \
					normalize_fp.v \
					PE.v \
					memory.v

ifneq ($(GATES),yes)

# RTL simulation:
SIM_BUILD				= sim_build/rtl
VERILOG_SOURCES += $(addprefix $(SRC_DIR)/,$(PROJECT_SOURCES))

else

# Gate level simulation:
SIM_BUILD				= sim_build/gl
COMPILE_ARGS    += -DGL_TEST
COMPILE_ARGS    += -DFUNCTIONAL
COMPILE_ARGS    += -DUSE_POWER_PINS
COMPILE_ARGS    += -DSIM
COMPILE_ARGS    += -DUNIT_DELAY=\#1
VERILOG_SOURCES += $(PDK_ROOT)/gf180mcuD/libs.ref/gf180mcu_fd_sc_mcu7t5v0/verilog/primitives.v
VERILOG_SOURCES += $(PDK_ROOT)/gf180mcuD/libs.ref/gf180mcu_fd_sc_mcu7t5v0/verilog/gf180mcu_fd_sc_mcu7t5v0.v

# this gets copied in by the GDS action workflow
VERILOG_SOURCES += $(PWD)/gate_level_netlist.v

endif

# Allow sharing configuration between design and testbench via `include`:
COMPILE_ARGS 		+= -I$(SRC_DIR)

.PHONY: tests test-mac test-nn test-top
.DEFAULT_GOAL := tests

tests:
	$(MAKE) test-mac test-nn test-top

test-mac:
	$(MAKE) clean
	mkdir -p $(WAVES_ROOT)/mac/wave
	$(MAKE) sim \
		TOPLEVEL=tb \
		COCOTB_TEST_MODULES=test_mac \
		VERILOG_SOURCES="$(WAVES_ROOT)/mac/tb.v $(addprefix $(SRC_DIR)/,PE.v normalize_fp.v)" \
		PYTHONPATH=$(WAVES_ROOT)/mac \
		WAVES_DIR=$(WAVES_ROOT)/mac/wave \
		COMPILE_ARGS='$(COMPILE_ARGS) -DVCD_PATH="\"$(WAVES_ROOT)/mac/wave/mac_tb_$(TIMESTAMP).vcd\""'

test-nn:
	$(MAKE) clean
	mkdir -p $(WAVES_ROOT)/tpu/wave
	$(MAKE) sim \
		TOPLEVEL=tb \
		COCOTB_TEST_MODULES=train_mnist_net \
		VERILOG_SOURCES="$(WAVES_ROOT)/tpu/tb.v $(addprefix $(SRC_DIR)/,tpu.v systolic_array_2x2.v PE.v normalize_fp.v control_unit.v memory.v)" \
		PYTHONPATH=$(WAVES_ROOT)/tpu \
		WAVES_DIR=$(WAVES_ROOT)/tpu/wave \
		COMPILE_ARGS='$(COMPILE_ARGS) -DVCD_PATH="\"$(WAVES_ROOT)/tpu/wave/tpu_tb_$(TIMESTAMP).vcd\""'

test-top:
	$(MAKE) clean
	mkdir -p $(WAVES_ROOT)/tpu/wave
	$(MAKE) sim \
		TOPLEVEL=tb \
		COCOTB_TEST_MODULES=test_tpu \
		VERILOG_SOURCES="$(WAVES_ROOT)/tpu/tb.v $(addprefix $(SRC_DIR)/,tpu.v systolic_array_2x2.v PE.v normalize_fp.v control_unit.v memory.v)" \
		PYTHONPATH=$(WAVES_ROOT)/tpu \
		WAVES_DIR=$(WAVES_ROOT)/tpu/wave \
		COMPILE_ARGS='$(COMPILE_ARGS) -DVCD_PATH="\"$(WAVES_ROOT)/tpu/wave/tpu_tb_$(TIMESTAMP).vcd\""'

# Phony target for cleaning up
.PHONY: clean
clean::
	rm -rf sim_build* results.xml

# ---------------------------------------------------------------------------
# Coverage targets (Verilator-only; Icarus path above is untouched).
# Coverage artifacts live under $(COV_BUILD)/ — explicitly outside the
# sim_build* glob so existing `clean::` never wipes them.
# ---------------------------------------------------------------------------

COV_BUILD       = $(WAVES_ROOT)/cov_build
VERILATOR_COV   = --coverage --coverage-line --coverage-toggle --coverage-underscore --timescale 1ns/1ps --no-timing -Wno-STMTDLY
VERILATOR_VLT   = $(WAVES_ROOT)/verilator_config.vlt

.PHONY: coverage-mac coverage-top test-coverage coverage-clean

coverage-mac:
	@test -n "$$VIRTUAL_ENV" || (echo "ERROR: VIRTUAL_ENV unset; export it before invoking coverage targets"; exit 1)
	@mkdir -p $(COV_BUILD)
	rm -rf $(COV_BUILD)/mac results.xml
	$(MAKE) sim \
		SIM=verilator \
		TOPLEVEL=tb \
		COCOTB_TEST_MODULES=test_mac \
		SIM_BUILD=$(COV_BUILD)/mac \
		VERILOG_SOURCES="$(WAVES_ROOT)/mac/tb.v $(VERILATOR_VLT) $(addprefix $(SRC_DIR)/,PE.v normalize_fp.v)" \
		PYTHONPATH=$(WAVES_ROOT)/mac \
		WAVES_DIR=$(WAVES_ROOT)/mac/wave \
		EXTRA_ARGS="$(VERILATOR_COV) -I$(SRC_DIR)" \
		PLUSARGS="+verilator+coverage+file+$(COV_BUILD)/mac.dat"
	@test -f $(COV_BUILD)/mac.dat || (echo "ERROR: coverage-mac did not produce $(COV_BUILD)/mac.dat" >&2; exit 1)
	@echo "[coverage-mac] $(COV_BUILD)/mac.dat ready"

coverage-top:
	@test -n "$$VIRTUAL_ENV" || (echo "ERROR: VIRTUAL_ENV unset; export it before invoking coverage targets"; exit 1)
	@mkdir -p $(COV_BUILD)
	rm -rf $(COV_BUILD)/top results.xml
	$(MAKE) sim \
		SIM=verilator \
		TOPLEVEL=tb \
		COCOTB_TEST_MODULES=test_tpu \
		SIM_BUILD=$(COV_BUILD)/top \
		VERILOG_SOURCES="$(WAVES_ROOT)/tpu/tb.v $(VERILATOR_VLT) $(addprefix $(SRC_DIR)/,tpu.v systolic_array_2x2.v PE.v normalize_fp.v control_unit.v memory.v)" \
		PYTHONPATH=$(WAVES_ROOT)/tpu \
		WAVES_DIR=$(WAVES_ROOT)/tpu/wave \
		EXTRA_ARGS="$(VERILATOR_COV) -I$(SRC_DIR)" \
		PLUSARGS="+verilator+coverage+file+$(COV_BUILD)/top.dat"
	@test -f $(COV_BUILD)/top.dat || (echo "ERROR: coverage-top did not produce $(COV_BUILD)/top.dat" >&2; exit 1)
	@echo "[coverage-top] $(COV_BUILD)/top.dat ready"

test-coverage: coverage-mac coverage-top
	verilator_coverage --write-info $(COV_BUILD)/coverage.info $(COV_BUILD)/mac.dat $(COV_BUILD)/top.dat
	python3 $(WAVES_ROOT)/scripts/cov_summary.py $(COV_BUILD)/coverage.info $(WAVES_ROOT)/coverage_waivers.txt > $(WAVES_ROOT)/coverage_summary.txt
	@cat $(WAVES_ROOT)/coverage_summary.txt
	@echo "[test-coverage] summary written to $(WAVES_ROOT)/coverage_summary.txt"

coverage-clean:
	rm -rf $(COV_BUILD) $(WAVES_ROOT)/coverage_summary.txt

# include cocotb's make rules to take care of the simulator setup
include $(shell cocotb-config --makefiles)/Makefile.sim
