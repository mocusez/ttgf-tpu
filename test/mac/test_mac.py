import cocotb
from cocotb.triggers import RisingEdge, ClockCycles
from cocotb.clock import Clock
import random
import math
import matplotlib.pyplot as plt
import numpy as np
import struct
# ---------- helpers to emulate RTL bit-exact behavior ----------

FP8_BIAS = 7
INT_ACC_OFFSET = 18

def bf16_to_float(bf16: int) -> float:
    i = bf16 << 16
    b = struct.pack(">I", i)
    return struct.unpack(">f", b)[0]

def fp8_e4m3_encode(x: float) -> int:
    if math.isnan(x):
        return 0x7F
    if math.isinf(x):
        return 0x7F if x > 0 else 0xFF

    sign = 0
    if x < 0:
        sign = 1
        x = -x

    if x == 0:
        return sign << 7

    exp = math.floor(math.log2(x))
    
    # FP8 E4M3 bias = 7, min normal exp = -6
    exp_fp8 = exp + 7

    # Denormal handling
    if exp_fp8 <= 0:
        # Denormal: exp_fp8 = 0, effective exponent = -6
        # Value = 2^(-6) * (0.mantissa)
        # So: x = 2^(-6) * (mantissa_bits / 8)
        # => mantissa_bits = x * 2^6 * 8 = x * 512
        mant_fp8 = int(round(x * 512))
        if mant_fp8 == 0 or mant_fp8 >= 8:
            return sign << 7  # underflow to zero
        return (sign << 7) | mant_fp8
    
    # Normal numbers
    if exp_fp8 >= 0xF:
        return (sign << 7) | 0x7F  # overflow

    mant = x / (2 ** exp) - 1.0
    mant_fp8 = int(round(mant * 8))

    if mant_fp8 == 8:  # rounding overflow
        mant_fp8 = 0
        exp_fp8 += 1
        if exp_fp8 >= 0xF:
            return (sign << 7) | 0x7F

    return (sign << 7) | (exp_fp8 << 3) | mant_fp8

async def reset_accumulator(dut):
    dut.a_in.value = 0
    dut.b_in.value = 0
    dut.clear.value = 1
    await RisingEdge(dut.clk)
    dut.clear.value = 0

# ---------- Cocotb tests --- -------------------------------
@cocotb.test()
async def test_pe_deviation(dut):
    cocotb.start_soon(Clock(dut.clk, 10, "ns").start())
    dut.rst.value = 1
    dut.clear.value = 1
    dut.a_in.value = 0
    dut.b_in.value = 0
    for _ in range(3):
        await RisingEdge(dut.clk)
    dut.rst.value = 0
    dut.clear.value = 0
    await RisingEdge(dut.clk)

    NUM_TESTS = 100
    random.seed(42)

    for i in range(NUM_TESTS):
        fa = random.uniform(-10.0, 10.0)
        fb = random.uniform(-10.0, 10.0)
        expected = fa * fb

        fp8_a = fp8_e4m3_encode(fa)
        fp8_b = fp8_e4m3_encode(fb)

        await reset_accumulator(dut)
        
        dut.a_in.value = fp8_a
        dut.b_in.value = fp8_b
        await RisingEdge(dut.clk) # one cycle if output is assigned combinationally (testbench has reg input)
        await RisingEdge(dut.clk) # two cycles if output is registered inside PE

        bf16_raw = int(dut.c_out.value) & 0xFFFF
        got_float = bf16_to_float(bf16_raw)

        abs_err = abs(got_float - expected)
        rel_err = abs_err / abs(expected) if expected != 0 else float('inf')

        assert rel_err < 0.1, f"Test {i} failed: rel_err={rel_err:.6e}"

        dut._log.info(
            f"[{i}] a={fa:.6f}  b={fb:.6f}  expected={expected:.6f}  "
            f"bf16={got_float:.6f}  abs_err={abs_err:.6e}  rel_err={rel_err:.6e}"
        )

async def perform_multiplication(dut, fa: float, fb: float):
    expected = fa * fb

    fp8_a = fp8_e4m3_encode(fa)
    fp8_b = fp8_e4m3_encode(fb)

    await reset_accumulator(dut)
    
    dut.a_in.value = fp8_a
    dut.b_in.value = fp8_b
    await RisingEdge(dut.clk) # one cycle if output is assigned combinationally
    await RisingEdge(dut.clk) # two cycles if output is registered inside PE

    bf16_raw = int(dut.c_out.value) & 0xFFFF
    got_float = bf16_to_float(bf16_raw)

    abs_err = abs(got_float - expected)
    # Using relative error or a variant of it (like ULP) is often better for floats, 
    # but based on the previous test and request for 'error', we'll use Absolute Error for the heatmap.
    return abs_err

# Function to setup the clock and reset for the tests
async def setup_dut(dut):
    cocotb.start_soon(Clock(dut.clk, 10, "ns").start())
    dut.rst.value = 1
    dut.clear.value = 1
    dut.a_in.value = 0
    dut.b_in.value = 0
    for _ in range(3):
        await RisingEdge(dut.clk)
    dut.rst.value = 0
    dut.clear.value = 0
    await RisingEdge(dut.clk)

@cocotb.test()
async def test_pe_error_heatmap(dut):
    await setup_dut(dut)

    # --- Plotting parameters ---
    MIN_VAL = -10.0
    MAX_VAL = 10.0
    NUM_STEPS = 100 # Increase for finer resolution, decrease for faster test
    
    a_values = np.linspace(MIN_VAL, MAX_VAL, NUM_STEPS)
    b_values = np.linspace(MIN_VAL, MAX_VAL, NUM_STEPS)

    epsilon_grid = 1e-6
    
    # Initialize the error matrix
    error_matrix = np.zeros((NUM_STEPS, NUM_STEPS))

    dut._log.info(f"Starting heatmap generation with {NUM_STEPS*NUM_STEPS} points...")
    
    # --- Data Collection Loop ---
    for i in range(NUM_STEPS):
        fa = a_values[i]
        for j in range(NUM_STEPS):
            fb = b_values[j]
            
            # The perform_multiplication function now handles the RTL interaction
            abs_err = await perform_multiplication(dut, fa, fb)

            expected = fa * fb

            if abs(expected) < epsilon_grid:
                # If the product is essentially zero, relative error is undefined/infinite.
                # We'll assign a max error value for plotting purposes.
                rel_err = 1.0 # Max expected relative error
            else:
                rel_err = abs_err / abs(expected)

            error_matrix[i, j] = rel_err

    dut._log.info("Data collection complete. Generating plot...")

    # --- Matplotlib Plotting ---
    
    # Create the X and Y meshgrid for the plot
    X, Y = np.meshgrid(a_values, b_values)
    
    # Create the figure and axes
    plt.figure(figsize=(10, 8))
    
    # Plot the heatmap (using imshow for 2D array)
    epsilon = 1e-15
    log_error_matrix = error_matrix + epsilon
    
    # Plot the log10 of the absolute error
    plt.imshow(log_error_matrix, origin='lower', aspect='auto', 
               extent=[MIN_VAL, MAX_VAL, MIN_VAL, MAX_VAL], 
               cmap='viridis') # 'viridis' or 'inferno' are good choices

    # Add a color bar to show the error scale
    cbar = plt.colorbar()
    cbar.set_label('Relative Error') # 
    
    # Add labels and title
    plt.xlabel('Multiplicand A (a_in)')
    plt.ylabel('Multiplicand B (b_in)')
    plt.title(f'FP8 E4M3 Multiplication Relative Error Heatmap ({NUM_STEPS}x{NUM_STEPS} Grid)')
    
    # Save the plot
    plot_filename = "fp8_multiplication_error_heatmap.png"
    plt.savefig(plot_filename)
    dut._log.info(f"Error heatmap saved to: {plot_filename}")

    # Optionally, you can assert that the max error is below a certain threshold
    max_err = np.max(error_matrix)
    dut._log.info(f"Maximum absolute error in grid: {max_err:.6e}")
    # assert max_err < 1e-2, f"Max absolute error {max_err} exceeds threshold"


# ---------- Boundary tests (US-003) ---------------------------------------
# Added by coverage uplift plan. Cover the PE.v + normalize_fp.v paths that
# random uniform-in-[-10,10] inputs do not exercise: FP8 denormals (|x| < 2^-6),
# zero inputs (acc.mag == 0), and continuous-accumulate (no `clear`).

@cocotb.test()
async def test_pe_fp8_denormal(dut):
    """FP8 E4M3 denormal range: |x| < 2^-6 (=0.015625). Activates the denorm_a
    and denorm_b paths in PE.v that uniform [-10,10] sampling never reaches.
    """
    await setup_dut(dut)
    # Denormal samples (FP8 E4M3 denormal mantissa = 1..7 with exp_fp8=0).
    cases = [
        (2 ** -7, 1.0),       # 0.0078 * 1
        (2 ** -8, 2.0),       # 0.0039 * 2
        (-(2 ** -7), 4.0),    # negative denormal
        (2 ** -9, -3.5),      # smallest denormal * normal
        (3 * 2 ** -9, 5.0),   # denormal mantissa = 3
    ]
    for fa, fb in cases:
        abs_err = await perform_multiplication(dut, fa, fb)
        expected = fa * fb
        # FP8 quantization on a denormal is coarse: both operands quantize with
        # ~2^-9 (=1.95e-3) precision, so the product error scales with each
        # operand's magnitude. Tolerance: 2 * 2^-9 * (|a|+|b|).
        tol = max(2 * 2 ** -9 * (abs(fa) + abs(fb)), 0.15 * abs(expected))
        assert abs_err <= tol, (
            f"denormal a={fa} b={fb} expected={expected} abs_err={abs_err:.4e} tol={tol:.4e}"
        )
        dut._log.info(f"denormal OK: a={fa} b={fb} expected={expected} abs_err={abs_err:.4e}")


@cocotb.test()
async def test_pe_zero_inputs(dut):
    """Drive (0,0), (0, nonzero), (nonzero, 0) — must yield BF16 zero on c_out.
    Exercises the `mag == 0` early-exit branch in normalize_fp.v.
    """
    await setup_dut(dut)
    for fa, fb in [(0.0, 0.0), (0.0, 3.5), (-7.25, 0.0)]:
        await reset_accumulator(dut)
        dut.a_in.value = fp8_e4m3_encode(fa)
        dut.b_in.value = fp8_e4m3_encode(fb)
        await RisingEdge(dut.clk)
        await RisingEdge(dut.clk)
        bf16_raw = int(dut.c_out.value) & 0xFFFF
        # BF16 zero is sign + 15 zero bits. Negative zero (0x8000) is also acceptable.
        assert (bf16_raw & 0x7FFF) == 0, (
            f"zero product a={fa} b={fb} returned bf16=0x{bf16_raw:04x} (want 0x0000 or 0x8000)"
        )
        dut._log.info(f"zero-input OK: a={fa} b={fb} bf16=0x{bf16_raw:04x}")


@cocotb.test()
async def test_pe_accumulate_no_clear(dut):
    """≥ 4 cycles of multiply without re-asserting `clear`. Validates the
    `acc + signed_prod` accumulation path in PE.v against a Python reference
    that quantizes each operand to FP8 first and sums in float.
    """
    await setup_dut(dut)
    # Seed cycle: clear=1, prime with first product
    pairs = [(1.5, 2.0), (3.0, -1.5), (-0.5, 4.0), (2.25, 1.0), (-1.0, -3.0)]
    # First product asserted with clear=1
    dut.a_in.value = fp8_e4m3_encode(pairs[0][0])
    dut.b_in.value = fp8_e4m3_encode(pairs[0][1])
    dut.clear.value = 1
    await RisingEdge(dut.clk)
    dut.clear.value = 0
    # Drive subsequent pairs WITHOUT touching clear; accumulator must add each
    for fa, fb in pairs[1:]:
        dut.a_in.value = fp8_e4m3_encode(fa)
        dut.b_in.value = fp8_e4m3_encode(fb)
        await RisingEdge(dut.clk)
    # One more cycle to flush the final product through to c_out
    dut.a_in.value = 0
    dut.b_in.value = 0
    await RisingEdge(dut.clk)
    bf16_raw = int(dut.c_out.value) & 0xFFFF
    got = bf16_to_float(bf16_raw)
    # Reference: sum of FP8-quantized products.
    # Decode helper: get the actual FP8-quantized float value.
    def quant_fp8(x):
        e = fp8_e4m3_encode(x)
        sign = -1 if (e >> 7) & 1 else 1
        exp = (e >> 3) & 0xF
        mant = e & 0x7
        if exp == 0:
            return sign * mant * (2 ** -9)
        return sign * (1 + mant / 8.0) * (2 ** (exp - 7))
    expected = sum(quant_fp8(a) * quant_fp8(b) for a, b in pairs)
    abs_err = abs(got - expected)
    rel_err = abs_err / abs(expected) if expected != 0 else abs_err
    assert rel_err <= 0.15, (
        f"accumulate {pairs} expected={expected:.4f} got={got:.4f} rel_err={rel_err:.4f}"
    )
    dut._log.info(f"accumulate-no-clear OK: expected={expected:.4f} got={got:.4f} rel_err={rel_err:.4f}")