import math, struct
from ttboard.demoboard import DemoBoard
from ttboard.mode import RPMode

tt = DemoBoard.get()
tt.shuttle.tt_um_tpu.enable()
tt.clock_project_stop()
tt.mode = RPMode.ASIC_RP_CONTROL
tt.uio_in.value = 0
tt.uio_oe_pico.value = 0xFF
tt.pins.project_clk_driven_by_RP2(True)
tt.clk(0)

def tick():
    tt.clk(1)
    tt.clk(0)

def fp8(x):
    s = 0x80 if x < 0 else 0
    x = abs(x)
    if x < 2**-6:
        return s | int(x * 512 + 0.5)
    e = 0
    while x >= 2:
        x /= 2
        e += 1
    while x < 1:
        x *= 2
        e -= 1
    m = int((x - 1) * 8 + 0.5)
    if m == 8:
        m = 0
        e += 1
    if e > 7:
        raise ValueError("abs(value) must be <= 240")
    return s | ((e + 7) << 3) | m

def bf16(v):
    return struct.unpack(">f", bytes([v >> 8, v & 255, 0, 0]))[0]

def tpu(A, B, hadamard=False, transpose=False, relu=False):
    ctl = 0x10 | (transpose << 1) | (relu << 2) | (hadamard << 3)
    tt.uio_in.value = 0
    tt.ui_in.value = 0
    tt.reset_project(True)
    tick()
    tick()
    tt.reset_project(False)
    for x in list(A) + list(B):
        tt.ui_in.value = fp8(x)
        tt.uio_in.value = ctl | 1
        tick()
    tt.uio_in.value = ctl
    out = []
    for _ in range(8):
        out.append(int(tt.uo_out.value))
        tick()
    tt.uio_in.value = 0
    return [bf16(out[i] << 8 | out[i + 1]) for i in range(0, 8, 2)]

print(tpu([1, 2, 3, 4], [5, 6, 7, 8]))