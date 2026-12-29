from ttboard.demoboard import DemoBoard
from ttboard.mode import RPMode

tt = DemoBoard.get()
tt.uio_oe_pico.value = 0
tt.shuttle.tt_um_systolic_array.enable()
tt.clock_project_stop()
tt.mode = RPMode.ASIC_RP_CONTROL
tt.ui_in.value = 0
tt.uio_in.value = 0
tt.uio_oe_pico.value = 0x3F
tt.pins.project_clk_driven_by_RP2(True)
tt.clk(0)

def tick():
    tt.clk(1)
    tt.clk(0)

def reset():
    tt.ui_in.value = 0
    tt.uio_in.value = 0
    tt.reset_project(True)
    for _ in range(5):
        tick()
    tt.reset_project(False)
    for _ in range(3):
        tick()
    tt.uio_in.value = 0x0A
    tick()
    tt.uio_in.value = 0

def send(vals, mode):
    out = []
    for i in range(len(vals) + 12):
        if i < len(vals):
            v = int(vals[i]) & 255
            tt.ui_in.value = (v << 1) & 0xFE
            tt.uio_in.value = 2 | (mode << 2) | (v >> 7)
        else:
            tt.uio_in.value = 0
            tt.ui_in.value = 0
            if mode or len(out) == 4:
                break
        tick()
        if int(tt.uio_out.value) & 0x80:
            r = int(tt.uo_out.value)
            out.append(r - 256 if r > 127 else r)
    return out

def check(M):
    for x in M:
        if x != int(x) or x < -128 or x > 127:
            raise ValueError("values must be integers from -128 to 127")

def weights(B):
    check(B)
    send(B, 1)

def run(A):
    check(A)
    out = send(A, 0)
    if len(out) != 4:
        raise RuntimeError("expected 4 results, got %d" % len(out))
    return out

def arr(A, B):
    reset()
    weights(B)
    return run(A)

print(arr([1, 2, 3, 4], [5, 6, 7, 8]))