from ttboard.demoboard import DemoBoard
from ttboard.mode import RPMode

tt = DemoBoard.get()
tt.uio_oe_pico.value = 0
tt.shuttle.tt_um_systolic_mac_2x2.enable()
tt.clock_project_stop()
tt.mode = RPMode.ASIC_RP_CONTROL
tt.ui_in.value = 0
tt.uio_in.value = 0
tt.uio_oe_pico.value = 0xF0
tt.pins.project_clk_driven_by_RP2(True)
tt.clk(0)

def tick():
    tt.clk(1)
    tt.clk(0)

def mac(A, B):
    for x in list(A) + list(B):
        if x != int(x) or x < -8 or x > 7:
            raise ValueError("values must be integers from -8 to 7")
    a, b, c, d = A
    e, f, g, h = B
    tt.ui_in.value = 0
    tt.uio_in.value = 0
    tt.reset_project(True)
    for _ in range(5):
        tick()
    tt.reset_project(False)
    sel = 0
    for c1, c2 in ((a, b), (c, d), (e, g), (f, h)):
        tt.ui_in.value = ((c1 & 15) << 4) | (sel << 2) | 2
        tt.uio_in.value = (c2 & 15) << 4
        tick()
        sel += 1
    tt.uio_in.value = 0
    tt.ui_in.value = 1
    tick()
    tt.ui_in.value = 0
    for _ in range(20):
        if int(tt.uio_out.value) & 1:
            break
        tick()
    else:
        raise RuntimeError("valid never went high")
    out = []
    for _ in range(4):
        tick()
        v = int(tt.uo_out.value)
        out.append(v - 256 if v > 127 else v)
    return out

print(mac([1, 2, 3, 4], [1, 2, 3, 4]))