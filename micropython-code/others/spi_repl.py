from ttboard.demoboard import DemoBoard
from ttboard.mode import RPMode

tt = DemoBoard.get()
tt.uio_oe_pico.value = 0
tt.shuttle.tt_um_bgao43.enable()
tt.clock_project_stop()
tt.mode = RPMode.ASIC_RP_CONTROL
tt.ui_in.value = 4

def spi(byte):
    r = 0
    tt.ui_in.value = 0
    for i in range(7, -1, -1):
        d = ((byte >> i) & 1) << 1
        tt.ui_in.value = d
        r = (r << 1) | (int(tt.uo_out.value) & 1)
        tt.ui_in.value = d | 1
        tt.ui_in.value = d
    tt.ui_in.value = 4
    return r

def reset():
    tt.clock_project_stop()
    tt.ui_in.value = 4
    tt.reset_project(True)
    for _ in range(10):
        tt.clock_project_once()
    tt.reset_project(False)
    for _ in range(10):
        tt.clock_project_once()
    tt.clock_project_PWM(10000000)

def pack(lo, hi):
    return (int(lo) & 15) | ((int(hi) & 15) << 4)

def load(A, mode):
    spi(0x20 | mode)
    spi(0x60)
    spi(pack(A[1], A[3]))
    spi(pack(A[0], A[2]))

def run(vecs):
    n = len(vecs)
    if n < 1 or n > 15:
        raise ValueError("1 to 15 vectors per run")
    spi(0x40 | n)
    spi(0x80)
    raw = []
    k = 0
    for i in range(4 * n + 4):
        b = 0
        if k < n and (i < 3 or i % 4 == 2):
            b = pack(vecs[k][0], vecs[k][1])
            k += 1
        r = spi(b)
        if i >= 4:
            raw.append(r)
    return raw

def mat(A, B, signed=True):
    lim = (-8, 7) if signed else (0, 15)
    for x in list(A) + list(B):
        if x != int(x) or x < lim[0] or x > lim[1]:
            raise ValueError("values must be integers from %d to %d" % lim)
    reset()
    load(A, 1 if signed else 0)
    raw = run([(B[0], B[2]), (B[1], B[3])])
    v = [raw[i] | (raw[i + 1] << 8) for i in range(0, 8, 2)]
    if signed:
        v = [x - 65536 if x > 32767 else x for x in v]
    return [v[0], v[2], v[1], v[3]]

print(mat([1, 2, 3, 4], [5, 6, 7, 1]))