"""Regenerate the SVG figures in docs/figures/ (no dependencies beyond numpy).

    python docs/figures/make_figures.py

Numbers for latency.svg, sweep.svg and dds.svg are the measured results quoted in docs/hil_sil.md.
sil_track.svg is drawn from sil_track.npy, the log of one local SIL run (MuJoCo A2 + deploy loop over localhost UDP).
Static images on a white card so they read the same in GitHub's light and dark themes.
"""
import os

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
FONT = "-apple-system, 'Segoe UI', Helvetica, Arial, sans-serif"
INK, INK2, GRID, AXIS = "#191919", "#666666", "#e6e6e6", "#b3b3b3"
S1, S2 = "#257de0", "#f47230"  # categorical slots 1 and 2 (validated pair)
REF = "#8c8c8c"  # neutral reference line (the command)


def svg(w, h, body):
    return (f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {w} {h}" width="{w}" height="{h}" '
            f'font-family="{FONT}">\n<rect width="{w}" height="{h}" rx="10" fill="#ffffff"/>\n{body}\n</svg>\n')


def text(x, y, s, size=12, fill=INK2, anchor="start", weight=400):
    return (f'<text x="{x:.1f}" y="{y:.1f}" font-size="{size}" fill="{fill}" text-anchor="{anchor}" '
            f'font-weight="{weight}">{s}</text>')


def line(x1, y1, x2, y2, stroke=GRID, w=1, dash=None):
    d = f' stroke-dasharray="{dash}"' if dash else ""
    return f'<line x1="{x1:.1f}" y1="{y1:.1f}" x2="{x2:.1f}" y2="{y2:.1f}" stroke="{stroke}" stroke-width="{w}"{d}/>'


def poly(pts, stroke, w=2, dash=None):
    d = f' stroke-dasharray="{dash}"' if dash else ""
    p = " ".join(f"{x:.1f},{y:.1f}" for x, y in pts)
    return (f'<polyline points="{p}" fill="none" stroke="{stroke}" stroke-width="{w}" stroke-linejoin="round" '
            f'stroke-linecap="round"{d}/>')


def dot(x, y, fill, r=4):
    return f'<circle cx="{x:.1f}" cy="{y:.1f}" r="{r}" fill="{fill}" stroke="#ffffff" stroke-width="2"/>'


def legend(x, y, items):
    out, cx = [], x
    for label, color, dash in items:
        out.append(line(cx, y - 4, cx + 22, y - 4, color, 2.5, dash))
        out.append(text(cx + 28, y, label, 12, INK))
        cx += 28 + 7.2 * len(label) + 22
    return "\n".join(out)


def hbar(x0, y, length, h, fill):
    """Horizontal bar anchored at x0, 4 px rounded data end, square at the baseline."""
    r = min(4, h / 2, max(length, 0))
    if length <= r:
        return f'<rect x="{x0:.1f}" y="{y:.1f}" width="{max(length, 0.5):.1f}" height="{h}" fill="{fill}"/>'
    x1 = x0 + length
    return (f'<path d="M{x0:.1f},{y:.1f} H{x1 - r:.1f} Q{x1:.1f},{y:.1f} {x1:.1f},{y + r:.1f} V{y + h - r:.1f} '
            f'Q{x1:.1f},{y + h:.1f} {x1 - r:.1f},{y + h:.1f} H{x0:.1f} Z" fill="{fill}"/>')


# ---------------------------------------------------------------- 1. latency robustness (MuJoCo SIL/HIL, flat ground)
def latency():
    W, H, L, R, T, B = 720, 400, 64, 120, 96, 56
    xs = lambda v: L + v / 45 * (W - L - R)
    ys = lambda v: H - B - v / 0.26 * (H - T - B)
    v4 = [(4.9, 0.023), (14.9, 0.081), (19.9, 0.158), (24.9, 0.196), (29.9, 0.239)]
    v6b = [(4.9, 0.033), (15.3, 0.024), (29.7, 0.030), (39.7, 0.040)]
    b = [text(L, 26, "Forward-speed tracking error vs. control round trip", 15, INK, weight=600),
         text(L, 45, "Jetson runs the leg policy, MuJoCo A2 on the PC; 60 s command profile per point", 12)]
    for v in (0, 0.05, 0.10, 0.15, 0.20, 0.25):
        b += [line(L, ys(v), W - R, ys(v), GRID if v else AXIS), text(L - 8, ys(v) + 4, f"{v:.2f}", 11, anchor="end")]
    for v in range(0, 46, 10):
        b.append(text(xs(v), H - B + 18, f"{v}", 11, anchor="middle"))
    b.append(text((L + W - R) / 2, H - 14, "round trip p50, ms (state sent to command applied)", 12, anchor="middle"))
    b.append(text(L - 50, T - 10, "m/s", 11))
    b.append(poly([(xs(x), ys(y)) for x, y in v4], S2))
    b += [dot(xs(x), ys(y), S2) for x, y in v4]
    fx, fy = xs(39.9), ys(0.25)  # v4 fell at a 40 ms round trip
    b += [line(xs(29.9), ys(0.239), fx, fy, S2, 2, "4 4"),
          f'<path d="M{fx - 6:.1f},{fy - 6:.1f} L{fx + 6:.1f},{fy + 6:.1f} M{fx + 6:.1f},{fy - 6:.1f} L{fx - 6:.1f},{fy + 6:.1f}" '
          f'stroke="{S2}" stroke-width="2.5" stroke-linecap="round"/>',
          text(fx + 12, fy + 4, "v4 fell", 12, INK, weight=600)]
    b.append(poly([(xs(x), ys(y)) for x, y in v6b], S1))
    b += [dot(xs(x), ys(y), S1) for x, y in v6b]
    b.append(text(xs(39.7) + 10, ys(0.040) + 4, "v6b 0.040", 12, INK, weight=600))
    b.append(legend(L, 70, [("v4: no delay in training", S2, None), ("v6b: 0-30 ms delay randomised", S1, None)]))
    return svg(W, H, "\n".join(b))


# ---------------------------------------------------------------- 2. seeded Isaac sweep, blind student fine-tuning
def sweep():
    W, H, L, R, T = 720, 300, 180, 70, 92
    rows = [("v6c (distilled student)", 81, 92), ("ft1m (PPO fine-tune)", 96, 93),
            ("ft2 (fine-tune, std floor 0.2)", 100, 100)]
    xs = lambda v: L + v / 100 * (W - L - R)
    bh, gap, group = 16, 2, 58
    b = [text(24, 26, "Seeded Isaac sweep: runs completed out of 100", 15, INK, weight=600),
         text(24, 45, "2 seed sets x 5 delays (0-25 ms) x 10 runs, randomised start, gait phase, arm pose, noise", 12),
         legend(24, 72, [("Course A, stairs-up stretch", S1, None), ("Course C", S2, None)])]
    for v in (0, 25, 50, 75, 100):
        b += [line(xs(v), T - 6, xs(v), T + group * len(rows) - 10, GRID if v else AXIS),
              text(xs(v), T + group * len(rows) + 6, f"{v}", 11, anchor="middle")]
    for i, (name, a, c) in enumerate(rows):
        y = T + i * group
        b.append(text(L - 12, y + bh + 5, name, 12, INK, anchor="end", weight=600 if i == 2 else 400))
        b += [hbar(xs(0), y, xs(a) - xs(0), bh, S1), text(xs(a) + 6, y + 12, f"{a}", 12, INK)]
        b += [hbar(xs(0), y + bh + gap, xs(c) - xs(0), bh, S2), text(xs(c) + 6, y + bh + gap + 12, f"{c}", 12, INK)]
    return svg(W, H, "\n".join(b))


# ---------------------------------------------------------------- 3. Unitree DDS cost on the Jetson Orin
def dds():
    W, H, L, R, T = 720, 290, 230, 70, 92
    rows = [("send LowCmd, 200 Hz lowstate", 1.6, 0.5), ("send LowCmd, 500 Hz lowstate", 2.4, 0.5),
            ("whole cycle work, p50 (HIL run)", 2.3, 1.37)]
    xs = lambda v: L + v / 2.5 * (W - L - R)
    bh, gap, group = 16, 2, 56
    b = [text(24, 26, "Unitree DDS on the Jetson Orin: ms per 20 ms control cycle", 15, INK, weight=600),
         text(24, 45, "Same topics and bytes (rt/lowstate, rt/lowcmd); the fast path writes CDR at fixed offsets", 12),
         legend(24, 72, [("unitree_sdk2_python as shipped", S2, None), ("raw CDR + numpy CRC, newest sample only", S1, None)])]
    for v in (0, 0.5, 1.0, 1.5, 2.0, 2.5):
        b += [line(xs(v), T - 6, xs(v), T + group * len(rows) - 10, GRID if v else AXIS),
              text(xs(v), T + group * len(rows) + 6, f"{v:g}", 11, anchor="middle")]
    for i, (name, sdk, raw) in enumerate(rows):
        y = T + i * group
        b.append(text(L - 12, y + bh + 5, name, 12, INK, anchor="end"))
        b += [hbar(xs(0), y, xs(sdk) - xs(0), bh, S2), text(xs(sdk) + 6, y + 12, f"{sdk:g} ms", 12, INK)]
        b += [hbar(xs(0), y + bh + gap, xs(raw) - xs(0), bh, S1),
              text(xs(raw) + 6, y + bh + gap + 12, f"{raw:g} ms", 12, INK, weight=600)]
    return svg(W, H, "\n".join(b))


# ---------------------------------------------------------------- 4. one SIL run: command vs. measured body velocity
def sil_track():
    a = np.load(os.path.join(HERE, "sil_track.npy"))
    a = a[(a[:, 0] >= 0) & (a[:, 0] <= 64)][::2]  # 25 Hz is plenty at this width
    t, vx_c, wz_c, vx, wz = a[:, 0], a[:, 1], a[:, 3], a[:, 4], a[:, 6]
    W, L, R = 760, 64, 24
    PH, T1, GAPP = 130, 110, 56
    xs = lambda v: L + v / 64 * (W - L - R)
    b = [text(L, 26, "One SIL run: velocity command vs. measured body velocity", 15, INK, weight=600),
         text(L, 45, "Deploy loop (ft2 ONNX, 50 Hz) and real-time MuJoCo A2 + folded AIRBOT, localhost UDP; "
                     "0 falls, round trip p50 4.8 ms", 12),
         legend(L, 70, [("command", REF, "5 4"), ("measured", S1, None)])]

    def panel(top, cmd, meas, lo, hi, ticks, unit, title):
        ys = lambda v: top + PH - (v - lo) / (hi - lo) * PH
        out = [text(L, top - 8, title, 12, INK, weight=600), text(W - R, top - 8, unit, 11, anchor="end")]
        for v in ticks:
            out += [line(L, ys(v), W - R, ys(v), AXIS if v == 0 else GRID), text(L - 8, ys(v) + 4, f"{v:g}", 11, anchor="end")]
        out.append(poly([(xs(x), ys(y)) for x, y in zip(t, meas)], S1, 1.6))
        out.append(poly([(xs(x), ys(y)) for x, y in zip(t, cmd)], REF, 1.6, "5 4"))
        return out

    b += panel(T1, vx_c, vx, -0.3, 1.0, (-0.2, 0, 0.2, 0.4, 0.6, 0.8, 1.0), "m/s", "forward speed vx")
    T2 = T1 + PH + GAPP
    b += panel(T2, wz_c, wz, -0.6, 0.6, (-0.4, 0, 0.4), "rad/s", "yaw rate wz")
    for v in range(0, 65, 10):
        b.append(text(xs(v), T2 + PH + 18, f"{v}", 11, anchor="middle"))
    H = T2 + PH + 48
    b.append(text((L + W - R) / 2, H - 12, "time, s", 12, anchor="middle"))
    return svg(W, H, "\n".join(b))


if __name__ == "__main__":
    for name, fn in (("latency", latency), ("sweep", sweep), ("dds", dds), ("sil_track", sil_track)):
        with open(os.path.join(HERE, f"{name}.svg"), "w") as f:
            f.write(fn())
        print("wrote", name)
