#!/usr/bin/env python3
"""3D attitude visualiser for the MPU6050 (GUI_GUIDE.md section 3).

    python3 tools/mpu6050_viewer.py                 # pick a port
    python3 tools/mpu6050_viewer.py -p /dev/tty.usbmodem1103
    python3 tools/mpu6050_viewer.py --theme light   # projector insurance
    python3 tools/mpu6050_viewer.py --sim           # no board needed

Left:   accelerometer / gyroscope waveforms, same styling as the other two UIs.
Right:  a 3D board driven by the complementary filter of GUI_GUIDE 3.2, and
        ROLL / PITCH / YAW readouts coloured per body axis (X red, Y green,
        Z blue - the same colours as the waveforms).

Talking point: roll and pitch are pulled back to level by gravity, yaw has no
magnetometer to correct it, so it is pure integration and **drifts**.  Leave
the board sitting still and watch the yaw readout creep.

Only matplotlib + numpy + pyserial.  The serial port is exclusive: close this
before starting another tool (GUI_GUIDE 0.1).
"""

from __future__ import annotations

import argparse
import math
import threading

import numpy as np
import matplotlib.colors as mcolors
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation

import mpu_serial
import ui_theme

# ------------------------------------------------------------- constants ----

HISTORY_SEC = 5.0        # waveform x span (shared by all three tools)
ACCEL_LIM = 2.0          # +/- 2 g      (contract row 4)
GYRO_LIM = 250.0         # +/- 250 dps  (contract row 5)
FRAME_MS = 50            # 20 fps, plenty for a 100 Hz stream

ALPHA = 0.98             # complementary filter blend (GUI_GUIDE 3.2)
DT_NOMINAL = 1.0 / 100.0  # sample period the firmware aims for
DT_MAX = 0.10            # anything longer is a serial hiccup, not real time

NO_DATA_SEC = 1.0        # age() above this means "no board"

# 3D geometry - GUI_GUIDE 4.3.4, copied verbatim, do not re-derive
BOARD = (1.00, 0.62, 0.11)        # body-frame length / width / thickness
AXIS_LEN = (0.62, 0.50, 0.42)     # body X / Y / Z axis line lengths
VIEW_LIM = 0.46                   # keep tight: matplotlib fits the whole cube
FLOOR_Z = -0.30                   # reference grid height
FLOOR_HALF = 0.30                 # ... and how far it reaches
TOP_FACE_MIX = 0.38               # blue top face mixed toward the background

# ---------------------------------------------------------------- layout ----
# figure coordinates, same margins and column widths as mpu6050_live.py

FIG_W, FIG_H, FIG_DPI = 13.4, 7.6, 100

L_X, L_W = 0.018, 0.462
R_X, R_W = 0.496, 0.486
TOP = 0.905

STREAM_Y, STREAM_H = 0.115, 0.790      # left card
AX_X, AX_W = 0.056, 0.406              # waveform axes
ACC_Y, ACC_H = 0.545, 0.285
GYR_Y, GYR_H = 0.205, 0.285

BOARD_Y, BOARD_H = 0.360, 0.545        # 3D card
AX3D = (0.506, 0.366, 0.466, 0.494)    # 3D axes inside it
ATT_Y, ATT_H = 0.115, 0.225            # ROLL / PITCH / YAW card

FOOT_Y, FOOT_H = 0.016, 0.046

CX = (R_X + R_W * 1.0 / 6.0, R_X + R_W * 0.5, R_X + R_W * 5.0 / 6.0)


def _mix(c1, c2, f: float):
    """Blend two colours, *f* = 0 keeps c1."""
    a = np.array(mcolors.to_rgb(c1))
    b = np.array(mcolors.to_rgb(c2))
    return tuple((1.0 - f) * a + f * b)


# ------------------------------------------------------------- attitude -----


def rotation(roll: float, pitch: float, yaw: float) -> np.ndarray:
    """R = Rz(yaw) @ Ry(pitch) @ Rx(roll), body -> world (GUI_GUIDE 4.3.4).

    Column *i* is where body axis *i* points, so an axis line is simply
    ``R[:, i] * AXIS_LEN[i]``.
    """
    cr, sr = math.cos(roll), math.sin(roll)
    cp, sp = math.cos(pitch), math.sin(pitch)
    cy, sy = math.cos(yaw), math.sin(yaw)
    rx = np.array([[1.0, 0.0, 0.0], [0.0, cr, -sr], [0.0, sr, cr]])
    ry = np.array([[cp, 0.0, sp], [0.0, 1.0, 0.0], [-sp, 0.0, cp]])
    rz = np.array([[cy, -sy, 0.0], [sy, cy, 0.0], [0.0, 0.0, 1.0]])
    return rz @ ry @ rx


class Attitude:
    """Complementary filter state, written on the reader thread.

    ``on_sample`` is called by the reader thread while the animation reads the
    angles on the GUI thread, so every access is under the lock
    (GUI_GUIDE 4.1).
    """

    def __init__(self):
        self._lock = threading.Lock()
        self.roll = 0.0
        self.pitch = 0.0
        self.yaw = 0.0
        self.accel = (0.0, 0.0, 1.0)
        self.gyro = (0.0, 0.0, 0.0)

    def on_sample(self, accel_g, gyro_dps, dt):
        # A serial hiccup gives a dt of a quarter second or a dt of zero; the
        # gyro integration then flings the board off screen (GUI_GUIDE 4.3.4).
        if not (0.0 < dt <= DT_MAX):
            dt = DT_NOMINAL

        ax, ay, az = accel_g
        gx, gy, gz = gyro_dps
        gx, gy, gz = math.radians(gx), math.radians(gy), math.radians(gz)

        with self._lock:
            # gyro: short-term accurate, integrates its own drift
            roll = self.roll + gx * dt
            pitch = self.pitch + gy * dt
            yaw = self.yaw + gz * dt

            # accelerometer: long-term accurate, noisy the moment you move
            a_roll = math.atan2(ay, az)
            a_pitch = math.atan2(-ax, math.sqrt(ay * ay + az * az))

            # 98% gyro + 2% gravity pulling it back to level
            self.roll = ALPHA * roll + (1.0 - ALPHA) * a_roll
            self.pitch = ALPHA * pitch + (1.0 - ALPHA) * a_pitch
            # yaw: nothing to correct it, so it drifts.  That is the point.
            self.yaw = (yaw + math.pi) % (2.0 * math.pi) - math.pi

            self.accel = (ax, ay, az)
            self.gyro = gyro_dps

    def read(self):
        with self._lock:
            return (self.roll, self.pitch, self.yaw, self.accel, self.gyro)

    def zero(self):
        with self._lock:
            self.roll = self.pitch = self.yaw = 0.0


# ------------------------------------------------------------ board mesh ----

_HX, _HY, _HZ = BOARD[0] / 2.0, BOARD[1] / 2.0, BOARD[2] / 2.0
_CORNERS = np.array(
    [[sx * _HX, sy * _HY, sz * _HZ]
     for sx in (-1.0, 1.0) for sy in (-1.0, 1.0) for sz in (-1.0, 1.0)]
)
#  index = 4*ix + 2*iy + iz, with ix/iy/iz in {0, 1}
_FACES = (
    (1, 3, 7, 5),   # +Z  top    <- the blue one
    (0, 2, 6, 4),   # -Z  bottom
    (4, 5, 7, 6),   # +X
    (0, 1, 3, 2),   # -X
    (2, 3, 7, 6),   # +Y
    (0, 1, 5, 4),   # -Y
)


def board_verts(R: np.ndarray):
    """The six faces of the board in world coordinates."""
    pts = _CORNERS @ R.T
    return [pts[list(f)] for f in _FACES]


# ----------------------------------------------------------------- viewer ---


class Viewer:
    """Builds the whole figure; ``update(frame)`` is the animation callback."""

    def __init__(self, reader, theme="dark"):
        self.C = ui_theme.use(theme)
        C = self.C
        self.reader = reader
        self.att = Attitude()
        reader.on_sample = self.att.on_sample

        self.fig = plt.figure(figsize=(FIG_W, FIG_H), dpi=FIG_DPI)
        fig = self.fig
        fig.canvas.manager.set_window_title("MPU6050 attitude viewer")
        ui_theme.apply_figure(fig)
        self.aspect = ui_theme.fig_aspect(fig)

        self._build_header()
        self._build_waveforms()
        self._build_board()
        self._build_readouts()
        self._build_footer()

        fig.canvas.mpl_connect("key_press_event", self._on_key)

    # -- header ------------------------------------------------------------

    def _build_header(self):
        fig, C = self.fig, self.C
        fig.text(L_X, 0.947, "MPU6050 ATTITUDE", fontsize=15, weight="bold",
                 color=C["text"], va="center", zorder=4)
        src = self.reader.source_name
        fig.text(
            L_X, 0.917,
            f"complementary filter  α = {ALPHA}  ·  100 Hz  ·  "
            f"{src} · {mpu_serial.BAUD_RATE}",
            fontsize=8.5, color=C["dim"], va="center", zorder=4,
        )
        self.t_status = fig.text(0.982, 0.947, "● NO DATA", fontsize=10,
                                 weight="bold", color=C["warn"], ha="right",
                                 va="center", zorder=4)

    # -- waveforms ---------------------------------------------------------

    def _build_waveforms(self):
        fig, C = self.fig, self.C
        ui_theme.card(fig, L_X, STREAM_Y, L_W, STREAM_H)
        ui_theme.label(fig, L_X + 0.016, STREAM_Y + STREAM_H - 0.030,
                       "SENSOR STREAM", size=9.0, color=C["text"])
        ui_theme.label(fig, L_X + L_W - 0.016, STREAM_Y + STREAM_H - 0.030,
                       f"{HISTORY_SEC:.0f} s", size=8.5, ha="right")

        cols = ui_theme.axis_colors()

        self.ax_acc = fig.add_axes((AX_X, ACC_Y, AX_W, ACC_H))
        self.ax_gyr = fig.add_axes((AX_X, GYR_Y, AX_W, GYR_H))
        for ax, lim, ticks in (
            (self.ax_acc, ACCEL_LIM, (-2, -1, 0, 1, 2)),
            # +/-200 / +/-100 / 0 so the bottom tick does not collide with the
            # "-5 s" corner label (GUI_GUIDE 4.3.3)
            (self.ax_gyr, GYRO_LIM, (-200, -100, 0, 100, 200)),
        ):
            ui_theme.style_axes(ax)      # <- also does set_zorder(3): mandatory
            ax.set_xlim(-HISTORY_SEC, 0.0)
            ax.set_ylim(-lim, lim)
            ax.set_yticks(ticks)
            ax.set_xticks([-5, -4, -3, -2, -1, 0])
            ax.set_xticklabels(["-5 s", "", "", "", "", "now"])

        ui_theme.label(fig, AX_X, ACC_Y + ACC_H + 0.008,
                       "ACCELEROMETER g", size=8.0, upper=False)
        ui_theme.label(fig, AX_X, GYR_Y + GYR_H + 0.008,
                       "GYROSCOPE °/s", size=8.0, upper=False)
        for row_y in (ACC_Y + ACC_H + 0.008, GYR_Y + GYR_H + 0.008):
            for i, name in enumerate("XYZ"):
                fig.text(AX_X + AX_W - 0.042 + 0.021 * i, row_y, name,
                         fontsize=8.0, weight="bold", color=cols[i],
                         ha="center", va="bottom", zorder=4)

        self.acc_lines = [ui_theme.GlowLine(self.ax_acc, cols[i]) for i in range(3)]
        self.gyr_lines = [ui_theme.GlowLine(self.ax_gyr, cols[i]) for i in range(3)]

    # -- 3D board ----------------------------------------------------------

    def _build_board(self):
        fig, C = self.fig, self.C
        ui_theme.card(fig, R_X, BOARD_Y, R_W, BOARD_H)
        ui_theme.label(fig, R_X + 0.016, BOARD_Y + BOARD_H - 0.030,
                       "BOARD ORIENTATION", size=9.0, color=C["text"])
        ui_theme.label(fig, R_X + R_W - 0.016, BOARD_Y + BOARD_H - 0.030,
                       "body axes  X red · Y green · Z blue",
                       size=8.0, upper=False, ha="right")

        # computed_zorder=False or matplotlib's depth sort hides the body axis
        # lines behind the board (GUI_GUIDE 4.3.4).
        ax = fig.add_axes(AX3D, projection="3d", computed_zorder=False)
        self.ax3 = ax

        # style_axes() cannot do 3D (it touches spines), so the equivalent by
        # hand.  The pane/line attributes move around between versions, hence
        # the try/except.
        ax.set_zorder(3)
        ax.patch.set_visible(False)
        ax.patch.set_facecolor("none")
        ax.patch.set_alpha(0)
        ax.set_axis_off()
        for axis in (ax.xaxis, ax.yaxis, ax.zaxis):
            try:
                axis.set_pane_color((0.0, 0.0, 0.0, 0.0))
            except Exception:
                pass
            try:
                axis.line.set_color((0.0, 0.0, 0.0, 0.0))
            except Exception:
                pass

        ax.set_xlim(-VIEW_LIM, VIEW_LIM)
        ax.set_ylim(-VIEW_LIM, VIEW_LIM)
        ax.set_zlim(-VIEW_LIM, VIEW_LIM)
        ax.view_init(elev=24, azim=-58)

        # floor reference grid - small, or it steals all the room the board
        # could have had
        g = np.linspace(-FLOOR_HALF, FLOOR_HALF, 7)
        for v in g:
            ax.plot([-FLOOR_HALF, FLOOR_HALF], [v, v], [FLOOR_Z, FLOOR_Z],
                    color=C["grid"], lw=0.7, alpha=0.9, zorder=1)
            ax.plot([v, v], [-FLOOR_HALF, FLOOR_HALF], [FLOOR_Z, FLOOR_Z],
                    color=C["grid"], lw=0.7, alpha=0.9, zorder=1)

        cols = ui_theme.axis_colors()
        # The blue top face would swallow the blue Z axis, so mix it toward the
        # background: still obviously blue, but the saturated line reads.
        self._face_fc = [
            _mix(C["axis_z"], C["bg"], TOP_FACE_MIX),   # +Z top
            _mix(C["card"], C["bg"], 0.35),             # -Z bottom
            _mix(C["panel"], C["bg"], 0.10),            # +X
            _mix(C["panel"], C["bg"], 0.35),            # -X
            _mix(C["panel"], C["bg"], 0.20),            # +Y
            _mix(C["panel"], C["bg"], 0.45),            # -Y
        ]
        self._face_ec = C["card_edge"]

        from mpl_toolkits.mplot3d.art3d import Poly3DCollection

        self.board = Poly3DCollection(
            board_verts(np.eye(3)), facecolors=self._face_fc,
            edgecolors=self._face_ec, linewidths=0.9, zorder=2,
        )
        self.board.set_clip_on(False)
        ax.add_collection3d(self.board)

        # body axes on top of the board; clip_on=False lets the tips overhang
        # the tight +/-VIEW_LIM cube
        self.axis_lines = []
        self.axis_labels = []
        for i, name in enumerate("XYZ"):
            (ln,) = ax.plot([0, 0], [0, 0], [0, 0], color=cols[i], lw=2.4,
                            solid_capstyle="round", zorder=4, clip_on=False)
            self.axis_lines.append(ln)
            txt = ax.text(0, 0, 0, name, color=cols[i], fontsize=10,
                          weight="bold", ha="center", va="center", zorder=5)
            txt.set_clip_on(False)
            self.axis_labels.append(txt)

    # -- readouts ----------------------------------------------------------

    def _build_readouts(self):
        fig, C = self.fig, self.C
        cols = ui_theme.axis_colors()
        ui_theme.card(fig, R_X, ATT_Y, R_W, ATT_H)
        ui_theme.label(fig, R_X + 0.016, ATT_Y + ATT_H - 0.030, "ATTITUDE",
                       size=9.0, color=C["text"])
        ui_theme.label(fig, R_X + R_W - 0.016, ATT_Y + ATT_H - 0.030,
                       f"α = {ALPHA}  ·  press r to re-zero",
                       size=8.0, upper=False, ha="right")

        self.t_angles = []
        for i, name in enumerate(("ROLL", "PITCH", "YAW")):
            fig.text(CX[i], ATT_Y + 0.143, f"{name}   {'XYZ'[i]}", fontsize=8.5,
                     weight="bold", color=cols[i], ha="center", va="center",
                     zorder=4)
            self.t_angles.append(fig.text(
                CX[i], ATT_Y + 0.085, "0.0°", fontsize=27, weight="bold",
                color=cols[i], ha="center", va="center", zorder=4,
                family="monospace",
            ))

        fig.text(R_X + 0.016, ATT_Y + 0.030,
                 "roll and pitch are pulled back to level by gravity - 98 % gyro, "
                 "2 % accelerometer.",
                 fontsize=7.5, color=C["faint"], va="center", zorder=4)
        fig.text(R_X + 0.016, ATT_Y + 0.014,
                 "yaw has no magnetometer to correct it: pure integration, so it "
                 "drifts. Leave the board still and watch.",
                 fontsize=7.5, color=C["faint"], va="center", zorder=4)

    # -- footer ------------------------------------------------------------

    def _build_footer(self):
        fig, C = self.fig, self.C
        ui_theme.card(fig, L_X, FOOT_Y, 0.964, FOOT_H, fc=C["panel"])
        self.t_raw = fig.text(L_X + 0.016, FOOT_Y + FOOT_H / 2.0, "",
                              fontsize=8.5, color=C["dim"], va="center",
                              zorder=4, family="monospace")
        self.t_count = fig.text(0.982 - 0.002, FOOT_Y + FOOT_H / 2.0, "",
                                fontsize=8.5, color=C["dim"], ha="right",
                                va="center", zorder=4, family="monospace")

    # -- keys --------------------------------------------------------------

    def _on_key(self, event):
        if event.key in ("r", "R"):
            self.att.zero()

    # -- animation ---------------------------------------------------------

    def update(self, _frame=0):
        C = self.C
        roll, pitch, yaw, accel, gyro = self.att.read()

        # waveforms
        t, acc, gyr = self.reader.snapshot()
        if t:
            t0 = t[-1]
            x = [ti - t0 for ti in t]
            for i in range(3):
                self.acc_lines[i].set_data(x, acc[i])
                self.gyr_lines[i].set_data(x, gyr[i])

        # 3D board
        R = rotation(roll, pitch, yaw)
        self.board.set_verts(board_verts(R))
        # set_verts() throws away the _facecolor3d cache, so the colours have
        # to be re-applied every single time or they scramble the moment the
        # board turns over (GUI_GUIDE 4.3.4).
        self.board.set_facecolor(self._face_fc)
        self.board.set_edgecolor(self._face_ec)

        for i in range(3):
            tip = R[:, i] * AXIS_LEN[i]
            self.axis_lines[i].set_data_3d([0.0, tip[0]], [0.0, tip[1]],
                                           [0.0, tip[2]])
            lab = tip * 1.16
            try:
                self.axis_labels[i].set_position_3d((lab[0], lab[1], lab[2]))
            except Exception:          # older/newer mplot3d spellings
                self.axis_labels[i]._position3d = np.array(lab)

        # readouts
        for i, ang in enumerate((roll, pitch, yaw)):
            self.t_angles[i].set_text(f"{math.degrees(ang):+.1f}°")

        # status light
        live = self.reader.age() < NO_DATA_SEC
        self.t_status.set_text("● LIVE" if live else "● NO DATA")
        self.t_status.set_color(C["ok"] if live else C["warn"])

        # footer
        ax_, ay_, az_ = accel
        gx_, gy_, gz_ = gyro
        self.t_raw.set_text(
            f"a  {ax_:+6.3f} {ay_:+6.3f} {az_:+6.3f} g     "
            f"g  {gx_:+7.1f} {gy_:+7.1f} {gz_:+7.1f} °/s"
        )
        self.t_count.set_text(f"{self.reader.n_samples} samples")

        return ()


# ------------------------------------------------------------------ main ----


def main():
    ap = argparse.ArgumentParser(description="MPU6050 3D attitude viewer")
    ap.add_argument("-p", "--port", default=None,
                    help="serial port (omitted: pick one from a list)")
    ap.add_argument("--theme", default="dark", choices=("dark", "light"),
                    help="colour scheme (default: dark)")
    ap.add_argument("--sim", action="store_true",
                    help="synthetic data, no board needed")
    args = ap.parse_args()

    reader = mpu_serial.make_reader(args.port, args.sim, history_sec=HISTORY_SEC)
    try:
        viewer = Viewer(reader, theme=args.theme)
        # Keep a reference or the animation is garbage collected and the
        # screen freezes with no error at all (GUI_GUIDE 4.3.1).
        viewer.fig._anim = FuncAnimation(
            viewer.fig, viewer.update, interval=FRAME_MS,
            cache_frame_data=False, blit=False,
        )
        plt.show()
    finally:
        reader.close()


if __name__ == "__main__":
    main()
