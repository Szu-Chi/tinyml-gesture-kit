#!/usr/bin/env python3
"""Gesture data collector - records 2 s / 200-sample windows for the trainer.

Files land in exactly the layout ``notebooks/train_gesture_4class.py`` expects
(PROJECT_SPEC 5.1, GUI_GUIDE 2.5)::

    dataset/<label>/<label>_YYYYmmdd_HHMMSS_mmm.csv

    # label: cross
    # sample_rate_hz: 100
    # window_samples: 200
    ax_g,ay_g,az_g,gx_dps,gy_dps,gz_dps
    -0.012207,0.034180,1.002197,0.503817,-1.198473,0.297710
    ...                       <- exactly 200 rows, so 204 lines, skip_header=4

Two things in here are load-bearing and easy to get wrong:

* A recording ends when **200 samples have arrived**, never when a wall clock
  timer expires.  That is the only way every file is exactly 200 rows even if
  the serial link stutters.
* ``--out`` defaults to ``dataset/`` next to the *project*, resolved from
  ``__file__`` - not the cwd.  Getting that wrong writes CSVs somewhere the
  notebook will never look, silently.

``on_sample`` fires on the reader thread (GUI_GUIDE 4.1), so the recording
buffer lives behind a lock in :class:`Collector`.

Layout constants are copied from GUI_GUIDE 4.3.5; the drawing gotchas they
depend on are listed in 4.3.2 / 4.3.3.

Usage::

    python3 tools/mpu6050_collect.py                    # pick a port
    python3 tools/mpu6050_collect.py --sim              # no board needed
    python3 tools/mpu6050_collect.py -p /dev/tty.usbmodem1103
    python3 tools/mpu6050_collect.py --theme light -o /tmp/dataset
"""

from __future__ import annotations

import argparse
import sys
import threading
import time
from datetime import datetime
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation
from matplotlib.colors import to_rgba

sys.path.insert(0, str(Path(__file__).resolve().parent))

import mpu_serial  # noqa: E402
import ui_theme as T  # noqa: E402

# ------------------------------------------------------------- constants ----

HISTORY_SEC = 5.0          # waveform x-axis width
ACCEL_LIM = 2.0            # +-2 g      (contract row 4)
GYRO_LIM = 250.0           # +-250 dps  (contract row 5)
FRAME_MS = 50              # 20 fps, plenty for a 100 Hz stream

AUTO_GAP_SEC = 0.8         # AUTO: pause before re-arming
FLASH_SEC = 1.2            # saved-sample card flash
MSG_SEC = 3.0              # transient hint line
NO_DATA_SEC = 1.0          # age() above this means "no board"

ORDER = ["circle", "cross", "check", "none"]        # keys 1-4
GLYPHS = {"none": "", "circle": "○", "cross": "✕", "check": "✓"}

#: ``dataset/`` beside the project, NOT beside the cwd.
DEFAULT_OUT = Path(__file__).resolve().parent.parent / "dataset"

CSV_HEADER = "ax_g,ay_g,az_g,gx_dps,gy_dps,gz_dps"

# ---------------------------------------------------- layout (GUI_GUIDE 4.3.5)

L_X, L_W = 0.018, 0.462                 # left column
R_X, R_W = 0.496, 0.486                 # right column
TOP = 0.905                             # bottom edge of the title row

STAT_Y, STAT_H = 0.838, 0.062           # full-width status bar
SIG_Y, SIG_H = 0.398, 0.422             # live / last-recorded cards
BOT_Y, BOT_H = 0.016, 0.366             # controls / dataset cards

AX_X, AX_W = 0.056, 0.406               # left waveform axes
RAX_X, RAX_W = 0.534, 0.430             # right waveform axes
ACC_Y, ACC_H = 0.600, 0.168             # accelerometer
GYR_Y, GYR_H = 0.420, 0.164             # gyroscope
XLAB_Y = 0.403                          # "-5 s" / "now" under the gyro

PROG_X, PROG_W = 0.660, 0.300           # status bar progress
PROG_Y, PROG_H = 0.860, 0.018

GES_LBL_Y = 0.336                       # controls card
GBTN_Y, GBTN_H = 0.268, 0.050
ACT_LBL_Y = 0.212
ABTN_Y, ABTN_H = 0.140, 0.056
HINT_Y = 0.104
MSG_Y = 0.058

DS_LBL_Y = 0.336                        # dataset card
DS_NAME_X = 0.516
DS_BAR_X, DS_BAR_W = 0.606, 0.300
DS_VAL_X = 0.962                        # counts are pinned right, inside the card
DS_BAR_H = 0.030
DS_ROW_Y = [0.286, 0.218, 0.150, 0.082]  # centres, top row first


# ------------------------------------------------------------- collection ---


class Collector:
    """Recording buffer shared between the reader thread and the draw loop.

    ``on_sample`` runs on the reader thread, everything else on the GUI
    thread, so every field is touched under the lock (GUI_GUIDE 4.1).
    """

    def __init__(self, n: int):
        self.n = int(n)
        self._lock = threading.Lock()
        self._buf: list[tuple] = []
        self._armed = False
        self._full = False

    def arm(self) -> None:
        with self._lock:
            self._buf = []
            self._armed = True
            self._full = False

    def cancel(self) -> None:
        with self._lock:
            self._buf = []
            self._armed = False
            self._full = False

    # -- reader thread -----------------------------------------------------

    def on_sample(self, accel, gyro, dt) -> None:
        with self._lock:
            if not self._armed:
                return
            self._buf.append((accel[0], accel[1], accel[2],
                              gyro[0], gyro[1], gyro[2]))
            if len(self._buf) >= self.n:
                self._armed = False
                self._full = True      # the sample count ends it, not a timer

    # -- gui thread --------------------------------------------------------

    def count(self) -> int:
        with self._lock:
            return len(self._buf)

    def take(self):
        """Return an (n, 6) array once the window is full, else None."""
        with self._lock:
            if not self._full:
                return None
            rows = self._buf[: self.n]
            self._buf = []
            self._full = False
        return np.asarray(rows, dtype=float)


def save_window(out_dir: Path, label: str, data, window_n: int) -> Path:
    """Write one window as the trainer's CSV: 3 comments + header + n rows."""
    now = datetime.now()
    stamp = f"{now:%Y%m%d_%H%M%S}_{now.microsecond // 1000:03d}"
    folder = out_dir / label
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / f"{label}_{stamp}.csv"

    lines = [
        f"# label: {label}",
        f"# sample_rate_hz: {int(mpu_serial.SAMPLE_HZ)}",
        f"# window_samples: {window_n}",
        CSV_HEADER,
    ]
    lines += [",".join(f"{v:.6f}" for v in row) for row in data[:window_n]]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path


# ------------------------------------------------------------------- gui ----


def _chip(fig, x, y, w, h, color, alpha=0.62):
    """Translucent plate so annotations never fight the waveform (4.3.3).

    ``card()`` always calls ``set_alpha()``, which overrides the alpha channel
    of a facecolor set afterwards - hence ``set_alpha(None)`` first (4.3.2 #1).
    """
    p = T.card(fig, x, y, w, h, ec="none", lw=0.0, radius=0.008, z=4)
    p.set_alpha(None)
    p.set_facecolor(to_rgba(color, alpha))
    return p


class App:
    """The whole collector: figure, state machine and dataset bookkeeping."""

    def __init__(self, reader, out_dir: Path, *, window_sec=2.0,
                 countdown_sec=1.0, theme="dark"):
        self.C = T.use(theme)
        self.reader = reader
        self.out_dir = Path(out_dir)
        self.window_sec = float(window_sec)
        self.countdown_sec = float(countdown_sec)
        self.window_n = max(1, int(round(self.window_sec * mpu_serial.SAMPLE_HZ)))

        self.label = ORDER[0]
        self.state = "idle"            # idle | countdown | recording
        self.auto = False
        self.saved_paths: list[Path] = []   # this session only - `d` may not
        self.counts = self._scan_counts()   # touch a pre-existing dataset

        self._t_state = time.monotonic()
        self._auto_at = None
        self._flash_until = 0.0
        self._flash_color = self.C["card_edge"]
        self._msg_until = 0.0

        self.collector = Collector(self.window_n)
        reader.on_sample = self.collector.on_sample

        self._build()
        self._select(self.label)
        self._refresh_dataset()
        self.update(0)

    # -- dataset bookkeeping ----------------------------------------------

    def _scan_counts(self) -> dict:
        counts = {}
        for name in mpu_serial.CLASSES:
            folder = self.out_dir / name
            try:
                counts[name] = len(list(folder.glob("*.csv")))
            except OSError:
                counts[name] = 0
        return counts

    # -- construction ------------------------------------------------------

    def _build(self):
        C = self.C
        fig = plt.figure(figsize=(16, 9), dpi=100)
        self.fig = fig
        T.apply_figure(fig)
        try:
            if fig.canvas.manager is not None:
                fig.canvas.manager.set_window_title("MPU6050 gesture collector")
        except Exception:
            pass

        self._build_header()
        self._build_status()
        self._build_live()
        self._build_last()
        self._build_controls()
        self._build_dataset()

        fig.canvas.mpl_connect("key_press_event", self._on_key)

    def _build_header(self):
        fig, C = self.fig, self.C
        fig.text(L_X, 0.952, "GESTURE DATA COLLECTOR", size=19, weight="bold",
                 color=C["text"], va="center", zorder=4)
        rel = self.out_dir.name
        fig.text(L_X, 0.921,
                 f"{self.window_sec:g} s windows · {int(mpu_serial.SAMPLE_HZ)} Hz · "
                 f"{self.window_n} samples × 6 channels · {rel}/<label>/*.csv",
                 size=9, color=C["dim"], va="center", zorder=4)

        self.dot = fig.text(R_X + R_W, 0.952, "● LIVE", size=11, weight="bold",
                            color=C["ok"], ha="right", va="center", zorder=4)
        fig.text(R_X + R_W, 0.921,
                 f"{self.reader.source_name} · {mpu_serial.BAUD_RATE}",
                 size=9, color=C["dim"], ha="right", va="center", zorder=4)

    def _build_status(self):
        fig, C = self.fig, self.C
        T.card(fig, L_X, STAT_Y, (R_X + R_W) - L_X, STAT_H)
        self.state_text = fig.text(L_X + 0.020, STAT_Y + STAT_H / 2, "READY",
                                   size=13, weight="bold", color=C["ok"],
                                   va="center", zorder=4)
        self.detail_text = fig.text(0.190, STAT_Y + STAT_H / 2, "",
                                    size=10, color=C["dim"],
                                    va="center", zorder=4)
        T.pill(fig, PROG_X, PROG_Y, PROG_W, PROG_H, fc=C["track"], z=2)
        self.prog_fill = T.pill(fig, PROG_X, PROG_Y, 0.0, PROG_H,
                                fc=C["ok"], lw=0.0, z=3)
        self.prog_fill.set_visible(False)

    def _wave_axes(self, x, w, *, xlim, xticks_off=True):
        """Accel over gyro, stacked, each with a translucent unit chip."""
        fig, C = self.fig, self.C
        out = []
        specs = (
            (ACC_Y, ACC_H, ACCEL_LIM, [-2, -1, 0, 1, 2],
             ["-2", "-1", "0", "1", "2"], "ACCEL g"),
            # +-250 / -5 s collide in the corner, so the gyro is ticked
            # +-200 / +-100 / 0 instead (GUI_GUIDE 4.3.3)
            (GYR_Y, GYR_H, GYRO_LIM, [-200, -100, 0, 100, 200],
             ["-200", "-100", "0", "100", "200"], "GYRO °/s"),
        )
        for y, h, lim, ticks, ticklabels, unit in specs:
            ax = fig.add_axes([x, y, w, h])
            T.style_axes(ax)          # ★ set_zorder(3): cards would cover this
            ax.set_xlim(*xlim)
            ax.set_ylim(-lim, lim)
            ax.set_yticks(ticks)
            ax.set_yticklabels(ticklabels)
            if xticks_off:
                ax.set_xticks([])
            _chip(fig, x + 0.005, y + h - 0.030, 0.052, 0.025, C["panel"])
            T.label(fig, x + 0.031, y + h - 0.0245, unit, size=7.5,
                    color=C["dim"], ha="center", va="center",
                    upper=False, z=5)   # upper=False or it reads "GYRO °/S"
            lines = [T.GlowLine(ax, c, lw=1.5, layers=2)
                     for c in T.axis_colors()]
            out.append((ax, lines))
        return out

    def _build_live(self):
        fig, C = self.fig, self.C
        T.card(fig, L_X, SIG_Y, L_W, SIG_H)
        T.label(fig, L_X + 0.020, SIG_Y + SIG_H - 0.034, "LIVE SIGNAL",
                size=9, color=C["dim"])
        T.label(fig, L_X + L_W - 0.020, SIG_Y + SIG_H - 0.034,
                f"{HISTORY_SEC:g} s", size=8, color=C["faint"], ha="right")

        panes = self._wave_axes(AX_X, AX_W, xlim=(-HISTORY_SEC, 0.0))
        (self.ax_acc, self.live_acc), (self.ax_gyr, self.live_gyr) = panes

        T.label(fig, AX_X, XLAB_Y, f"-{HISTORY_SEC:g} s", size=7,
                color=C["faint"], weight="normal", upper=False)
        T.label(fig, AX_X + AX_W, XLAB_Y, "now", size=7, color=C["faint"],
                weight="normal", ha="right", upper=False)

    def _build_last(self):
        fig, C = self.fig, self.C
        self.last_card = T.card(fig, R_X, SIG_Y, R_W, SIG_H)
        T.label(fig, R_X + 0.020, SIG_Y + SIG_H - 0.034, "LAST RECORDED SAMPLE",
                size=9, color=C["dim"])
        self.last_info = T.label(fig, R_X + R_W - 0.020, SIG_Y + SIG_H - 0.034,
                                 "nothing yet", size=8, color=C["faint"],
                                 ha="right", upper=False)

        panes = self._wave_axes(RAX_X, RAX_W, xlim=(0.0, self.window_sec))
        (self.ax_lacc, self.last_acc), (self.ax_lgyr, self.last_gyr) = panes
        for group in (self.last_acc, self.last_gyr):
            for ln in group:
                ln.set_visible(False)

        self.last_hint = fig.text(RAX_X + RAX_W / 2, ACC_Y + 0.010,
                                  "press space to record a window",
                                  size=10, color=C["faint"], ha="center",
                                  va="center", zorder=5)
        T.label(fig, RAX_X, XLAB_Y, "0 s", size=7, color=C["faint"],
                weight="normal", upper=False)
        T.label(fig, RAX_X + RAX_W, XLAB_Y, f"{self.window_sec:g} s", size=7,
                color=C["faint"], weight="normal", ha="right", upper=False)

    def _build_controls(self):
        fig, C = self.fig, self.C
        T.card(fig, L_X, BOT_Y, L_W, BOT_H)
        T.label(fig, L_X + 0.020, GES_LBL_Y, "GESTURE", size=9, color=C["dim"])
        self.session_text = T.label(fig, L_X + L_W - 0.020, GES_LBL_Y,
                                    "0 saved this session", size=8,
                                    color=C["faint"], ha="right", upper=False)

        x0, gap, bw = 0.038, 0.008, 0.0995
        self.gesture_buttons = {}
        for i, name in enumerate(ORDER):
            glyph = GLYPHS[name]
            text = f"{i + 1} {glyph} {name.upper()}" if glyph \
                else f"{i + 1}  {name.upper()}"
            btn = T.PillButton(
                fig, x0 + i * (bw + gap), GBTN_Y, bw, GBTN_H, text,
                on_click=lambda b, n=name: self._select(n),
                active_fc=T.class_color(name), size=8.5, key=str(i + 1),
            )
            self.gesture_buttons[name] = btn

        T.label(fig, L_X + 0.020, ACT_LBL_Y, "ACTIONS", size=9, color=C["dim"])
        self.btn_record = T.PillButton(
            fig, 0.038, ABTN_Y, 0.176, ABTN_H, "● RECORD   space",
            on_click=lambda b: self.start_recording(), active_fc=C["bad"],
            size=9.5, key=" ")
        self.btn_delete = T.PillButton(
            fig, 0.218, ABTN_Y, 0.124, ABTN_H, "DELETE   d",
            on_click=lambda b: self.delete_last(), active_fc=C["warn"],
            size=9.5, key="d")
        self.btn_auto = T.PillButton(
            fig, 0.346, ABTN_Y, 0.114, ABTN_H, "AUTO   off",
            on_click=lambda b: self.toggle_auto(), active_fc=C["ok"],
            size=9.5)

        T.label(fig, 0.038, HINT_Y,
                "keys 1-4 gesture · space record · d delete last "
                "(this session only)",
                size=8, color=C["faint"], weight="normal", upper=False)
        self.msg_text = fig.text(0.038, MSG_Y, "", size=9, color=C["dim"],
                                 va="center", zorder=4)

    def _build_dataset(self):
        fig, C = self.fig, self.C
        T.card(fig, R_X, BOT_Y, R_W, BOT_H)
        T.label(fig, R_X + 0.020, DS_LBL_Y, "DATASET", size=9, color=C["dim"])
        self.total_text = T.label(fig, DS_VAL_X, DS_LBL_Y, "0 samples",
                                  size=8, color=C["faint"], ha="right",
                                  upper=False)

        pretty = {"none": "No gesture", "circle": "Circle",
                  "cross": "Cross", "check": "Check"}
        self.ds_fill, self.ds_value = {}, {}
        for name, cy in zip(ORDER, DS_ROW_Y):
            y = cy - DS_BAR_H / 2
            fig.text(DS_NAME_X, cy, pretty[name], size=9, weight="bold",
                     color=T.class_color(name), va="center", zorder=4)
            T.pill(fig, DS_BAR_X, y, DS_BAR_W, DS_BAR_H, fc=C["track"], z=2)
            fill = T.pill(fig, DS_BAR_X, y, 0.0, DS_BAR_H,
                          fc=T.class_color(name), lw=0.0, z=3)
            fill.set_visible(False)
            self.ds_fill[name] = fill
            # counts are pinned to the card's right edge, never chased by the
            # bar, so they cannot be clipped (GUI_GUIDE 4.3.3)
            self.ds_value[name] = fig.text(DS_VAL_X, cy, "0", size=9.5,
                                           weight="bold", color=C["text"],
                                           ha="right", va="center", zorder=4)

    # -- actions -----------------------------------------------------------

    def _select(self, name: str):
        self.label = name
        for key, btn in self.gesture_buttons.items():
            btn.set_active(key == name, color=T.class_color(key))

    def _message(self, text, color=None):
        self.msg_text.set_text(text)
        self.msg_text.set_color(color or self.C["dim"])
        self._msg_until = time.monotonic() + MSG_SEC

    def _live(self) -> bool:
        return self.reader.age() < NO_DATA_SEC

    def start_recording(self):
        if self.state != "idle":
            return
        if not self._live():
            self._message("no data from the board - check the serial port",
                          self.C["warn"])
            return
        self._begin_countdown(time.monotonic())

    def _begin_countdown(self, now):
        self.collector.cancel()
        self.state = "countdown"
        self._t_state = now
        self._auto_at = None

    def toggle_auto(self):
        self.auto = not self.auto
        self.btn_auto.set_active(self.auto, color=self.C["ok"])
        self.btn_auto.set_text(f"AUTO   {'on' if self.auto else 'off'}")
        if self.auto and self.state == "idle":
            self._auto_at = time.monotonic() + AUTO_GAP_SEC
        elif not self.auto:
            self._auto_at = None

    def delete_last(self):
        """Only files written in this session - a stray `d` cannot hurt an
        existing dataset (GUI_GUIDE 2.3)."""
        if not self.saved_paths:
            self._message("nothing recorded in this session to delete",
                          self.C["warn"])
            return
        path = self.saved_paths.pop()
        label = path.parent.name
        try:
            path.unlink()
        except OSError as exc:
            self._message(f"could not delete: {exc}", self.C["bad"])
            return
        self.counts[label] = max(0, self.counts.get(label, 0) - 1)
        self._refresh_dataset()
        self.last_info.set_text(f"deleted {path.name}")
        self.last_info.set_color(self.C["warn"])
        self._message(f"deleted {path.name}", self.C["warn"])
        print(f"deleted {path}")

    # -- state machine -----------------------------------------------------

    def _tick(self, now):
        if self.state == "idle":
            if (self.auto and self._auto_at is not None
                    and now >= self._auto_at and self._live()):
                self._begin_countdown(now)
        elif self.state == "countdown":
            if now - self._t_state >= self.countdown_sec:
                self.collector.arm()
                self.state = "recording"
                self._t_state = now
        elif self.state == "recording":
            data = self.collector.take()
            if data is not None:
                self._finish(data, now)
            elif now - self._t_state > self.window_sec * 3.0 + 1.0:
                # the stream died mid-window; drop it rather than save a short
                # file the trainer would have to skip
                self.collector.cancel()
                self.state = "idle"
                self._auto_at = None
                self._message("recording dropped - the stream stalled",
                              self.C["bad"])

    def _finish(self, data, now):
        label = self.label
        path = save_window(self.out_dir, label, data, self.window_n)
        self.saved_paths.append(path)
        self.counts[label] = self.counts.get(label, 0) + 1
        self.state = "idle"
        self._auto_at = (now + AUTO_GAP_SEC) if self.auto else None

        self._plot_last(data, label)
        self.last_info.set_text(
            f"{label.upper()} · #{self.counts[label]} · {path.name}")
        self.last_info.set_color(T.class_color(label))
        self._flash_until = now + FLASH_SEC
        self._flash_color = T.class_color(label)
        self._refresh_dataset()
        self._message(f"saved {path.name}", T.class_color(label))
        print(f"saved {path}")
        sys.stdout.write("\a")
        sys.stdout.flush()

    def _plot_last(self, data, label):
        x = np.arange(len(data)) / mpu_serial.SAMPLE_HZ
        for i in range(3):
            self.last_acc[i].set_data(x, data[:, i])
            self.last_acc[i].set_visible(True)
            self.last_gyr[i].set_data(x, data[:, 3 + i])
            self.last_gyr[i].set_visible(True)
        self.last_hint.set_visible(False)

    # -- drawing -----------------------------------------------------------

    def _refresh_dataset(self):
        top = max(1, max(self.counts.get(n, 0) for n in ORDER))
        aspect = T.fig_aspect(self.fig)
        for name in ORDER:
            n = self.counts.get(name, 0)
            w = DS_BAR_W * (n / top)
            fill = self.ds_fill[name]
            if w < DS_BAR_H / 3.0:      # a 0-width capsule is a 1 px sliver
                fill.set_visible(False)
            else:
                fill.set_visible(True)
                # pill() bakes its radius in at construction (4.3.2 #3)
                T.set_pill_width(fill, w, h=DS_BAR_H, aspect=aspect)
            self.ds_value[name].set_text(str(n))
        total = sum(self.counts.get(n, 0) for n in ORDER)
        self.total_text.set_text(f"{total} samples")
        self.session_text.set_text(
            f"{len(self.saved_paths)} saved this session")

    def _update_signals(self):
        t, accel, gyro = self.reader.snapshot()
        if len(t) >= 2:
            x = np.asarray(t) - t[-1]
            for i in range(3):
                self.live_acc[i].set_data(x, accel[i])
                self.live_acc[i].set_visible(True)
                self.live_gyr[i].set_data(x, gyro[i])
                self.live_gyr[i].set_visible(True)
        else:
            for i in range(3):
                self.live_acc[i].set_visible(False)
                self.live_gyr[i].set_visible(False)

    def _update_status(self, now):
        C = self.C
        live = self._live()
        self.dot.set_text("● LIVE" if live else "● NO DATA")
        self.dot.set_color(C["ok"] if live else C["warn"])

        if self.state == "recording":
            frac = self.collector.count() / float(self.window_n)
            head = f"RECORDING {self.label.upper()}"
            detail = f"{int(frac * 100)}% of {self.window_sec:g} s window"
            color = C["bad"]
        elif self.state == "countdown":
            elapsed = now - self._t_state
            frac = min(1.0, elapsed / max(1e-6, self.countdown_sec))
            left = max(0.0, self.countdown_sec - elapsed)
            head = f"GET READY {left:.1f} s"
            detail = f"{self.label} — start the gesture on zero"
            color = C["warn"]
        elif not live:
            frac = 0.0
            head = "WAITING FOR BOARD"
            detail = "no samples yet — is another program holding the port?"
            color = C["warn"]
        else:
            frac = 0.0
            head = "READY"
            detail = f"{self.label.capitalize()} selected — press space"
            if self.auto and self._auto_at is not None:
                detail += f" · auto in {max(0.0, self._auto_at - now):.1f} s"
            color = C["ok"]

        self.state_text.set_text(head)
        self.state_text.set_color(color)
        self.detail_text.set_text(detail)

        w = PROG_W * max(0.0, min(1.0, frac))
        if w < PROG_H / 3.0:
            self.prog_fill.set_visible(False)
        else:
            self.prog_fill.set_visible(True)
            self.prog_fill.set_facecolor(color)
            T.set_pill_width(self.prog_fill, w, h=PROG_H,
                             aspect=T.fig_aspect(self.fig))

        self.btn_record.set_active(self.state != "idle", color=color)

    def _update_transients(self, now):
        if now < self._flash_until:
            self.last_card.set_edgecolor(self._flash_color)
            self.last_card.set_linewidth(2.0)
        else:
            self.last_card.set_edgecolor(self.C["card_edge"])
            self.last_card.set_linewidth(1.0)
        if self.msg_text.get_text() and now > self._msg_until:
            self.msg_text.set_text("")

    def update(self, _frame=None):
        now = time.monotonic()
        self._update_signals()
        self._tick(now)
        self._update_status(now)
        self._update_transients(now)
        return ()

    # -- input -------------------------------------------------------------

    def _on_key(self, event):
        key = (event.key or "").lower()
        if key in ("1", "2", "3", "4"):
            self._select(ORDER[int(key) - 1])
        elif key == " ":
            self.start_recording()
        elif key == "d":
            self.delete_last()

    # -- lifecycle ---------------------------------------------------------

    def run(self):
        # an unreferenced FuncAnimation is garbage collected and the screen
        # freezes with no error at all (GUI_GUIDE 4.3.1)
        self.fig._anim = FuncAnimation(self.fig, self.update,
                                       interval=FRAME_MS,
                                       cache_frame_data=False)
        plt.show()

    def close(self):
        self.reader.on_sample = None
        self.reader.close()


# ------------------------------------------------------------------ main ----


def build_app(args) -> App:
    reader = mpu_serial.make_reader(args.port, args.sim, history_sec=HISTORY_SEC)
    out_dir = Path(args.out).expanduser().resolve() if args.out else DEFAULT_OUT
    return App(reader, out_dir, window_sec=args.window,
               countdown_sec=args.countdown, theme=args.theme)


def parse_args(argv=None):
    ap = argparse.ArgumentParser(
        description="Record 200-sample gesture windows into dataset/<label>/.")
    ap.add_argument("-p", "--port", default=None,
                    help="serial port; omit to pick one interactively")
    ap.add_argument("--theme", default="dark", choices=["dark", "light"],
                    help="colour theme (default dark)")
    ap.add_argument("--sim", action="store_true",
                    help="synthetic data, no board required")
    ap.add_argument("--window", type=float, default=2.0,
                    help="window length in seconds (default 2.0 = 200 samples)")
    ap.add_argument("--countdown", type=float, default=1.0,
                    help="seconds of GET READY before recording (default 1.0)")
    ap.add_argument("-o", "--out", default=None,
                    help=f"dataset directory (default {DEFAULT_OUT})")
    return ap.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)
    app = build_app(args)
    print(f"writing to {app.out_dir}")
    try:
        app.run()
    except KeyboardInterrupt:
        pass
    finally:
        app.close()


if __name__ == "__main__":
    main()
