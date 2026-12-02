#!/usr/bin/env python3
"""Real-time gesture-recognition dashboard (GUI_GUIDE.md section 1, demo P5).

    python3 tools/mpu6050_live.py                 # pick a port
    python3 tools/mpu6050_live.py -p /dev/tty.usbmodem1103
    python3 tools/mpu6050_live.py --theme light   # projector insurance
    python3 tools/mpu6050_live.py --sim           # no board needed

Zones, left to right / top to bottom (GUI_GUIDE 1.1):

    (1) header .......... title + LIVE / NO DATA lamp, driven by reader.age()
    (2) waveforms ....... accel +-2 g and gyro +-250 dps, last 5 s, X/Y/Z
                          the blue band is the last 2 s: the model's window
    (3) prediction card . four states, see GUI_GUIDE 1.3
    (4) probability bars  the four softmax classes plus the 75% threshold
    (5) gesture events .. debounced EVT lines, newest first, fading out
    (6) status bar ...... measured inference time / windows / stream rate

Everything is laid out in figure coordinates (0..1) - the constants below are
copied verbatim from GUI_GUIDE 4.3.5, do not re-derive them from a screenshot.

``CONF_THRESHOLD`` also lives in ``Core/Src/main.c``; the two must agree or the
threshold line on screen will not match what the board actually does
(PROJECT_SPEC contract row 12).
"""

from __future__ import annotations

import argparse
import os
import sys
import threading
import time
from collections import deque

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation
from matplotlib.colors import to_rgba
from matplotlib.lines import Line2D

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import mpu_serial  # noqa: E402
import ui_theme as ui  # noqa: E402


# ----------------------------------------------------------------- contract --

#: Must match ``CONF_THRESHOLD`` in Core/Src/main.c (contract row 12).
CONF_THRESHOLD = 75

HISTORY_SEC = 5.0      # waveform x-axis width
ACCEL_LIM = 2.0        # +-2 g      (contract row 4)
GYRO_LIM = 250.0       # +-250 dps  (contract row 5)
FRAME_MS = 50          # 20 fps, plenty for a 100 Hz stream

WINDOW_SEC = mpu_serial.WINDOW_SEC     # 2.0 s - the shaded band
WINDOW_N = mpu_serial.WINDOW_N         # 200 samples
CLASSES = mpu_serial.CLASSES           # none / circle / cross / check

NO_DATA_SEC = 1.0      # age() beyond this -> the lamp goes yellow

# ------------------------------------------------- layout (GUI_GUIDE 4.3.5) --

L_X, L_W = 0.018, 0.462          # left column
R_X, R_W = 0.496, 0.486          # right column
TOP = 0.905                      # bottom edge of the header

PRED_Y, PRED_H = 0.600, 0.305    # PREDICTION        (top right)
PROB_Y, PROB_H = 0.322, 0.262    # CLASS PROBABILITIES
EVTS_Y, EVTS_H = 0.075, 0.231    # GESTURE EVENTS
FOOT_Y, FOOT_H = 0.016, 0.046    # status bar

AX_X, AX_W = 0.056, 0.406        # waveform axes
ACC_Y, ACC_H = 0.545, 0.285      # accelerometer
GYR_Y, GYR_H = 0.205, 0.285      # gyroscope

BAR_X, BAR_W = 0.514, 0.452      # confidence bar
BAR_Y, BAR_H = 0.652, 0.030
PROB_AX = (0.578, 0.352, 0.300, 0.175)   # probability bar axes

EVENT_HOLD_SEC = 1.4             # how long an EVT freezes the prediction card
EVENT_ROWS = 5
EVENT_FADE = (1.00, 0.72, 0.52, 0.38, 0.26)
GLYPHS = {"none": "", "circle": "○", "cross": "✕", "check": "✓"}

PAD = 0.018                      # card inner margin


# ------------------------------------------------------------------ helpers --


def _fit_pill(patch, w: float, h: float) -> None:
    """Resize a capsule, hiding it instead of drawing a 1 px sliver.

    ``pill()`` bakes its corner radius into the BoxStyle at construction, so a
    bare ``set_width()`` draws a broken capsule - ``ui.set_pill_width()`` puts a
    freshly clamped BoxStyle back (GUI_GUIDE 4.3.2 #3), and anything narrower
    than a third of the capsule height is simply not drawn (4.3.3).
    """
    if w < h / 3.0:
        patch.set_visible(False)
        return
    patch.set_visible(True)
    ui.set_pill_width(patch, w)


def _chip(alpha: float = 0.82) -> dict:
    """Translucent plate so an annotation never has a waveform run through it."""
    return dict(
        boxstyle="round,pad=0.34",
        facecolor=to_rgba(ui.C["card"], alpha),
        edgecolor=ui.C["card_edge"],
        linewidth=0.8,
    )


# -------------------------------------------------------------- shared state --


class AiState:
    """``AI`` / ``EVT`` lines plus the sample clock, all behind one lock.

    ``on_line`` and ``on_sample`` are called on the reader thread while the
    animation reads this from the drawing thread (GUI_GUIDE 4.1).
    """

    def __init__(self):
        self._lock = threading.Lock()
        self.t0 = time.monotonic()

        self._probs = [0, 0, 0, 0]
        self._pred = "none"
        self._t_us = 0
        self._windows = 0
        self._have_ai = False

        self._events: deque = deque(maxlen=64)   # newest first
        self._n_events = 0
        self._evt_t = -1e9
        self._evt_name = None
        self._evt_conf = 0

        self._stamps: deque = deque(maxlen=240)  # for the stream rate

    # -- reader thread -----------------------------------------------------

    def on_sample(self, accel_g, gyro_dps, dt):
        now = time.monotonic()
        with self._lock:
            self._stamps.append(now)

    def on_line(self, line: str):
        m = mpu_serial.AI_RE.search(line)
        if m:
            probs = [int(m.group(i)) for i in (1, 2, 3, 4)]
            pred = m.group(5).lower()
            t_us = int(m.group(6))
            with self._lock:
                self._probs = probs
                self._pred = pred
                self._t_us = t_us
                self._windows += 1
                self._have_ai = True
            return

        m = mpu_serial.EVT_RE.search(line)
        if m:
            name = m.group(1).lower()
            now = time.monotonic()
            with self._lock:
                conf = max(self._probs) if self._probs else 0
                self._events.appendleft((now - self.t0, name, conf))
                self._n_events += 1
                self._evt_t = now
                self._evt_name = name
                self._evt_conf = conf

    # -- drawing thread ----------------------------------------------------

    def snapshot(self) -> dict:
        now = time.monotonic()
        with self._lock:
            rate = 0.0
            if len(self._stamps) >= 2:
                span = self._stamps[-1] - self._stamps[0]
                if span > 0.0:
                    rate = (len(self._stamps) - 1) / span
            return dict(
                probs=list(self._probs),
                pred=self._pred,
                t_us=self._t_us,
                windows=self._windows,
                have_ai=self._have_ai,
                events=list(self._events)[:EVENT_ROWS],
                n_events=self._n_events,
                hold=(self._evt_name is not None
                      and (now - self._evt_t) < EVENT_HOLD_SEC),
                evt_name=self._evt_name,
                evt_conf=self._evt_conf,
                rate=rate,
            )


# ---------------------------------------------------------------- dashboard --


class Dashboard:
    """Builds the whole figure once, then ``update()`` only mutates artists."""

    def __init__(self, reader, state: AiState):
        self.reader = reader
        self.state = state

        self.fig = plt.figure(figsize=(16, 9), dpi=100)
        try:
            self.fig.canvas.manager.set_window_title("MPU6050 - gesture AI")
        except Exception:
            pass
        ui.apply_figure(self.fig)

        self._header()
        self._stream_card()
        self._pred_card()
        self._prob_card()
        self._events_card()
        self._footer()

    # -- (1) header --------------------------------------------------------

    def _header(self):
        C = ui.C
        fig = self.fig
        fig.text(L_X, 0.951, "GESTURE AI", fontsize=23, weight="bold",
                 color=C["text"], va="center", zorder=4)
        fig.text(L_X, 0.920,
                 "MPU6050 · STM32F446RE · on-device neural network"
                 " · 4 Hz inference",
                 fontsize=9, color=C["dim"], va="center", zorder=4)

        self.lamp = fig.text(R_X + R_W, 0.951, "● LIVE", fontsize=11.5,
                             weight="bold", color=C["ok"], ha="right",
                             va="center", zorder=4)
        src = self.reader.source_name
        if self.reader.is_sim:
            src = "sim · synthetic data"
        else:
            src = f"{src} · {mpu_serial.BAUD_RATE} 8N1"
        fig.text(R_X + R_W, 0.920, src, fontsize=9, color=C["faint"],
                 ha="right", va="center", zorder=4)

    # -- (2) waveforms -----------------------------------------------------

    def _stream_card(self):
        C = ui.C
        fig = self.fig
        ui.card(fig, L_X, EVTS_Y, L_W, TOP - EVTS_Y)

        ui.label(fig, L_X + PAD, TOP - 0.032, "Sensor stream", size=9,
                 color=C["dim"], va="center")
        ui.label(fig, L_X + L_W - PAD, TOP - 0.032, f"{HISTORY_SEC:.0f} s",
                 size=9, color=C["faint"], ha="right", va="center",
                 upper=False)

        self.ax_acc = fig.add_axes([AX_X, ACC_Y, AX_W, ACC_H])
        self.ax_gyr = fig.add_axes([AX_X, GYR_Y, AX_W, GYR_H])

        cols = ui.axis_colors()          # X red / Y green / Z blue
        self.acc_lines = []
        self.gyr_lines = []
        self.bands = []

        specs = (
            (self.ax_acc, ACCEL_LIM, [-2, -1, 0, 1, 2], self.acc_lines),
            # +-200 / +-100 / 0 so the bottom tick cannot collide with "-5 s"
            (self.ax_gyr, GYRO_LIM, [-200, -100, 0, 100, 200], self.gyr_lines),
        )
        for ax, lim, ticks, store in specs:
            ax.set_xlim(-HISTORY_SEC, 0.0)
            ax.set_ylim(-lim * 1.08, lim * 1.08)
            ax.set_xticks([])
            ax.set_yticks(ticks)
            ui.style_axes(ax)            # <- zorder 3: without it the cards win

            # the model's 2 s window.  axvspan() is a Rectangle in mpl >= 3.7,
            # so it is moved with set_x()/set_width(), never set_xy().
            band = ax.axvspan(-WINDOW_SEC, 0.0, facecolor=C["accent"],
                              alpha=0.085, lw=0, zorder=1)
            ax.axvline(-WINDOW_SEC, color=C["accent"], lw=1.0, alpha=0.55,
                       zorder=2)
            self.bands.append(band)

            for c in cols:
                store.append(ui.GlowLine(ax, c, lw=1.5))

        ui.label(fig, AX_X, ACC_Y + ACC_H + 0.013, "ACCELEROMETER g",
                 size=8.5, color=C["dim"], upper=False)
        ui.label(fig, AX_X, GYR_Y + GYR_H + 0.013, "GYROSCOPE °/s",
                 size=8.5, color=C["dim"], upper=False)

        for i, (name, col) in enumerate(zip("XYZ", cols)):
            fig.text(AX_X + AX_W - 0.040 + 0.020 * i,
                     ACC_Y + ACC_H + 0.013, name, fontsize=8.5,
                     weight="bold", color=col, zorder=4)

        self.ax_acc.text(-WINDOW_SEC / 2.0, ACCEL_LIM * 0.70,
                         f"model window · {WINDOW_SEC:.0f} s",
                         ha="center", va="center", fontsize=8,
                         color=C["accent"], zorder=6, bbox=_chip())

        fig.text(AX_X, GYR_Y - 0.024, f"-{HISTORY_SEC:.0f} s", fontsize=7.5,
                 color=C["faint"], va="center", zorder=4)
        fig.text(AX_X + AX_W, GYR_Y - 0.024, "now", fontsize=7.5,
                 color=C["faint"], ha="right", va="center", zorder=4)

        fig.text(L_X + L_W / 2.0, GYR_Y - 0.062,
                 "the shaded band is what the network classifies",
                 fontsize=8.5, color=C["dim"], ha="center", va="center",
                 zorder=4)
        fig.text(L_X + L_W / 2.0, GYR_Y - 0.090,
                 f"{WINDOW_N} samples × 6 channels, slid forward"
                 f" every 0.25 s",
                 fontsize=8, color=C["faint"], ha="center", va="center",
                 zorder=4)

    # -- (3) prediction ----------------------------------------------------

    def _pred_card(self):
        C = ui.C
        fig = self.fig

        # translucent halo behind the card, lit only while an EVT is held.
        # card() forces alpha=1.0, and Patch.set_alpha() overrides the alpha of
        # any facecolor set afterwards -> set_alpha(None) first (4.3.2 #1).
        self.pred_glow = ui.card(fig, R_X - 0.006, PRED_Y - 0.006,
                                 R_W + 0.012, PRED_H + 0.012,
                                 fc="none", ec="none", lw=0.0, z=-1)
        self.pred_glow.set_alpha(None)
        self.pred_glow.set_facecolor((0, 0, 0, 0))

        self.pred_card = ui.card(fig, R_X, PRED_Y, R_W, PRED_H)

        ui.label(fig, R_X + PAD, PRED_Y + PRED_H - 0.032, "Prediction",
                 size=9, color=C["dim"], va="center")

        bw, bh = 0.074, 0.026
        self.evt_badge = ui.pill(fig, R_X + R_W - PAD - bw,
                                 PRED_Y + PRED_H - 0.032 - bh / 2.0, bw, bh,
                                 fc=C["accent"], z=2)
        self.evt_badge_txt = fig.text(R_X + R_W - PAD - bw / 2.0,
                                      PRED_Y + PRED_H - 0.032, "EVENT",
                                      fontsize=8, weight="bold",
                                      color=C["bg"], ha="center", va="center",
                                      zorder=5)
        self.evt_badge.set_visible(False)
        self.evt_badge_txt.set_visible(False)

        self.pred_glyph = fig.text(R_X + 0.062, 0.776, "", fontsize=44,
                                   color=C["dim"], ha="center", va="center",
                                   zorder=4)
        self.pred_name = fig.text(R_X + 0.112, 0.780, "WAITING", fontsize=30,
                                  weight="bold", color=C["dim"], ha="left",
                                  va="center", zorder=4)
        self.pred_sub = fig.text(R_X + 0.113, 0.727,
                                 "for data from the board", fontsize=10,
                                 color=C["faint"], ha="left", va="center",
                                 zorder=4)

        ui.pill(fig, BAR_X, BAR_Y, BAR_W, BAR_H, fc=C["track"], z=1)
        self.conf_fill = ui.pill(fig, BAR_X, BAR_Y, 0.0, BAR_H,
                                 fc=C["none"], z=2)
        self.conf_fill.set_visible(False)

        notch_x = BAR_X + BAR_W * (CONF_THRESHOLD / 100.0)
        fig.add_artist(Line2D([notch_x, notch_x],
                              [BAR_Y - 0.006, BAR_Y + BAR_H + 0.006],
                              transform=fig.transFigure, color=C["text"],
                              lw=1.4, alpha=0.85, zorder=5))
        fig.text(notch_x, BAR_Y - 0.020, f"threshold {CONF_THRESHOLD}%",
                 fontsize=8, color=C["faint"], ha="center", va="center",
                 zorder=4)

    # -- (4) class probabilities -------------------------------------------

    def _prob_card(self):
        C = ui.C
        fig = self.fig
        ui.card(fig, R_X, PROB_Y, R_W, PROB_H)
        ui.label(fig, R_X + PAD, PROB_Y + PROB_H - 0.028, "Class probabilities",
                 size=9, color=C["dim"], va="center")

        px, py, pw, ph = PROB_AX
        row_h = ph / len(CLASSES)
        bar_h = 0.019

        self.prob_tracks = []
        self.prob_fills = []
        self.prob_names = []
        self.prob_vals = []

        for i, name in enumerate(CLASSES):
            cy = py + ph - (i + 0.5) * row_h
            ui.pill(fig, px, cy - bar_h / 2.0, pw, bar_h, fc=C["track"], z=1)
            fill = ui.pill(fig, px, cy - bar_h / 2.0, 0.0, bar_h,
                           fc=ui.class_color(name), z=2)
            fill.set_visible(False)
            self.prob_fills.append(fill)

            self.prob_names.append(
                fig.text(R_X + PAD, cy, name, fontsize=9.5, weight="bold",
                         color=C["dim"], ha="left", va="center", zorder=4))
            # right-aligned inside the card so the value never rides the bar
            # end and gets clipped by the card edge (GUI_GUIDE 4.3.3)
            self.prob_vals.append(
                fig.text(R_X + R_W - PAD, cy, "0%", fontsize=9.5,
                         weight="bold", color=C["faint"], ha="right",
                         va="center", zorder=4))

        self.ax_prob = fig.add_axes(list(PROB_AX))
        self.ax_prob.set_xlim(0.0, 1.0)
        self.ax_prob.set_ylim(0.0, 1.0)
        self.ax_prob.set_xticks([])
        self.ax_prob.set_yticks([])
        ui.style_axes(self.ax_prob, grid=False)
        self.ax_prob.axvline(CONF_THRESHOLD / 100.0, color=C["text"],
                             lw=1.0, ls="--", alpha=0.55, zorder=5)

        fig.text(px + pw * (CONF_THRESHOLD / 100.0), py + ph + 0.012,
                 f"{CONF_THRESHOLD}%", fontsize=7.5, color=C["faint"],
                 ha="center", va="center", zorder=4)

    # -- (5) gesture events ------------------------------------------------

    def _events_card(self):
        C = ui.C
        fig = self.fig
        ui.card(fig, R_X, EVTS_Y, R_W, EVTS_H)
        ui.label(fig, R_X + PAD, EVTS_Y + EVTS_H - 0.028, "Gesture events",
                 size=9, color=C["dim"], va="center")
        self.evt_total = ui.label(fig, R_X + R_W - PAD,
                                  EVTS_Y + EVTS_H - 0.028, "0 total", size=9,
                                  color=C["faint"], ha="right", va="center",
                                  upper=False)

        self.evt_rows = []
        y0 = EVTS_Y + EVTS_H - 0.066
        for i in range(EVENT_ROWS):
            y = y0 - i * 0.036
            t_txt = fig.text(R_X + PAD, y, "", fontsize=9, color=C["faint"],
                             ha="left", va="center", zorder=4,
                             family="DejaVu Sans Mono")
            dot = fig.text(R_X + 0.082, y, "", fontsize=9, ha="left",
                           va="center", zorder=4)
            name = fig.text(R_X + 0.104, y, "", fontsize=9.5, weight="bold",
                            ha="left", va="center", zorder=4)
            conf = fig.text(R_X + R_W - PAD, y, "", fontsize=8.5,
                            color=C["faint"], ha="right", va="center",
                            zorder=4)
            self.evt_rows.append((t_txt, dot, name, conf))

    # -- (6) status bar ----------------------------------------------------

    def _footer(self):
        C = ui.C
        fig = self.fig
        ui.card(fig, L_X, FOOT_Y, R_X + R_W - L_X, FOOT_H, fc=C["panel"])
        cy = FOOT_Y + FOOT_H / 2.0
        self.foot_left = fig.text(L_X + PAD, cy, "", fontsize=9,
                                  color=C["dim"], va="center", zorder=4)
        fig.text(R_X + R_W - PAD, cy,
                 "int8 1D-CNN · 4 classes · "
                 f"{WINDOW_N} × 6 window · Cortex-M4, on device",
                 fontsize=9, color=C["faint"], ha="right", va="center",
                 zorder=4)

    # ------------------------------------------------------------- update --

    def update(self, _frame=None):
        C = ui.C
        st = self.state.snapshot()

        self._update_waves()
        self._update_lamp()
        self._update_pred(st, C)
        self._update_probs(st, C)
        self._update_events(st, C)
        self._update_footer(st)
        return []

    def _update_waves(self):
        t, accel, gyro = self.reader.snapshot()
        if t:
            now = t[-1]
            x = np.asarray(t, dtype=float) - now
            keep = x >= -HISTORY_SEC
            x = x[keep]
            for store, chans in ((self.acc_lines, accel), (self.gyr_lines, gyro)):
                for gl, ch in zip(store, chans):
                    y = np.asarray(ch, dtype=float)[keep]
                    gl.set_data(x, y)
        else:
            for gl in self.acc_lines + self.gyr_lines:
                gl.set_data([], [])

        # Rectangle in matplotlib >= 3.7: set_x()/set_width(), not set_xy()
        for band in self.bands:
            band.set_x(-WINDOW_SEC)
            band.set_width(WINDOW_SEC)

    def _update_lamp(self):
        C = ui.C
        if self.reader.age() < NO_DATA_SEC:
            self.lamp.set_text("● LIVE")
            self.lamp.set_color(C["ok"])
        else:
            self.lamp.set_text("● NO DATA")
            self.lamp.set_color(C["warn"])

    def _update_pred(self, st, C):
        probs = st["probs"]
        pred = st["pred"] if st["pred"] in CLASSES else "none"
        conf = probs[CLASSES.index(pred)] if probs else 0

        event = bool(st["hold"])
        if not st["have_ai"]:
            name, sub, col = "WAITING", "for data from the board", C["dim"]
            glyph, hit, value = "", False, 0
        elif event:
            ev = st["evt_name"]
            col = ui.class_color(ev)
            name = ev.upper()
            value = st["evt_conf"]
            sub = f"gesture detected · {value}% confidence"
            glyph, hit = GLYPHS.get(ev, ""), True
        elif pred != "none" and conf >= CONF_THRESHOLD:
            col = ui.class_color(pred)
            name = pred.upper()
            sub = f"confidence {conf}%"
            glyph, hit, value = GLYPHS.get(pred, ""), True, conf
        elif pred == "none":
            name, col = "NO GESTURE", C["dim"]
            sub = f"none {conf}% · waiting for a gesture"
            glyph, hit, value = "", False, conf
        else:
            name, col = "NO GESTURE", C["dim"]
            sub = (f"best guess {pred} {conf}% · below the "
                   f"{CONF_THRESHOLD}% threshold")
            glyph, hit, value = "", False, conf

        self.pred_name.set_text(name)
        self.pred_name.set_color(col)
        self.pred_glyph.set_text(glyph)
        self.pred_glyph.set_color(col)
        self.pred_sub.set_text(sub)
        self.pred_sub.set_color(C["text"] if hit else C["faint"])

        # confidence bar: a full-length grey bar reads as a detection, so the
        # idle colour is dropped to alpha 0.5 (GUI_GUIDE 4.3.3)
        self.conf_fill.set_facecolor(col if hit else C["none"])
        self.conf_fill.set_alpha(1.0 if hit else 0.5)
        _fit_pill(self.conf_fill, BAR_W * (value / 100.0), BAR_H)

        if event:
            self.pred_card.set_edgecolor(col)
            self.pred_card.set_linewidth(2.0)
            self.pred_glow.set_facecolor(to_rgba(col, 0.20))
            self.evt_badge.set_facecolor(col)
            self.evt_badge.set_visible(True)
            self.evt_badge_txt.set_visible(True)
        else:
            self.pred_card.set_edgecolor(C["card_edge"])
            self.pred_card.set_linewidth(1.0)
            self.pred_glow.set_facecolor((0, 0, 0, 0))
            self.evt_badge.set_visible(False)
            self.evt_badge_txt.set_visible(False)

    def _update_probs(self, st, C):
        probs = st["probs"]
        top = max(probs) if probs else 0
        _px, _py, pw, _ph = PROB_AX
        for i, name in enumerate(CLASSES):
            p = probs[i] if i < len(probs) else 0
            lead = st["have_ai"] and p == top and p > 0
            fill = self.prob_fills[i]
            fill.set_facecolor(ui.class_color(name))
            fill.set_alpha(1.0 if lead else 0.42)
            _fit_pill(fill, pw * (p / 100.0), fill.get_height())
            self.prob_names[i].set_color(C["text"] if lead else C["dim"])
            self.prob_vals[i].set_text(f"{p}%")
            self.prob_vals[i].set_color(
                ui.class_color(name) if lead else C["faint"])

    def _update_events(self, st, C):
        evts = st["events"]
        self.evt_total.set_text(f"{st['n_events']} total")
        for i, (t_txt, dot, name, conf) in enumerate(self.evt_rows):
            if i < len(evts):
                t_rel, ev, pct = evts[i]
                a = EVENT_FADE[i] if i < len(EVENT_FADE) else EVENT_FADE[-1]
                col = ui.class_color(ev)
                t_txt.set_text(f"{t_rel:6.1f} s")
                t_txt.set_alpha(a * 0.9)
                dot.set_text("●")
                dot.set_color(col)
                dot.set_alpha(a)
                name.set_text(ev.upper())
                name.set_color(col)
                name.set_alpha(a)
                conf.set_text(f"{pct}%")
                conf.set_alpha(a * 0.8)
            else:
                for art in (t_txt, dot, name, conf):
                    art.set_text("")

    def _update_footer(self, st):
        ms = st["t_us"] / 1000.0
        infer = f"{ms:.2f} ms" if st["t_us"] else "-- ms"
        self.foot_left.set_text(
            f"inference {infer}     windows classified {st['windows']}"
            f"     stream {st['rate']:.1f} Hz"
            f"     events {st['n_events']}"
        )


# --------------------------------------------------------------------- main --


def build(reader, theme: str = "dark"):
    """Wire a reader to a fresh dashboard.  Returns ``(dashboard, state)``."""
    ui.use(theme)
    state = AiState()
    reader.on_line = state.on_line
    reader.on_sample = state.on_sample
    return Dashboard(reader, state), state


def parse_args(argv=None):
    ap = argparse.ArgumentParser(
        description="MPU6050 real-time gesture recognition dashboard")
    ap.add_argument("-p", "--port", default=None,
                    help="serial port (omitted = pick from a list)")
    ap.add_argument("--theme", default="dark", choices=["dark", "light"],
                    help="colour scheme (default: dark)")
    ap.add_argument("--sim", action="store_true",
                    help="synthetic data, no board required")
    return ap.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)
    reader = mpu_serial.make_reader(args.port, args.sim,
                                    history_sec=HISTORY_SEC)
    dash, _state = build(reader, args.theme)

    print(f"source={reader.source_name}  theme={args.theme}  "
          f"threshold={CONF_THRESHOLD}%   (close the window to quit)")

    # keep a reference or the animation is garbage-collected and the screen
    # silently freezes (GUI_GUIDE 4.3.1)
    dash.fig._anim = FuncAnimation(
        dash.fig, dash.update, interval=FRAME_MS, blit=False,
        cache_frame_data=False,
    )
    try:
        plt.show()
    except KeyboardInterrupt:
        pass
    finally:
        reader.close()
    return 0


if __name__ == "__main__":
    sys.exit(main())
