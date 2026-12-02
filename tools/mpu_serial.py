"""Serial layer shared by the three MPU6050 interfaces.

GUI_GUIDE.md 4.1 is the contract for this module.  The three UIs only ever
touch the members listed there, so swapping a real board for ``--sim`` needs
no UI code at all.

Firmware line format (PROJECT_SPEC.md 4.4, contract row 11)::

    A[mg]    -12     34   1002 | G[0.1dps]      5    -12      3
    AI 2 95 1 2 pred=circle t_us=1234
    EVT circle

Change the firmware output format and LINE_RE / AI_RE / EVT_RE must change
with it.
"""

from __future__ import annotations

import math
import random
import re
import sys
import threading
import time
from collections import deque

import serial
from serial.tools import list_ports

# ---------------------------------------------------------------- contract --

BAUD_RATE = 115200
SAMPLE_HZ = 100.0
WINDOW_SEC = 2.0
WINDOW_N = 200
CLASSES = ["none", "circle", "cross", "check"]

LINE_RE = re.compile(
    r"A\[mg\]\s+(-?\d+)\s+(-?\d+)\s+(-?\d+)\s*\|\s*"
    r"G\[0\.1dps\]\s+(-?\d+)\s+(-?\d+)\s+(-?\d+)"
)
AI_RE = re.compile(r"AI\s+(\d+)\s+(\d+)\s+(\d+)\s+(\d+)\s+pred=(\w+)\s+t_us=(\d+)")
EVT_RE = re.compile(r"EVT\s+(\w+)")

ST_LINK_VID = 0x0483


# -------------------------------------------------------------- port picker --


def find_port(preset: str | None = None) -> str:
    """Return a serial port path, asking the user when *preset* is None.

    The ST-LINK VCP (VID 0x0483) is offered as the default, so pressing Enter
    is always the right answer on a Nucleo.  macOS renumbers usbmodem ports on
    every replug, which is why nobody should be typing the name by hand.
    """
    if preset:
        return preset

    ports = list(list_ports.comports())
    if not ports:
        raise SystemExit("No serial ports found. Is the board plugged in?")

    default = 0
    for i, p in enumerate(ports):
        if p.vid == ST_LINK_VID:
            default = i
            break

    print("Available serial ports:")
    for i, p in enumerate(ports):
        mark = "  <-- ST-LINK (default)" if i == default else ""
        print(f"  [{i}] {p.device:<34} {p.description or 'n/a'}{mark}")

    try:
        raw = input(f"Select port number (press Enter for {default}) : ").strip()
    except EOFError:
        raw = ""
    if not raw:
        return ports[default].device
    try:
        return ports[int(raw)].device
    except (ValueError, IndexError):
        raise SystemExit(f"Not a valid selection: {raw!r}")


# ------------------------------------------------------------- reader base --


class _ReaderBase:
    """Rolling history plus two callbacks, both fired on the reader thread.

    Anything shared with the drawing thread must be locked - the UIs do this in
    their AiState / Collector / Attitude classes.
    """

    is_sim = False
    source_name = "?"

    def __init__(self, history_sec: float = 5.0):
        self.history_sec = history_sec
        maxlen = max(2, int(history_sec * SAMPLE_HZ))

        self.t: deque[float] = deque(maxlen=maxlen)
        self.accel = [deque(maxlen=maxlen) for _ in range(3)]
        self.gyro = [deque(maxlen=maxlen) for _ in range(3)]
        self.n_samples = 0

        self.on_sample = None  # (accel_g, gyro_dps, dt) -> None
        self.on_line = None  # (line: str) -> None

        self._lock = threading.Lock()
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self._t0 = time.monotonic()
        self._last_rx = 0.0
        self._last_t = None

    # -- shared state ------------------------------------------------------

    def _push(self, ax, ay, az, gx, gy, gz):
        now = time.monotonic()
        ts = now - self._t0
        dt = (ts - self._last_t) if self._last_t is not None else 1.0 / SAMPLE_HZ
        self._last_t = ts

        with self._lock:
            self.t.append(ts)
            self.accel[0].append(ax)
            self.accel[1].append(ay)
            self.accel[2].append(az)
            self.gyro[0].append(gx)
            self.gyro[1].append(gy)
            self.gyro[2].append(gz)
            self.n_samples += 1
            self._last_rx = now

        if self.on_sample is not None:
            self.on_sample((ax, ay, az), (gx, gy, gz), dt)

    def snapshot(self):
        """Copy of (t, accel, gyro) for drawing - deques mutate under you."""
        with self._lock:
            return (
                list(self.t),
                [list(c) for c in self.accel],
                [list(c) for c in self.gyro],
            )

    def age(self) -> float:
        """Seconds since the last sample; inf when nothing has arrived yet."""
        with self._lock:
            if self._last_rx == 0.0:
                return math.inf
            return time.monotonic() - self._last_rx

    def _emit_line(self, line: str):
        if self.on_line is not None:
            self.on_line(line)

    # -- thread ------------------------------------------------------------

    def start(self):
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()
        return self

    def close(self):
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=1.0)

    def _run(self):  # pragma: no cover - overridden
        raise NotImplementedError


# ----------------------------------------------------------- serial reader --


class SerialReader(_ReaderBase):
    def __init__(self, port: str, history_sec: float = 5.0):
        super().__init__(history_sec)
        self.port = port
        self.source_name = port
        self._ser = serial.Serial(port, BAUD_RATE, timeout=0.2)

    def _run(self):
        buf = b""
        while not self._stop.is_set():
            try:
                chunk = self._ser.read(256)
            except serial.SerialException:
                break
            if not chunk:
                continue
            buf += chunk
            while b"\n" in buf:
                raw, buf = buf.split(b"\n", 1)
                line = raw.decode("ascii", "replace").strip()
                if not line:
                    continue
                self._emit_line(line)
                m = LINE_RE.search(line)
                if m:
                    ax, ay, az, gx, gy, gz = (int(v) for v in m.groups())
                    # mg -> g, 0.1 dps -> dps
                    self._push(
                        ax / 1000.0, ay / 1000.0, az / 1000.0,
                        gx / 10.0, gy / 10.0, gz / 10.0,
                    )

    def close(self):
        super().close()
        try:
            self._ser.close()
        except Exception:
            pass


# -------------------------------------------------------------- sim reader --


class SimReader(_ReaderBase):
    """Synthetic 100 Hz source so the UIs can run with no board attached.

    Cycle: 2.5 s at rest -> one random gesture for 2 s -> EVT -> back to rest,
    with an ``AI`` line every 25 samples, exactly like the firmware.  The UIs
    cannot tell it apart from a real board - which is the point for rehearsal,
    and also why it must never be passed off as a live demo.
    """

    is_sim = True
    source_name = "sim"

    IDLE_SEC = 2.5
    GEST_SEC = 2.0

    def __init__(self, history_sec: float = 5.0, seed: int | None = None):
        super().__init__(history_sec)
        self._rng = random.Random(seed)
        self._phase = "idle"
        self._phase_t = 0.0
        self._gesture = "none"
        self._n = 0

    # gesture waveforms - each class gets a visibly different signature
    def _gesture_sample(self, name: str, u: float):
        tau = 2.0 * math.pi * u
        env = math.sin(math.pi * u) ** 2  # fade in/out, zero at both ends
        if name == "circle":
            ax = 0.45 * math.cos(tau) * env
            ay = 0.45 * math.sin(tau) * env
            az = 1.0 + 0.12 * math.sin(2 * tau) * env
            gx = 150.0 * math.sin(tau) * env
            gy = 150.0 * math.cos(tau) * env
            gz = 40.0 * math.sin(3 * tau) * env
        elif name == "cross":
            s1 = math.sin(2.0 * tau)
            s2 = math.sin(4.0 * tau + 1.1)
            ax = 0.8 * s1 * env
            ay = 0.7 * s2 * env
            az = 1.0 + 0.3 * s1 * env
            gx = 230.0 * s2 * env
            gy = -210.0 * s1 * env
            gz = 120.0 * math.sin(6.0 * tau) * env
        elif name == "check":
            # down-stroke then a longer up-stroke
            k = -1.0 if u < 0.38 else 1.0
            ax = 0.6 * k * env
            ay = -0.5 * k * math.cos(tau) * env
            az = 1.0 + 0.45 * k * env
            gx = 120.0 * k * env
            gy = 190.0 * k * math.sin(tau) * env
            gz = -80.0 * k * env
        else:
            ax = ay = 0.0
            az = 1.0
            gx = gy = gz = 0.0
        return ax, ay, az, gx, gy, gz

    def _probs_for(self, name: str, strong: bool):
        """Four integer percentages summing to 100, peaked on *name*."""
        idx = CLASSES.index(name) if name in CLASSES else 0
        top = self._rng.randint(93, 99) if strong else self._rng.randint(55, 70)
        rest = 100 - top
        probs = [0, 0, 0, 0]
        probs[idx] = top
        others = [i for i in range(4) if i != idx]
        for i in others[:-1]:
            take = self._rng.randint(0, rest)
            probs[i] = take
            rest -= take
        probs[others[-1]] = rest
        return probs

    def _run(self):
        dt = 1.0 / SAMPLE_HZ
        next_t = time.monotonic()
        while not self._stop.is_set():
            next_t += dt
            sleep = next_t - time.monotonic()
            if sleep > 0:
                time.sleep(sleep)
            else:
                next_t = time.monotonic()

            self._phase_t += dt

            if self._phase == "idle":
                ax, ay, az, gx, gy, gz = self._gesture_sample("none", 0.0)
                if self._phase_t >= self.IDLE_SEC:
                    self._phase = "gesture"
                    self._phase_t = 0.0
                    self._gesture = self._rng.choice(["circle", "cross", "check"])
            else:
                u = min(1.0, self._phase_t / self.GEST_SEC)
                ax, ay, az, gx, gy, gz = self._gesture_sample(self._gesture, u)
                if self._phase_t >= self.GEST_SEC:
                    self._emit_line(f"EVT {self._gesture}")
                    self._phase = "idle"
                    self._phase_t = 0.0

            # sensor noise
            ax += self._rng.gauss(0, 0.012)
            ay += self._rng.gauss(0, 0.012)
            az += self._rng.gauss(0, 0.012)
            gx += self._rng.gauss(0, 1.2)
            gy += self._rng.gauss(0, 1.2)
            gz += self._rng.gauss(0, 1.2)

            # clamp to the real full-scale ranges so --sim saturates like the
            # board does (contract rows 4 and 5)
            ax, ay, az = (max(-2.0, min(2.0, v)) for v in (ax, ay, az))
            gx, gy, gz = (max(-250.0, min(250.0, v)) for v in (gx, gy, gz))

            self._emit_line(
                f"A[mg] {round(ax * 1000):6d} {round(ay * 1000):6d} {round(az * 1000):6d}"
                f" | G[0.1dps] {round(gx * 10):6d} {round(gy * 10):6d} {round(gz * 10):6d}"
            )
            self._push(ax, ay, az, gx, gy, gz)

            self._n += 1
            if self._n % 25 == 0:  # 4 Hz, same as INFER_EVERY_N
                active = self._phase == "gesture" and self._phase_t > 0.9
                name = self._gesture if active else "none"
                probs = self._probs_for(name, strong=active)
                t_us = self._rng.randint(1700, 1900)
                self._emit_line(
                    f"AI {probs[0]} {probs[1]} {probs[2]} {probs[3]} "
                    f"pred={name} t_us={t_us}"
                )


# ----------------------------------------------------------------- factory --


def make_reader(port_arg: str | None = None, sim: bool = False,
                history_sec: float = 5.0) -> _ReaderBase:
    """Build a started reader.  ``sim=True`` needs no hardware at all."""
    if sim:
        return SimReader(history_sec=history_sec).start()
    port = find_port(port_arg)
    try:
        return SerialReader(port, history_sec=history_sec).start()
    except serial.SerialException as exc:
        raise SystemExit(
            f"Could not open {port}: {exc}\n"
            "The VCP is exclusive - close any other serial console first "
            "(lsof | grep usbmodem)."
        )


if __name__ == "__main__":
    # Smoke test: tools/mpu_serial.py --sim  prints a few lines and exits.
    r = make_reader(sim="--sim" in sys.argv)
    r.on_line = lambda ln: print(ln)
    try:
        time.sleep(3.0)
    except KeyboardInterrupt:
        pass
    finally:
        r.close()
    print(f"samples={r.n_samples} age={r.age():.3f}s source={r.source_name}")
