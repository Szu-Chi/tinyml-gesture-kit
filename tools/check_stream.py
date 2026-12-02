#!/usr/bin/env python3
"""Check that the board's UART output follows PROTOCOL.md.

    python3 tools/check_stream.py                 # pick a port, listen 10 s
    python3 tools/check_stream.py -p COM5 -t 20   # Windows, 20 s
    python3 tools/check_stream.py --sim           # self-test, no board needed

The three GUIs ignore every line their regular expressions do not match, so a
small format error shows up only as an empty screen.  This tool listens for a
while and prints what it heard: the rate of the sensor lines (should be
100 Hz), their value ranges, the AI and EVT lines (after the model is
deployed), and every line that matched none of the three formats.

It uses exactly the same parser as the GUIs (``mpu_serial.LINE_RE`` /
``AI_RE`` / ``EVT_RE``), so "OK" here means the GUIs will understand the line.
Only one program can open the serial port at a time: close the serial
monitor and the GUIs first.
"""

from __future__ import annotations

import argparse
import os
import re
import sys
import threading
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import mpu_serial  # noqa: E402

CLASSES = mpu_serial.CLASSES

SENSOR_HZ = mpu_serial.SAMPLE_HZ          # 100 Hz
AI_HZ = SENSOR_HZ / 25.0                  # one AI line every 25 samples = 4 Hz
ACC_MAX_MG = 2010                         # +-2 g full scale, a little slack
GYR_MAX_DDPS = 2510                       # +-250 dps full scale, in 0.1 dps
MAX_SHOWN = 8                             # unmatched lines printed verbatim

# starts like one of the three data lines but did not parse -> format error
_SUSPECT_RE = re.compile(r"(A\s*\[|G\s*\[|AI\s+-?\d|EVT\b)", re.IGNORECASE)
_SPLIT_RE = re.compile(r"[\s,;|:=]+")
_NUM_RE = re.compile(r"[-+]?\d+(\.\d+)?")


class StreamStats:
    """Classifies lines the way the GUIs do and keeps the numbers."""

    def __init__(self):
        self._lock = threading.Lock()
        self.sensor_t: list[float] = []
        self.sensor_v: list[tuple[int, ...]] = []
        self.ai_t: list[float] = []
        self.ai: list[tuple[list[int], str, int]] = []
        self.evt: list[str] = []
        self.other: dict[str, int] = {}
        self.suspect: dict[str, int] = {}

    def feed(self, line: str, t: float | None = None) -> None:
        t = time.monotonic() if t is None else t
        line = line.strip()
        if not line:
            return
        with self._lock:
            m = mpu_serial.LINE_RE.search(line)
            if m:
                self.sensor_t.append(t)
                self.sensor_v.append(tuple(int(v) for v in m.groups()))
                return
            m = mpu_serial.AI_RE.search(line)
            if m:
                probs = [int(m.group(i)) for i in (1, 2, 3, 4)]
                self.ai_t.append(t)
                self.ai.append((probs, m.group(5), int(m.group(6))))
                return
            m = mpu_serial.EVT_RE.search(line)
            if m:
                self.evt.append(m.group(1))
                return
            # a line that starts like a data line but did not parse is almost
            # certainly a format error; anything else is a boot / debug message
            numbers = sum(1 for tok in _SPLIT_RE.split(line) if _NUM_RE.fullmatch(tok))
            looks_like_data = _SUSPECT_RE.match(line) or numbers >= 4
            bucket = self.suspect if looks_like_data else self.other
            bucket[line] = bucket.get(line, 0) + 1


def _rate(ts: list[float]) -> float:
    if len(ts) < 2 or ts[-1] <= ts[0]:
        return 0.0
    return (len(ts) - 1) / (ts[-1] - ts[0])


def report(st: StreamStats, seconds: float, source: str) -> int:
    """Print the summary; return the number of problems found."""
    problems = 0

    def ok(msg):
        print(f"  [OK] {msg}")

    def bad(msg):
        nonlocal problems
        problems += 1
        print(f"  [!!] {msg}")

    def info(msg):
        print(f"       {msg}")

    print()
    print(f"== 串流檢查：{seconds:.0f} 秒，來源 {source} ==")

    # ---- sensor lines -------------------------------------------------------
    n = len(st.sensor_t)
    print(f"\n感測資料行（A[mg] ... | G[0.1dps] ...）：{n} 行")
    if n == 0:
        bad("沒有任何一行符合感測資料的格式")
        info("檢查：鮑率 115200、選對序列埠、板子有在跑（按 reset）、格式與 PROTOCOL.md 第 1 節一致")
    else:
        rate = _rate(st.sensor_t)
        if abs(rate - SENSOR_HZ) <= 3.0:
            ok(f"速率 {rate:.1f} Hz（規定 100 Hz）")
        else:
            bad(f"速率 {rate:.1f} Hz，規定是 100 Hz（每 10 ms 一行）")
            if rate < 60:
                info("太慢：迴圈裡有延遲，或用 HAL_Delay(10) 累積誤差；也可能是 printf 太長、鮑率不是 115200")
        gaps = [b - a for a, b in zip(st.sensor_t, st.sensor_t[1:])]
        if gaps:
            info(f"兩行之間最長 {max(gaps) * 1000:.0f} ms（PC 端收資料會有幾十 ms 的抖動，屬正常）")

        cols = list(zip(*st.sensor_v))
        names = ["ax", "ay", "az", "gx", "gy", "gz"]
        rng = "  ".join(f"{nm} {min(c)}..{max(c)}" for nm, c in zip(names, cols))
        info(f"範圍：{rng}")
        acc_peak = max(max(abs(v) for v in c) for c in cols[:3])
        gyr_peak = max(max(abs(v) for v in c) for c in cols[3:])
        if acc_peak > ACC_MAX_MG:
            bad(f"加速度出現 {acc_peak} mg，超過 ±2 g 的量程：單位要用 mg、量程要設 ±2 g")
        if gyr_peak > GYR_MAX_DDPS:
            bad(f"角速度出現 {gyr_peak}（0.1 dps），超過 ±250 dps 的量程：單位要用 0.1 dps、量程要設 ±250 dps")

        mags = [(ax * ax + ay * ay + az * az) ** 0.5 for ax, ay, az, *_ in st.sensor_v]
        mean_g = sum(mags) / len(mags)
        if 850 <= mean_g <= 1150:
            ok(f"加速度大小平均 {mean_g:.0f} mg（靜置時應約 1000 mg，也就是 1 g）")
        else:
            bad(f"加速度大小平均 {mean_g:.0f} mg；板子靜置時應約 1000 mg")
            if mean_g < 10:
                info("數值太小：可能印成 g 而不是 mg（要乘 1000 再取整數）")
            elif mean_g > 5000:
                info("數值太大：可能直接印出原始 LSB，沒有換算成 mg")
            else:
                info("如果檢查期間板子一直在動，這一項可以忽略；靜置重測一次")

    # ---- AI lines -----------------------------------------------------------
    k = len(st.ai)
    print(f"\n推論行（AI p0 p1 p2 p3 pred=... t_us=...）：{k} 行")
    if k == 0:
        info("還沒有推論行：部署模型之前這是正常的")
    else:
        rate = _rate(st.ai_t)
        if abs(rate - AI_HZ) <= 0.5:
            ok(f"速率 {rate:.2f} Hz（規定 4 Hz，每 25 筆感測資料一次）")
        else:
            bad(f"速率 {rate:.2f} Hz，規定是 4 Hz（每 25 筆感測資料推論一次）")
        sums = [sum(p) for p, _, _ in st.ai]
        if all(97 <= s <= 103 for s in sums):
            ok(f"四類機率加總 {min(sums)}..{max(sums)}（應約 100）")
        else:
            bad(f"四類機率加總 {min(sums)}..{max(sums)}，應約 100：機率要用百分比的整數，順序 none circle cross check")
        unknown = sorted({pred for _, pred, _ in st.ai if pred not in CLASSES})
        if unknown:
            bad(f"pred 出現不認得的類別名稱：{', '.join(unknown)}（只能是 {' / '.join(CLASSES)}，小寫）")
        else:
            ok("pred 都是 none / circle / cross / check")
        mism = sum(1 for p, pred, _ in st.ai if pred in CLASSES and p[CLASSES.index(pred)] < max(p))
        if mism:
            bad(f"{mism} 行的 pred 不是機率最大的那一類：機率與名稱的順序要一致")
        tus = [t for _, _, t in st.ai]
        info(f"推論時間 t_us {min(tus)}..{max(tus)} µs")

    # ---- EVT lines ----------------------------------------------------------
    print(f"\n事件行（EVT ...）：{len(st.evt)} 行")
    if st.evt:
        bad_names = sorted({e for e in st.evt if e not in CLASSES or e == "none"})
        if bad_names:
            bad(f"EVT 出現 {', '.join(bad_names)}：事件只能是 circle / cross / check")
        else:
            ok("事件：" + ", ".join(st.evt))
    elif k:
        info("沒有事件：檢查期間沒有做手勢，或去彈跳條件沒有成立")

    # ---- everything else ----------------------------------------------------
    if st.suspect:
        print(f"\n像資料行但格式不符的行：{sum(st.suspect.values())} 行")
        problems += 1
        for line, cnt in list(st.suspect.items())[:MAX_SHOWN]:
            print(f"  [!!] {line!r}" + (f"  ×{cnt}" if cnt > 1 else ""))
        info("對照 PROTOCOL.md 的格式：關鍵字大小寫、方括號、空白、| 分隔、整數（不要小數點）")
    if st.other:
        print(f"\n其他行（開機訊息等，GUI 會略過）：{sum(st.other.values())} 行")
        for line, cnt in list(st.other.items())[:MAX_SHOWN]:
            print(f"       {line!r}" + (f"  ×{cnt}" if cnt > 1 else ""))

    print()
    print("結果：" + ("沒有發現問題" if problems == 0 else f"{problems} 個問題，見上面標 [!!] 的項目"))
    return problems


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="Check the board's UART output against PROTOCOL.md")
    ap.add_argument("-p", "--port", default=None, help="serial port (omitted = pick from a list)")
    ap.add_argument("-t", "--seconds", type=float, default=10.0, help="how long to listen (default 10)")
    ap.add_argument("--sim", action="store_true", help="synthetic data, no board required")
    args = ap.parse_args(argv)

    st = StreamStats()
    reader = mpu_serial.make_reader(args.port, args.sim)
    reader.on_line = st.feed
    print(f"listening on {reader.source_name} for {args.seconds:.0f} s ... "
          "(keep the board still for the first few seconds)")
    try:
        time.sleep(args.seconds)
    except KeyboardInterrupt:
        pass
    finally:
        reader.close()
    return 1 if report(st, args.seconds, reader.source_name) else 0


if __name__ == "__main__":
    sys.exit(main())
