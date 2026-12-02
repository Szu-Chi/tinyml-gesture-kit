# %% [markdown]
# # 手勢辨識模型：訓練與 int8 量化
#
# 這份 notebook 讀取 `dataset/` 裡錄好的手勢資料，訓練一個一維 CNN，把它量化成 int8，最後產生要匯入 X-CUBE-AI 的模型檔。**不需要修改任何程式**，從上到下依序執行即可（CPU 約 1～2 分鐘，不需要 GPU）。
#
# | 步驟 | 內容 | 產出 |
# |---|---|---|
# | 1 | 環境與設定 | — |
# | 2 | 讀取資料：每類幾筆、每類一段波形 | `results/dataset.png` |
# | 3 | 正規化：除以量程，換成約 ±1 | — |
# | 4 | 模型與工具函式：1D CNN、資料增強、int8 量化 | 模型摘要 |
# | 5 | 5-fold 交叉驗證：float 與 int8 並排評估 | 準確率、量化損失、`results/confusion.png` |
# | 6 | 用全部資料訓練最終模型並匯出 | `models/*.tflite`、`results/training_curves.png` |
# | 7 | 契約檢查：和 X-CUBE-AI、韌體對照的數字 | `results/summary.txt` |
#
# 執行方式（擇一）：
#
# - **VS Code**：開啟這個 `.ipynb`，右上角選擇工具包的 Python 環境（`.venv`），按 **Run All**。
# - **Jupyter**：在工具包資料夾執行 `jupyter notebook`，開啟 `notebooks/train_gesture_4class.ipynb`。
# - **命令列**：在工具包資料夾執行 `python notebooks/train_gesture_4class.py`（同樣的程式，圖只存檔、不顯示）。
#
# 每一步在做什麼、輸出怎麼看，詳見 `docs/TRAINING.md`；訓練端與韌體端必須一致的數字，見 `PROTOCOL.md` 第 5 節（程式註解中的 contract row N 就是該表第 N 條）。

# %% [markdown]
# ## 1. 環境與設定
#
# 載入套件，並設定三組常數：
#
# - **契約常數**：類別與順序、視窗長度、通道數、正規化用的量程。這些數字韌體端必須一模一樣（`PROTOCOL.md` 第 5 節），**不要修改**。
# - **訓練設定**：最多訓練幾輪（epoch）、每批幾筆（batch）、交叉驗證的折數、資料增強的幅度。
# - **路徑**：資料讀自 `dataset/`，模型寫到 `models/`，圖與摘要寫到 `results/`（三個資料夾都在工具包的最上層）。

# %%
import os
import sys
import contextlib
import hashlib
import shutil
import tempfile
import time
from pathlib import Path

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

import numpy as np
import matplotlib
IN_NOTEBOOK = "ipykernel" in sys.modules
if not IN_NOTEBOOK:
    matplotlib.use("Agg")                        # command line: save the figures, do not open windows
import matplotlib.pyplot as plt
import tensorflow as tf
from tensorflow import keras
from sklearn.model_selection import StratifiedKFold, train_test_split

tf.get_logger().setLevel("ERROR")
T_START = time.time()

# --- cross-toolchain contract (PROTOCOL.md section 5) ----------------------
CLASSES = ["none", "circle", "cross", "check"]   # row 7 - order is contractual
                                                 # row 8 - "none" MUST be index 0
WINDOW_N, N_CH = 200, 6                          # row 1 / row 3
ACCEL_SCALE, GYRO_SCALE = 2.0, 250.0             # row 6 - +-2 g / +-250 dps
SCALE = np.array([ACCEL_SCALE] * 3 + [GYRO_SCALE] * 3, dtype=np.float32)

# --- training config --------------------------------------------------------
SEED = 42
EPOCHS, BATCH = 80, 16
PATIENCE = 15
VAL_FRAC = 0.15
N_FOLDS = 5
AUG_SHIFT = 25            # +-25 samples = +-0.25 s at 100 Hz
AUG_SIGMA = 0.02          # defined on the NORMALISED scale (2 % of full scale)
REP_STRIDE = 4            # representative dataset: every 4th training sample

# --- paths ------------------------------------------------------------------
try:                                             # python notebooks/train_gesture_4class.py
    ROOT = Path(__file__).resolve().parent.parent
except NameError:                                # Jupyter / VS Code: the working directory is notebooks/
    ROOT = Path.cwd().parent if Path.cwd().name == "notebooks" else Path.cwd()
DATA_DIR = ROOT / "dataset"
MODEL_DIR = ROOT / "models"
RESULTS_DIR = ROOT / "results"
MODEL_DIR.mkdir(exist_ok=True)
RESULTS_DIR.mkdir(exist_ok=True)

KERAS_PATH = MODEL_DIR / "gesture_4class.keras"
FLOAT_TFLITE = MODEL_DIR / "gesture_4class_float.tflite"
INT8_TFLITE = MODEL_DIR / "gesture_4class_int8.tflite"

keras.utils.set_random_seed(SEED)   # seeds python / numpy / tensorflow
RNG = np.random.default_rng(SEED)   # augmentation noise, reproducible

CH_NAMES = ["ax", "ay", "az", "gx", "gy", "gz"]
AXIS_COLORS = ["#d62728", "#2ca02c", "#1f77b4"]   # x red, y green, z blue (same as the GUIs)


@contextlib.contextmanager
def quiet():
    """Hide the log lines TensorFlow's C++ code writes straight to the console
    while exporting / converting models (they are not errors)."""
    sys.stdout.flush()
    sys.stderr.flush()
    saved = [os.dup(1), os.dup(2)]
    with open(os.devnull, "w") as devnull:
        os.dup2(devnull.fileno(), 1)
        os.dup2(devnull.fileno(), 2)
        try:
            yield
        finally:
            sys.stdout.flush()
            sys.stderr.flush()
            os.dup2(saved[0], 1)
            os.dup2(saved[1], 2)
            os.close(saved[0])
            os.close(saved[1])


def show(fig, name):
    """Save a figure to results/ and show it inline when running as a notebook."""
    fig.savefig(RESULTS_DIR / name, dpi=150, bbox_inches="tight")
    if IN_NOTEBOOK:
        plt.show()
    else:
        plt.close(fig)
    print(f"figure saved: {(RESULTS_DIR / name).relative_to(ROOT)}")


print(f"project root : {ROOT}")
print(f"tensorflow   : {tf.__version__}   (Keras {keras.__version__})")
print(f"numpy        : {np.__version__}")
print(f"classes      : {CLASSES}")

# %% [markdown]
# ## 2. 讀取資料
#
# 每個 CSV 是採集工具錄的一筆 2 秒手勢：前 3 行是註解、第 4 行是欄位名，接著 200 行 × 6 欄（`ax_g, ay_g, az_g, gx_dps, gy_dps, gz_dps`，單位 g 與 °/s）。資料夾名稱就是標籤：`dataset/circle/` 裡的每一個檔案都是一筆 circle。
#
# 形狀不是 200 × 6 的檔案（例如錄到一半中斷）會被跳過並列出檔名。
#
# **看什麼**
#
# - 每一類的筆數：建議每類 100 筆以上；none 可以比其他類多。
# - 最後一行的 majority-class share（最多那一類的比例）：模型至少要明顯高於這個數字才算有學到東西。
# - 圖：每一類的第一筆波形。不同手勢的波形應該看得出差別；none 應該大致平穩。

# %%
X_list, y_list, skipped = [], [], []

for label_idx, label in enumerate(CLASSES):
    files = sorted((DATA_DIR / label).glob("*.csv"))
    kept = 0
    for f in files:
        arr = np.genfromtxt(f, delimiter=",", skip_header=4, dtype=np.float32)
        if arr.ndim != 2 or arr.shape != (WINDOW_N, N_CH):
            skipped.append((f, None if arr.ndim != 2 else arr.shape))
            continue
        X_list.append(arr)
        y_list.append(label_idx)
        kept += 1
    print(f"  {label:<7s} {kept:4d} files")

if not X_list:
    raise SystemExit(f"\n{DATA_DIR} 裡沒有可用的 CSV：先用 tools/mpu6050_collect.py 錄資料"
                     "（每類一個資料夾：none / circle / cross / check）")

X = np.stack(X_list).astype(np.float32)     # (N, 200, 6) in PHYSICAL units
y = np.asarray(y_list, dtype=np.int64)

if skipped:
    print(f"\nskipped {len(skipped)} file(s) with a bad shape:")
    for f, shape in skipped:
        print(f"  {f.relative_to(ROOT)}  shape={shape}")
else:
    print("\nskipped 0 files (every CSV is 200 x 6)")

counts = np.bincount(y, minlength=len(CLASSES))
if counts.min() < 2 * N_FOLDS:
    raise SystemExit("\n每一類至少要 10 筆才能做 5-fold 交叉驗證（建議每類 100 筆以上）："
                     + ", ".join(f"{c}={n}" for c, n in zip(CLASSES, counts)))
majority = counts.max() / len(y)
print(f"\nX {X.shape}  y {y.shape}")
print("class counts : " + ", ".join(f"{c}={n}" for c, n in zip(CLASSES, counts)))
print(f"majority-class share = {majority * 100:.1f}%   "
      "<-- if out-of-fold accuracy lands EXACTLY here, you fed raw X (see cell 3)")

t_axis = np.arange(WINDOW_N) / 100.0
fig, axs = plt.subplots(2, len(CLASSES), figsize=(13, 4.8), sharex=True)
for c, name in enumerate(CLASSES):
    x0 = X[np.flatnonzero(y == c)[0]]
    for a in range(3):
        axs[0, c].plot(t_axis, x0[:, a], color=AXIS_COLORS[a], lw=1.2, label=CH_NAMES[a])
        axs[1, c].plot(t_axis, x0[:, 3 + a], color=AXIS_COLORS[a], lw=1.2, label=CH_NAMES[3 + a])
    axs[0, c].set_title(f"{name}  (n = {counts[c]})")
    axs[0, c].set_ylim(-2.1, 2.1)
    axs[1, c].set_ylim(-260, 260)
    axs[1, c].set_xlabel("time (s)")
axs[0, 0].set_ylabel("accel (g)")
axs[1, 0].set_ylabel("gyro (deg/s)")
axs[0, -1].legend(loc="upper right", fontsize=8)
axs[1, -1].legend(loc="upper right", fontsize=8)
fig.suptitle("first recording of each class")
fig.tight_layout()
show(fig, "dataset.png")

# %% [markdown]
# ## 3. 正規化
#
# 加速度除以 2（g）、角速度除以 250（°/s），讓六個通道都落在約 −1～+1。神經網路對輸入的尺度很敏感：不正規化時，角速度的數值是加速度的上百倍，訓練會失敗。
#
# 韌體在推論前也必須做**同樣的除法**（契約第 6 條），再量化成 int8 放進模型。
#
# **看什麼**：`Xs range` 應該在 ±1 以內。剛好碰到 ±1 是正常的：代表錄資料時感測器到了量程上限（飽和），訓練和板子上看到的是同樣的截斷，不需要修正。

# %%
Xs = X / SCALE                              # <-- the only array used from here on

print(f"raw X  range : min={X.min():+.3f}  max={X.max():+.3f}")
print(f"Xs     range : min={Xs.min():+.3f}  max={Xs.max():+.3f}   (+-1 = full scale)")

sat = np.abs(Xs) >= 1.0
print("saturated samples per channel (%):  " +
      "  ".join(f"{n}={100 * sat[:, :, i].mean():.1f}"
                for i, n in enumerate(CH_NAMES)))
print(f"windows touching full scale at least once: "
      f"{sat.any(axis=(1, 2)).sum()} / {len(Xs)}  (expected, not a bug)")

# %% [markdown]
# ## 4. 模型與工具函式
#
# **模型**：課堂 CH02 的一維 CNN，只用 X-CUBE-AI 完整支援的層。
#
# | 層 | 輸出形狀 | 參數 | 作用 |
# |---|---|---|---|
# | 輸入 | 200 × 6 | — | 2 秒、6 個通道 |
# | Conv1D：16 個濾波器、K = 5、stride 2、ReLU | 100 × 16 | 496 | 找短的樣式；stride 2 讓長度減半 |
# | MaxPooling1D(2) | 50 × 16 | — | 長度減半 |
# | Conv1D：24 個濾波器、K = 5、stride 2、ReLU | 25 × 24 | 1,944 | 把短樣式組合成長的 |
# | MaxPooling1D(2) | 12 × 24 | — | 長度減半 |
# | GlobalAveragePooling1D | 24 | — | 每個通道平均成一個數 |
# | Dropout(0.3) | 24 | — | 只在訓練時隨機關掉 30%，減少過擬合 |
# | Dense(16)、ReLU | 16 | 400 | 全連接層 |
# | Dense(4)、softmax | 4 | 68 | 四類的機率 |
#
# 共 2,908 個參數；存成 int8 後，模型檔約 10 KB。
#
# **資料增強**（只用在訓練資料）：每筆資料多做 2 份，時間軸平移 ±0.25 秒並加上一點雜訊，讓模型不依賴「手勢剛好在視窗的哪個位置」。
#
# **int8 量化**（課堂 CH03 的 PTQ）：用一部分訓練資料當代表性資料，估計每一層的數值範圍，轉成全整數的 TensorFlow Lite 模型；輸入與輸出也設成 int8，韌體才對得上（契約第 10 條）。`int8_predict()` 用和韌體相同的方式量化輸入，所以這裡算出的 int8 準確率，就是板子上應該看到的。
#
# **看什麼**：下面印出的模型摘要，Total params 應該是 2,908。

# %%
def build_model():
    """1D-CNN, 2,908 params. Conv1D / MaxPool / GAP / Dense only - every one
    of these is 100 % supported by X-CUBE-AI, nothing stalls on import."""
    return keras.Sequential([
        keras.layers.Input(shape=(WINDOW_N, N_CH)),
        keras.layers.Conv1D(16, 5, strides=2, padding="same", activation="relu"),
        keras.layers.MaxPooling1D(2),
        keras.layers.Conv1D(24, 5, strides=2, padding="same", activation="relu"),
        keras.layers.MaxPooling1D(2),
        keras.layers.GlobalAveragePooling1D(),
        keras.layers.Dropout(0.3),
        keras.layers.Dense(16, activation="relu"),
        keras.layers.Dense(len(CLASSES), activation="softmax"),
    ])


def compile_model(model):
    model.compile(optimizer=keras.optimizers.Adam(learning_rate=1e-3),
                  loss="sparse_categorical_crossentropy",
                  metrics=["accuracy"])
    return model


def augment(Xn, yn, rng):
    """2 extra copies per sample: np.roll time shift of +-25 samples plus
    Gaussian noise sigma=0.02. Xn MUST already be normalised - sigma is
    defined on the +-1 scale, on raw data it would do nothing.

    TRAINING FOLDS ONLY. Never touch validation or held-out samples."""
    out_X, out_y = [Xn], [yn]
    for shift in (+AUG_SHIFT, -AUG_SHIFT):
        rolled = np.roll(Xn, shift, axis=1)
        noisy = rolled + rng.normal(0.0, AUG_SIGMA, rolled.shape).astype(np.float32)
        out_X.append(noisy.astype(np.float32))
        out_y.append(yn)
    return np.concatenate(out_X), np.concatenate(out_y)


def export_saved_model(model):
    """TF 2.16 is Keras 3: TFLiteConverter.from_keras_model() does not work.
    Export a SavedModel first, then convert from_saved_model()."""
    tmpdir = tempfile.mkdtemp()
    with quiet():
        model.export(tmpdir, verbose=False)
    return tmpdir


def convert_float(saved_model_dir):
    with quiet():
        return tf.lite.TFLiteConverter.from_saved_model(saved_model_dir).convert()


def convert_int8(saved_model_dir, rep_X):
    """Full-integer int8 quantisation. rep_X is NORMALISED training data."""
    def rep():
        for x in rep_X[::REP_STRIDE]:
            yield [x[None, ...].astype(np.float32)]

    conv = tf.lite.TFLiteConverter.from_saved_model(saved_model_dir)
    conv.optimizations = [tf.lite.Optimize.DEFAULT]
    conv.representative_dataset = rep
    conv.target_spec.supported_ops = [tf.lite.OpsSet.TFLITE_BUILTINS_INT8]
    conv.inference_input_type = tf.int8      # <- without these two lines the
    conv.inference_output_type = tf.int8     #    firmware side cannot match
    with quiet():
        return conv.convert()


def int8_quant_params(tflite_bytes):
    with quiet():
        interp = tf.lite.Interpreter(model_content=tflite_bytes)
        interp.allocate_tensors()
    return interp.get_input_details()[0], interp.get_output_details()[0]


def int8_predict(tflite_bytes, Xn):
    """Quantise exactly the way the firmware does (PROTOCOL.md section 5):
       q = round(x / in_scale) + in_zp, clipped to [-128, 127]."""
    with quiet():
        interp = tf.lite.Interpreter(model_content=tflite_bytes)
        interp.allocate_tensors()
    inp, out = interp.get_input_details()[0], interp.get_output_details()[0]
    in_scale, in_zp = inp["quantization"]
    preds = np.empty(len(Xn), dtype=np.int64)
    for i, x in enumerate(Xn):
        q = np.clip(np.round(x / in_scale) + in_zp, -128, 127).astype(np.int8)
        interp.set_tensor(inp["index"], q[None, ...])
        interp.invoke()
        preds[i] = int(np.argmax(interp.get_tensor(out["index"])[0]))
    return preds


def confusion(y_true, y_pred):
    cm = np.zeros((len(CLASSES), len(CLASSES)), dtype=int)
    for t, p in zip(y_true, y_pred):
        cm[t, p] += 1
    return cm


compile_model(build_model()).summary()

# %% [markdown]
# ## 5. 5-fold 交叉驗證：float 與 int8 並排評估
#
# 資料只有幾百筆，只切一次訓練／測試，準確率會隨「哪幾筆剛好被分到測試集」跳動很大。所以把資料分成 5 份（每份各類的比例相同），輪流拿 1 份當測試、其餘 4 份訓練，做 5 次：
#
# 1. 從訓練的 4 份再切 15% 當驗證集，訓練時用來決定何時停止（early stopping：驗證 loss 連續 15 輪沒有進步就停，並回到最好的那一輪）。
# 2. 訓練資料做資料增強，訓練一個新的 float 模型。
# 3. 把這個模型做 int8 量化（PTQ）。
# 4. float 與 int8 兩個模型都對沒參與訓練的那 1 份（折外樣本）做預測。
#
# 5 次做完，每一筆資料都剛好被預測過一次，合起來就是 out-of-fold 準確率；float 與 int8 是在同一批資料上比，相減就是**量化損失**。
#
# **看什麼**
#
# - 每一折的準確率：差太多代表資料不夠或不一致。
# - `out-of-fold float / int8` 與 `quantisation loss`：報告要用的數字。量化損失通常很小；大於幾個百分點時，先多錄資料、重新訓練後再比較（見 docs/TRAINING.md 第 6 節）。
# - 混淆矩陣：列是實際類別、欄是預測；對角線以外的數字說明哪兩類容易混。

# %%
oof_float = np.full(len(Xs), -1, dtype=np.int64)
oof_int8 = np.full(len(Xs), -1, dtype=np.int64)
fold_float, fold_int8 = [], []

skf = StratifiedKFold(n_splits=N_FOLDS, shuffle=True, random_state=SEED)
t_cv = time.time()

for fold, (tr_idx, te_idx) in enumerate(skf.split(Xs, y), start=1):
    keras.utils.set_random_seed(SEED + fold)

    # 15 % stratified validation split, carved out of the TRAINING fold only
    tr_i, va_i = train_test_split(tr_idx, test_size=VAL_FRAC,
                                  stratify=y[tr_idx], random_state=SEED)

    Xtr, ytr = augment(Xs[tr_i], y[tr_i], RNG)     # augment training part only
    Xva, yva = Xs[va_i], y[va_i]                   # validation stays untouched
    Xte, yte = Xs[te_idx], y[te_idx]               # held-out stays untouched

    model = compile_model(build_model())
    model.fit(Xtr, ytr,                            # <-- normalised, never raw X
              validation_data=(Xva, yva),
              epochs=EPOCHS, batch_size=BATCH, verbose=0,
              callbacks=[keras.callbacks.EarlyStopping(
                  monitor="val_loss", patience=PATIENCE,
                  restore_best_weights=True)])

    p_float = np.argmax(model.predict(Xte, verbose=0), axis=1)

    saved = export_saved_model(model)
    tfl_int8 = convert_int8(saved, Xtr)            # rep data = this fold's train
    shutil.rmtree(saved, ignore_errors=True)
    p_int8 = int8_predict(tfl_int8, Xte)

    oof_float[te_idx], oof_int8[te_idx] = p_float, p_int8
    a_f, a_q = (p_float == yte).mean(), (p_int8 == yte).mean()
    fold_float.append(a_f)
    fold_int8.append(a_q)
    print(f"fold {fold}/{N_FOLDS}  n_test={len(te_idx):3d}  "
          f"float={a_f * 100:6.2f}%   int8={a_q * 100:6.2f}%   "
          f"({time.time() - t_cv:5.1f} s)")

    keras.backend.clear_session()

acc_float = (oof_float == y).mean()
acc_int8 = (oof_int8 == y).mean()
quant_loss = (acc_float - acc_int8) * 100

print(f"\n5-fold cross-validation done in {time.time() - t_cv:.1f} s")
print(f"  out-of-fold float : {acc_float * 100:.2f}%  "
      f"(+- {np.std(fold_float) * 100:.1f}%)")
print(f"  out-of-fold int8  : {acc_int8 * 100:.2f}%  "
      f"(+- {np.std(fold_int8) * 100:.1f}%)")
print(f"  quantisation loss : {quant_loss:.3f} percentage points")
print(f"  per fold          : " +
      " / ".join(f"{a * 100:.1f}" for a in fold_float) + " %")

if abs(acc_float - majority) < 0.005:
    print("\n!! out-of-fold accuracy == majority-class share: fit() was fed raw X.")
    print("   Do NOT tune the architecture or epochs - feed Xs = X / SCALE.")

cm_float = confusion(y, oof_float)
cm = confusion(y, oof_int8)
print("\nint8 out-of-fold confusion matrix (rows = true, cols = pred)")
print("            " + "".join(f"{c:>8s}" for c in CLASSES))
for i, c in enumerate(CLASSES):
    print(f"  {c:<8s}  " + "".join(f"{n:8d}" for n in cm[i]))
print(f"  errors: {int((oof_int8 != y).sum())} / {len(y)}")
recall = cm.diagonal() / cm.sum(axis=1)
print("  per-class accuracy (int8): " +
      ", ".join(f"{c} {r * 100:.1f}%" for c, r in zip(CLASSES, recall)))

fig, axs = plt.subplots(1, 2, figsize=(11, 4.6))
for ax, m, title in ((axs[0], cm_float, f"float32  ({acc_float * 100:.2f}%)"),
                     (axs[1], cm, f"int8  ({acc_int8 * 100:.2f}%)")):
    ax.imshow(m, cmap="Blues")
    for i in range(len(CLASSES)):
        for j in range(len(CLASSES)):
            ax.text(j, i, str(m[i, j]), ha="center", va="center", fontsize=12,
                    color="white" if m[i, j] > m.max() / 2 else "black")
    ax.set_xticks(range(len(CLASSES)), CLASSES)
    ax.set_yticks(range(len(CLASSES)), CLASSES)
    ax.set_xlabel("predicted")
    ax.set_ylabel("true")
    ax.set_title(f"out-of-fold confusion, {title}")
fig.tight_layout()
show(fig, "confusion.png")

# %% [markdown]
# ## 6. 最終模型：用全部資料訓練、匯出
#
# 交叉驗證只是用來**評估**這個訓練方法有多準；要部署到板子上的模型，用全部資料重新訓練一次（同樣切 15% 當驗證集，用來決定何時停止），再匯出三個檔案：
#
# | 檔案 | 用途 |
# |---|---|
# | `models/gesture_4class.keras` | Keras 原始模型（float32），備查 |
# | `models/gesture_4class_float.tflite` | float32 版本，比較大小用 |
# | **`models/gesture_4class_int8.tflite`** | **int8 版本：匯入 X-CUBE-AI 的就是這一個** |
#
# **看什麼**
#
# - 訓練曲線（`results/training_curves.png`）：訓練與驗證的 loss 應該一起下降，之後驗證 loss 持平或回升，訓練在那附近停止（虛線是回到的最好那一輪）。驗證 loss 一路上升代表過擬合，通常是資料太少。
# - 三個檔案的大小：int8 約 10 KB。
# - 最後一行是最終模型在全部資料上的準確率：這些資料它都看過，所以一定偏高，**不能**當作模型的準確率；報告請用第 5 步的 out-of-fold 數字。

# %%
keras.utils.set_random_seed(SEED)

tr_i, va_i = train_test_split(np.arange(len(Xs)), test_size=VAL_FRAC,
                              stratify=y, random_state=SEED)
Xtr, ytr = augment(Xs[tr_i], y[tr_i], RNG)         # normalised + augmented
Xva, yva = Xs[va_i], y[va_i]

final_model = compile_model(build_model())
hist = final_model.fit(Xtr, ytr, validation_data=(Xva, yva),
                       epochs=EPOCHS, batch_size=BATCH, verbose=0,
                       callbacks=[keras.callbacks.EarlyStopping(
                           monitor="val_loss", patience=PATIENCE,
                           restore_best_weights=True)])

n_epochs = len(hist.history["loss"])
best_epoch = int(np.argmin(hist.history["val_loss"])) + 1
print(f"final model: {n_epochs} epochs (best epoch {best_epoch}), "
      f"val_acc={hist.history['val_accuracy'][best_epoch - 1] * 100:.2f}%, "
      f"params={final_model.count_params()}")

final_model.save(KERAS_PATH)

saved = export_saved_model(final_model)            # Keras 3 -> SavedModel first
tfl_float = convert_float(saved)
tfl_int8 = convert_int8(saved, Xtr)                # rep data = normalised train
shutil.rmtree(saved, ignore_errors=True)

FLOAT_TFLITE.write_bytes(tfl_float)
INT8_TFLITE.write_bytes(tfl_int8)

print("\nexported:")
for p in (KERAS_PATH, FLOAT_TFLITE, INT8_TFLITE):
    print(f"  {p.relative_to(ROOT)!s:<36s} {p.stat().st_size / 1024:6.1f} KB")
print(f"  int8 is {100 * (1 - INT8_TFLITE.stat().st_size / FLOAT_TFLITE.stat().st_size):.1f}% "
      "smaller than float")

acc_all_int8 = (int8_predict(tfl_int8, Xs) == y).mean()
print(f"\nfinal int8 model on the full dataset (train-set accuracy, NOT a CV "
      f"number): {acc_all_int8 * 100:.2f}%")

ep = np.arange(1, n_epochs + 1)
fig, axs = plt.subplots(1, 2, figsize=(11, 4))
axs[0].plot(ep, hist.history["loss"], label="train")
axs[0].plot(ep, hist.history["val_loss"], label="validation")
axs[0].set_ylabel("loss")
axs[1].plot(ep, hist.history["accuracy"], label="train")
axs[1].plot(ep, hist.history["val_accuracy"], label="validation")
axs[1].set_ylabel("accuracy")
for ax in axs:
    ax.axvline(best_epoch, color="gray", ls="--", lw=1)
    ax.set_xlabel("epoch")
    ax.legend()
    ax.grid(alpha=0.3)
fig.suptitle(f"final model training (dashed line: best epoch {best_epoch}, weights restored)")
fig.tight_layout()
show(fig, "training_curves.png")

# %% [markdown]
# ## 7. 契約檢查：和 X-CUBE-AI、韌體對照
#
# 每次重新訓練後，以下三個地方的數字必須一致：**這裡印出的值 ↔ X-CUBE-AI 的 Analyze 報告 ↔ 韌體**。
#
# - 類別順序、視窗長度、正規化常數：韌體裡要寫成一樣的值。
# - int8 輸入／輸出的 scale 與 zero point：每次重新訓練都會變，韌體必須從網路資訊讀取，不要寫死（`PROTOCOL.md` 第 6 節）；這裡印出來是為了和 Analyze 報告核對。
# - 模型檔的 MD5：X-CUBE-AI 產生的 `*_generate_report.txt` 裡的 `model_hash` 應該等於這個值，確認匯入的是最新的模型。
#
# 重點數字也寫進 `results/summary.txt`，寫報告時可以直接引用。

# %%
inp, out = int8_quant_params(INT8_TFLITE.read_bytes())
in_scale, in_zp = inp["quantization"]
out_scale, out_zp = out["quantization"]
md5 = hashlib.md5(INT8_TFLITE.read_bytes()).hexdigest()


def shape_str(d):
    return f"{d['dtype'].__name__}{tuple(int(v) for v in d['shape'])}".replace(",)", ")")


print("=" * 72)
print(f"CLASSES = {CLASSES}")
print(f"WINDOW_N, N_CH = {WINDOW_N}, {N_CH}")
print(f"ACCEL_SCALE, GYRO_SCALE = {ACCEL_SCALE}, {GYRO_SCALE}")
print()
print("韌體端要對得起來的：")
print('  const char *const GESTURE_NAMES[GESTURE_N_CLASSES] = { ' +
      ", ".join(f'"{c}"' for c in CLASSES) + " };")
print(f"  #define GESTURE_WINDOW_N    {WINDOW_N}")
print(f"  #define ACCEL_SCALE   {ACCEL_SCALE}f")
print(f"  #define GYRO_SCALE    {GYRO_SCALE}f")
print()
print("TFLite 張量（X-CUBE-AI Analyze 報告應該一模一樣）：")
print(f"  input  {shape_str(inp):<18s} QLinear(scale={in_scale:.9f}, "
      f"zero_point={int(in_zp)})")
print(f"  output {shape_str(out):<18s} QLinear(scale={out_scale:.9f}, "
      f"zero_point={int(out_zp)})")
print("=" * 72)
print(f"model  : {INT8_TFLITE.relative_to(ROOT)}  "
      f"({INT8_TFLITE.stat().st_size} B)  <- import THIS one into X-CUBE-AI")
print(f"MD5    : {md5}  <- must equal model_hash in the X-CUBE-AI report")
print(f"out-of-fold float / int8 : {acc_float * 100:.2f}% / {acc_int8 * 100:.2f}%  "
      f"(quantisation loss {quant_loss:.3f} pp)")

summary = [
    f"dataset          : " + ", ".join(f"{c}={n}" for c, n in zip(CLASSES, counts))
    + f"  (total {len(y)}, skipped {len(skipped)})",
    f"5-fold accuracy  : float {acc_float * 100:.2f}%  int8 {acc_int8 * 100:.2f}%  "
    f"quantisation loss {quant_loss:.3f} pp",
    "per-class (int8) : " + ", ".join(f"{c} {r * 100:.1f}%" for c, r in zip(CLASSES, recall)),
    "confusion (int8, rows = true, cols = pred):",
    "            " + "".join(f"{c:>8s}" for c in CLASSES),
] + [f"  {c:<8s}  " + "".join(f"{n:8d}" for n in cm[i]) for i, c in enumerate(CLASSES)] + [
    f"final model      : {n_epochs} epochs (best {best_epoch}), {final_model.count_params()} params",
    f"model files      : keras {KERAS_PATH.stat().st_size} B, float {FLOAT_TFLITE.stat().st_size} B, "
    f"int8 {INT8_TFLITE.stat().st_size} B",
    f"int8 input       : {shape_str(inp)} scale={in_scale:.9f} zero_point={int(in_zp)}",
    f"int8 output      : {shape_str(out)} scale={out_scale:.9f} zero_point={int(out_zp)}",
    f"int8 model MD5   : {md5}",
]
(RESULTS_DIR / "summary.txt").write_text("\n".join(summary) + "\n", encoding="utf-8")
print(f"summary written: {(RESULTS_DIR / 'summary.txt').relative_to(ROOT)}")
print(f"total runtime: {time.time() - T_START:.1f} s")
