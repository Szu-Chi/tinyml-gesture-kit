# 手勢辨識專案：PC 端工具包

這個工具包提供手勢辨識專案在 PC 端需要的程式：資料採集、模型訓練與量化、即時展示，以及檢查韌體輸出格式的工具。各組只需要撰寫 MCU 韌體，讓 UART 的輸出符合 [PROTOCOL.md](PROTOCOL.md)，整個系統就能運作；工具包裡的 Python 程式不需要修改，也不需要撰寫 Python。

```
MPU6050 ──I²C──▶ STM32F446RE ──UART 115200──▶ PC（本工具包）
              感測器驅動、100 Hz 串流、         資料採集 → 訓練與量化 → 即時展示
              int8 推論、手勢事件（各組撰寫）
```

## 內容

| 路徑 | 用途 | 什麼時候用 |
|---|---|---|
| [`PROTOCOL.md`](PROTOCOL.md) | 韌體的輸出格式、訓練↔韌體契約、部署要點 | 寫韌體之前 |
| `tools/check_stream.py` | 檢查韌體的 UART 輸出是否符合協定 | 每次改完韌體 |
| `tools/mpu6050_collect.py` | 資料採集介面：每次錄 2 秒，存成 CSV | 錄資料 |
| `notebooks/train_gesture_4class.ipynb` | 訓練 1D CNN、int8 量化（PTQ）、5-fold 評估；說明見 [`docs/TRAINING.md`](docs/TRAINING.md) | 錄完資料 |
| `tools/mpu6050_live.py` | 即時辨識儀表板：顯示板子送出的推論結果與事件 | 模型部署之後 |
| `tools/mpu6050_viewer.py` | 3D 姿態顯示（選用）：確認感測器的軸向 | 驅動寫好之後 |
| `examples/` | 每一類一個 CSV 範例（格式參考，不會被訓練讀到） | — |

`tools/`、`notebooks/`、`dataset/`、`models/`、`results/` 必須放在同一層：程式用自己所在的位置找這些資料夾，與終端機目前所在的資料夾無關。`dataset/`、`models/`、`results/` 第一次使用時會自動建立。

---

## 1. 下載與安裝

從課程的 GitHub 頁面下載：按 **Code → Download ZIP** 後解壓縮，或用 git：

```
git clone <課程 GitHub 網址>
```

需要 **Python 3.12**（TensorFlow 2.16 不支援 Python 3.13）。建議使用虛擬環境，在工具包資料夾內執行：

Windows（PowerShell 或命令提示字元）：

```
py -3.12 -m venv .venv
.venv\Scripts\activate
python -m pip install -r requirements.txt
```

macOS／Linux：

```
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

使用 Anaconda 時：`conda create -n tinyml python=3.12`、`conda activate tinyml`，再執行 `python -m pip install -r requirements.txt`。

之後每次開新的終端機，都要先啟用虛擬環境（`activate` 那一行），再執行下面的指令。

裝好之後，不接板子先試：

```
python tools/mpu6050_live.py --sim
```

出現儀表板、波形在動，就是安裝成功。`--sim` 使用合成資料，所有介面和 `check_stream.py` 都支援，可以在韌體完成之前先熟悉操作。

---

## 2. 流程（對應專案的三個里程碑）

**M1 串流與資料採集**

1. 韌體以 100 Hz 輸出感測資料行（PROTOCOL.md 第 1 節）。
2. `python tools/check_stream.py`：感測資料行約 100 Hz、靜置時約 1000 mg、沒有格式錯誤。
3. （選用）`python tools/mpu6050_viewer.py`：轉動板子，畫面上的 3D 板子跟著轉。
4. `python tools/mpu6050_collect.py`：每類至少 100 筆，存在 `dataset/<類別>/`。

**M2 訓練與量化**

5. 執行訓練 notebook `notebooks/train_gesture_4class.ipynb`（約 1～2 分鐘，不需要 GPU）：輸出 5-fold 的 float 與 int8 準確率、量化損失、混淆矩陣，產生 `models/gesture_4class_int8.tflite`，圖與摘要存在 `results/`。

**M3 部署與展示**

6. 用 X-CUBE-AI 匯入 `models/gesture_4class_int8.tflite`；韌體每 0.25 秒推論一次，輸出推論行與事件行（PROTOCOL.md 第 2、3、6 節）。
7. `python tools/check_stream.py`：推論行約 4 Hz、機率加總約 100。
8. `python tools/mpu6050_live.py`：做手勢就出現事件、LD2 亮；靜置不誤觸發。

---

## 3. 各工具用法

共通選項：

| 選項 | 說明 |
|---|---|
| `-p COM5`（Windows）、`-p /dev/tty.usbmodem1103`（macOS） | 指定序列埠。不加時會列出所有序列埠，ST-LINK 標為預設，直接按 Enter |
| `--sim` | 不接板子，用合成資料 |
| `--theme light` | 淺色配色（投影時看不清楚可改用） |

**序列埠同一時間只能被一個程式開啟。** 開工具之前，先關掉 STM32CubeIDE 的 serial console、其他終端機程式，以及其他工具。

### check_stream.py：檢查韌體輸出

```
python tools/check_stream.py            # 聽 10 秒
python tools/check_stream.py -t 20      # 聽 20 秒
```

聽完後列出：感測資料行的速率與數值範圍、推論行與事件行的檢查結果，以及所有不符合格式的行。標 `[!!]` 的就是要修的地方。開始的前幾秒讓板子靜置（用來檢查重力約 1000 mg）；要檢查事件行時，在聽的期間做幾次手勢。

### mpu6050_collect.py：資料採集

```
python tools/mpu6050_collect.py
```

| 操作 | 鍵盤 | 滑鼠 |
|---|---|---|
| 選手勢 | `1` circle、`2` cross、`3` check、`4` none | 上排四個按鈕 |
| 開始錄（倒數 1 秒，再錄 2 秒） | 空白鍵 | RECORD |
| 刪除剛錄的那一筆 | `d` | DELETE |
| 連續錄製（存檔後 0.8 秒自動再錄） | — | AUTO |

- 收滿 200 筆（2 秒）才存檔，位置是 `dataset/<label>/<label>_YYYYmmdd_HHMMSS_mmm.csv`；每個檔案 204 行（3 行註解、1 行欄位名、200 行資料，單位 g 與 °/s）。
- DELETE 只能刪這次開啟之後存的檔案。要刪更早的檔案，直接在檔案總管刪除。
- 畫面右下角是各類目前的筆數。

錄資料的注意事項（決定模型好不好）：

- **握法固定**：錄資料和展示用同一種握法，最好由同一個人操作。
- 動作在 2 秒內做完，開始和結束各留一點靜止。
- **none 要多樣**：靜置、隨手晃動、拿起放下、走動……none 越多樣，展示時越不容易誤觸發；none 可以比其他類多。
- 每類至少 100 筆；錄壞了（動作沒做完、手滑）當下按 `d` 刪掉。

### train_gesture_4class.ipynb：訓練與量化

| 執行方式 | 步驟 |
|---|---|
| VS Code（建議） | 安裝 Python 與 Jupyter 擴充套件 → 開啟 `notebooks/train_gesture_4class.ipynb` → 右上角 **Select Kernel** 選 `.venv` → **Run All** |
| Jupyter | `python -m pip install notebook` → `jupyter notebook` → 開啟 `notebooks/train_gesture_4class.ipynb` → **Run All Cells** |
| 命令列 | `python notebooks/train_gesture_4class.py`（同樣的程式；圖只存檔） |

notebook 分 7 步，每一步前面都有說明：讀取資料 → 正規化 → 模型 → 5-fold 交叉驗證 → 最終模型 → 契約檢查。產生的檔案：

- `models/gesture_4class_int8.tflite`：**要匯入 X-CUBE-AI 的模型**（另有 float 版與 Keras 原始模型備查）。
- `results/summary.txt`：out-of-fold 準確率、量化損失、混淆矩陣、量化參數、模型的 MD5。
- `results/*.png`：每類的波形、混淆矩陣、訓練曲線。

每一步在做什麼、輸出怎麼看、準確率不理想時怎麼辦、報告可以用哪些內容，見 **[docs/TRAINING.md](docs/TRAINING.md)**。

### mpu6050_live.py：即時辨識儀表板

```
python tools/mpu6050_live.py
```

| 區塊 | 內容 |
|---|---|
| 左：感測波形 | 最近 5 秒的加速度與角速度；藍色陰影是模型這一次看的 2 秒視窗 |
| 右上：預測 | 目前視窗的預測與信心；過 75% 閾值才顯示手勢名稱。收到事件行時卡片會亮起並停留 1.4 秒 |
| 右中：機率 | 四類的機率；虛線是 75% 閾值 |
| 右下：事件 | 收到的事件，最新的在最上面 |
| 底部狀態列 | 板上推論時間、已推論的視窗數、資料速率（應約 100 Hz） |

儀表板只顯示板子送來的結果，不在 PC 上推論。閾值線的位置由 `tools/mpu6050_live.py` 的 `CONF_THRESHOLD = 75` 決定，應與韌體一致。

### mpu6050_viewer.py：3D 姿態（選用）

```
python tools/mpu6050_viewer.py
```

用互補濾波把加速度與角速度合成 roll、pitch、yaw，畫出 3D 板子。roll 與 pitch 會被重力修正；yaw 沒有磁力計可以修正，只能積分角速度，所以會慢慢漂移。轉動板子時，畫面的轉向不對，代表軸向或正負號有問題。

---

## 4. 常見問題

| 症狀 | 原因與處理 |
|---|---|
| `could not open port`、`Resource busy`、`PermissionError` | 序列埠被其他程式佔用：關掉 STM32CubeIDE 的 console、其他終端機程式或另一個工具 |
| 狀態燈是黃色的 NO DATA、波形不動 | 選錯序列埠、板子沒在執行（按 reset）、鮑率不是 115200，或格式不符（用 `check_stream.py` 檢查） |
| `pip install` 找不到 tensorflow 2.16.2 | Python 版本不是 3.12：用 `python --version` 確認 |
| Windows 安裝 tensorflow 出現路徑太長的錯誤 | 把工具包放在較短的路徑（例如 `C:\tinyml\`），或開啟 Windows 的長路徑支援 |
| 波形有動，但沒有機率、`windows classified 0` | 韌體沒有輸出推論行：檢查模型初始化的開機訊息 |
| 機率永遠貼在同一類 | 正規化或量化參數不一致（PROTOCOL.md 第 5 節第 6、9 條） |
| 認得到但名稱錯 | 類別順序不一致（第 5 節第 7 條） |
| 靜置時一直觸發 | none 不是第 0 類，或 none 的資料不夠多樣 |
| notebook 準確率高，板子上認不到 | 對照 PROTOCOL.md 第 5 節逐條檢查；並確認 X-CUBE-AI 匯入的是最新的模型（第 6 節的 MD5 核對） |
| 一直誤觸發 | 多錄一些 none；或提高閾值（韌體與 `mpu6050_live.py` 一起改） |

---

## 5. 版本與程式碼註解

- 測試過的版本：Python 3.12、TensorFlow 2.16.2、Keras 3.15.1、NumPy 1.26.4、scikit-learn 1.5.2、matplotlib 3.9.2、pyserial 3.5、ipykernel 7.4.0（`requirements.txt`）。
- `train_gesture_4class.py` 產生的 int8 模型，在原始 demo 專案中匯入 X-CUBE-AI 10.2.1 並在 NUCLEO-F446RE 上執行過。
- 程式註解裡的「contract row N」是 PROTOCOL.md 第 5 節契約表的第 N 條。註解提到的 GUI_GUIDE、PROJECT_SPEC 是原始 demo 專案的設計文件，沒有包含在這個工具包裡；使用上需要的內容都已整理在本文件與 PROTOCOL.md。
