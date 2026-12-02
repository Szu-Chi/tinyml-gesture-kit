# tinyml-gesture-kit：手勢辨識專案的 PC 端工具包

在 STM32F446RE 上執行 int8 1D CNN，用 MPU6050 辨識三種手勢（畫圓、打叉、打勾）。這個工具包提供專案在 PC 端需要的程式：檢查韌體輸出、資料採集、模型訓練與量化、即時展示。

**各組只需要撰寫 MCU 韌體**，讓 UART 的輸出符合[通訊協定](#3-通訊協定摘要)，整個系統就能運作；工具包裡的 Python 程式不需要修改，也不需要撰寫 Python。

## 目錄

1. [系統架構](#1-系統架構)
2. [下載與安裝](#2-下載與安裝)
3. [通訊協定（摘要）](#3-通訊協定摘要)
4. [流程：三個里程碑](#4-流程三個里程碑)
5. [各工具用法](#5-各工具用法)
6. [常見問題](#6-常見問題)
7. [版本與程式碼註解](#7-版本與程式碼註解)

---

## 1. 系統架構

<p align="center"><img src="docs/images/system.png" width="760" alt="系統架構：MPU6050 經 I²C 接到 STM32F446RE，STM32 經 UART 把三種文字行送到 PC 上的工具包；PC 訓練出的 int8 模型經 X-CUBE-AI 編進韌體"></p>

- **韌體（各組撰寫）**：從 MPU6050 讀六軸資料，以 100 Hz 輸出感測資料行；每 0.25 秒用最近 2 秒的資料做一次 int8 推論，輸出四類機率、預測與手勢事件，並控制 LD2。
- **工具包（本 repo）**：從 UART 讀這些文字行，負責檢查格式、錄資料、訓練、即時展示。兩邊之間唯一的介面就是 UART 的三種文字行。
- **模型的路徑**（圖中虛線）：訓練 notebook 產生 int8 模型（`.tflite`），用 STM32CubeMX 的 X-CUBE-AI 轉成 C 程式與權重陣列，編進韌體。

| 檔案 | 用途 |
|---|---|
| [`PROTOCOL.md`](PROTOCOL.md) | 通訊協定與契約（寫韌體之前先讀） |
| `tools/check_stream.py` | 檢查韌體的 UART 輸出（每次改完韌體都跑一次） |
| `tools/mpu6050_collect.py` | 資料採集介面：每次錄 2 秒，存成 CSV |
| `notebooks/train_gesture_4class.ipynb` | 訓練 1D CNN、int8 量化、5-fold 評估 |
| [`docs/TRAINING.md`](docs/TRAINING.md) | 訓練 notebook 每一步的說明 |
| `tools/mpu6050_live.py` | 即時辨識儀表板（模型部署之後） |
| `tools/mpu6050_viewer.py` | 3D 姿態顯示（選用）：確認感測器的軸向 |
| `examples/` | 每一類一個 CSV 範例（格式參考，不會被訓練讀到） |

`tools/`、`notebooks/`、`dataset/`、`models/`、`results/` 必須放在同一層：程式用自己所在的位置找這些資料夾，與終端機目前所在的資料夾無關。`dataset/`、`models/`、`results/` 第一次使用時會自動建立。

---

## 2. 下載與安裝

用 git 下載：

```
git clone https://github.com/Szu-Chi/tinyml-gesture-kit.git
cd tinyml-gesture-kit
```

或在本頁按 **Code → Download ZIP**，解壓縮後的資料夾是 `tinyml-gesture-kit-main`。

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

## 3. 通訊協定（摘要）

韌體透過 ST-LINK 的虛擬序列埠（Nucleo 板上的 USB）送出 ASCII 文字：**115200 bps、8N1**，一行一筆，行尾 `\r\n`，**只用整數**（newlib-nano 的 `printf` 預設不支援 `%f`）。工具只認下面三種行，其他行（開機訊息、除錯訊息）都會被略過。

**① 感測資料行**：每 10 ms 一行（100 Hz）

```
A[mg] <ax> <ay> <az> | G[0.1dps] <gx> <gy> <gz>
```

加速度的單位是 mg（1 g = 1000 mg）、角速度是 0.1 °/s，都是整數；順序固定先加速度 x、y、z，再角速度 x、y、z。

**② 推論行**：每 25 筆感測資料一行（4 Hz）

```
AI <p0> <p1> <p2> <p3> pred=<name> t_us=<n>
```

`p0`～`p3` 是四類的機率（百分比整數），順序固定 none、circle、cross、check；`pred` 是機率最大的類別；`t_us` 是這一次推論花的時間（µs）。

**③ 事件行**：手勢被確認時才輸出

```
EVT <name>
```

`<name>` 只能是 `circle`、`cross` 或 `check`；none 不發事件。

UART 上的輸出長這樣（節錄，數字只是例子）：

```
A[mg]    -12     34   1002 | G[0.1dps]      5    -12      3
A[mg]     88    -41    975 | G[0.1dps]    312   -190     45
A[mg]    102    -56    941 | G[0.1dps]    350   -221     60
AI 3 93 2 2 pred=circle t_us=1816
EVT circle
A[mg]     97    -60    930 | G[0.1dps]    341   -230     58
```

推論行接在第 25、50、75……筆感測資料行之後；事件行接在觸發它的那一行推論行之後。三種行在時間上的關係，以及事件怎麼去彈跳：

<p align="center"><img src="docs/images/protocol_timeline.png" width="760" alt="三種行的時間關係：感測資料行每 10 ms 一行；滿 200 筆後每 0.25 s 一行推論行；circle 的機率連續兩次 ≥ 75% 時輸出 EVT circle，之後 1.5 s 內不再發事件"></p>

1. 開機後滿 200 筆（2 秒）才開始推論；之後每 25 筆推論一次，輸入是**最近 200 筆**、由舊到新。
2. 預測不是 none、而且機率 ≥ **75%**，這一次才算「被接受」，LD2 亮；否則視為 none、LD2 熄滅。
3. **連續兩次被接受、類別相同**，而且距上一個事件至少 **1.5 秒**，才輸出一行 `EVT`。所以事件一定比動作結束晚 0.25～0.5 秒，這是設計，不是錯誤。

### 訓練↔韌體契約（重點）

訓練時的資料處理，韌體推論時必須一模一樣：

| 項目 | 規定 |
|---|---|
| 模型輸入 | 最近 200 筆 × 6 軸，順序 ax ay az gx gy gz，由舊到新 |
| 感測器設定 | 加速度 ±2 g、角速度 ±250 °/s，100 Hz |
| 正規化 | 換成 g 與 °/s 後，加速度除以 2、角速度除以 250，再量化成 int8 |
| 類別順序 | none、circle、cross、check（none 是第 0 類） |
| 量化參數 | 每次重新訓練都會變：從 X-CUBE-AI 產生的網路資訊讀取，不要寫死 |
| 信心閾值 | 75%（韌體與 `tools/mpu6050_live.py` 的 `CONF_THRESHOLD` 一致） |

任何一條不一致都不會有錯誤訊息，只會出現「notebook 的準確率很高，板子上卻認不到」。完整的格式規則、15 條契約、X-CUBE-AI 部署要點與檢查清單，見 **[PROTOCOL.md](PROTOCOL.md)**。

---

## 4. 流程：三個里程碑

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

## 5. 各工具用法

共通選項：

- `-p <序列埠>`：指定序列埠，例如 Windows 的 `COM5`、macOS 的 `/dev/tty.usbmodem1103`。不加時會列出所有序列埠，ST-LINK 標為預設，直接按 Enter。
- `--sim`：不接板子，用合成資料。
- `--theme light`：淺色配色（投影時看不清楚可改用）。

**序列埠同一時間只能被一個程式開啟。** 開工具之前，先關掉 STM32CubeIDE 的 serial console、其他終端機程式，以及其他工具。

### check_stream.py：檢查韌體輸出

```
python tools/check_stream.py            # 聽 10 秒
python tools/check_stream.py -t 20      # 聽 20 秒
```

聽完後列出：感測資料行的速率與數值範圍、推論行與事件行的檢查結果，以及所有不符合格式的行。開始的前幾秒讓板子靜置（用來檢查重力約 1000 mg）；要檢查事件行時，在聽的期間做幾次手勢。全部通過時的輸出（這裡是 `--sim` 的結果）：

```
== 串流檢查：6 秒，來源 sim ==

感測資料行（A[mg] ... | G[0.1dps] ...）：601 行
  [OK] 速率 100.0 Hz（規定 100 Hz）
       兩行之間最長 15 ms（PC 端收資料會有幾十 ms 的抖動，屬正常）
       範圍：ax -525..619  ay -298..515  az 620..1463  gx -1030..1207  gy -1261..1139  gz -826..687
  [OK] 加速度大小平均 1060 mg（靜置時應約 1000 mg，也就是 1 g）

推論行（AI p0 p1 p2 p3 pred=... t_us=...）：24 行
  [OK] 速率 4.00 Hz（規定 4 Hz，每 25 筆感測資料一次）
  [OK] 四類機率加總 100..100（應約 100）
  [OK] pred 都是 none / circle / cross / check
       推論時間 t_us 1705..1891 µs

事件行（EVT ...）：1 行
  [OK] 事件：check

結果：沒有發現問題
```

有問題的項目會標成 `[!!]`，那就是要修的地方；不符合格式的行會逐行列出。M1 還沒有推論時，推論行與事件行顯示 0 行是正常的。

### mpu6050_collect.py：資料採集

```
python tools/mpu6050_collect.py
```

<p align="center"><img src="docs/images/collect.png" width="760" alt="資料採集介面：左上即時波形，右上剛錄好的一筆，左下選手勢與錄製按鈕，右下各類筆數"></p>
<p align="center"><sub>資料採集介面：左上是即時波形，右上是剛錄好的一筆（2 秒），左下選手勢與錄製，右下是各類已錄的筆數（畫面為 <code>--sim</code> 模式的合成資料）</sub></p>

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

三種執行方式，擇一：

- **VS Code（建議）**：安裝 Python 與 Jupyter 擴充套件 → 開啟 `notebooks/train_gesture_4class.ipynb` → 右上角 **Select Kernel** 選 `.venv` → **Run All**。
- **Jupyter**：`python -m pip install notebook` → `jupyter notebook` → 開啟 `notebooks/train_gesture_4class.ipynb` → **Run All Cells**。
- **命令列**：`python notebooks/train_gesture_4class.py`（同樣的程式；圖只存檔，不顯示）。

notebook 分 7 步，每一步前面都有說明：讀取資料 → 正規化 → 模型 → 5-fold 交叉驗證 → 最終模型 → 契約檢查。產生的檔案：

- `models/gesture_4class_int8.tflite`：**要匯入 X-CUBE-AI 的模型**（另有 float 版與 Keras 原始模型備查）。
- `results/summary.txt`：out-of-fold 準確率、量化損失、混淆矩陣、量化參數、模型的 MD5。
- `results/*.png`：每類的波形、混淆矩陣、訓練曲線。

最重要的結果是混淆矩陣：每一列是實際的類別、每一欄是模型的預測，對角線是判對的；左邊是 float32、右邊是量化後的 int8。

<p align="center"><img src="docs/images/confusion.png" width="760" alt="out-of-fold 混淆矩陣：float32 與 int8"></p>
<p align="center"><sub>out-of-fold 混淆矩陣（用部分 demo 資料跑出來的例子，共 101 筆）</sub></p>

例子裡 none 有 5 筆被判成手勢，代表展示時不做手勢也可能誤觸發。每一步在做什麼、輸出怎麼看、準確率不理想時怎麼辦、報告可以用哪些內容，見 **[docs/TRAINING.md](docs/TRAINING.md)**。

### mpu6050_live.py：即時辨識儀表板

```
python tools/mpu6050_live.py
```

<p align="center"><img src="docs/images/live.png" width="760" alt="即時辨識儀表板：左邊是感測波形與模型的 2 秒視窗，右邊是預測、四類機率與事件紀錄"></p>
<p align="center"><sub>即時辨識儀表板（畫面為 <code>--sim</code> 模式的合成資料）</sub></p>

- **左：感測波形**：最近 5 秒的加速度與角速度；藍色陰影是模型這一次看的 2 秒視窗。
- **右上：預測**：目前視窗的預測與信心；過 75% 閾值才顯示手勢名稱。收到事件行時卡片會亮起並停留 1.4 秒。
- **右中：機率**：四類的機率；虛線是 75% 閾值。
- **右下：事件**：收到的事件，最新的在最上面。
- **底部狀態列**：板上推論時間、已推論的視窗數、資料速率（應約 100 Hz）。

儀表板只顯示板子送來的結果，不在 PC 上推論。閾值線的位置由 `tools/mpu6050_live.py` 的 `CONF_THRESHOLD = 75` 決定，應與韌體一致。

### mpu6050_viewer.py：3D 姿態（選用）

```
python tools/mpu6050_viewer.py
```

<p align="center"><img src="docs/images/viewer.png" width="760" alt="3D 姿態顯示：左邊是加速度與角速度波形，右上是 3D 板子，右下是 roll、pitch、yaw"></p>
<p align="center"><sub>3D 姿態顯示（畫面為 <code>--sim</code> 模式的合成資料）</sub></p>

用互補濾波把加速度與角速度合成 roll、pitch、yaw，畫出 3D 板子。roll 與 pitch 會被重力修正；yaw 沒有磁力計可以修正，只能積分角速度，所以會慢慢漂移。轉動板子時，畫面的轉向不對，代表軸向或正負號有問題。

---

## 6. 常見問題

| 症狀 | 原因與處理 |
|---|---|
| 序列埠打不開（could not open port、Resource busy、PermissionError） | 序列埠被其他程式佔用：關掉 STM32CubeIDE 的 console、其他終端機程式或另一個工具 |
| 狀態燈是黃色的 NO DATA、波形不動 | 選錯序列埠、板子沒在執行（按 reset）、鮑率不是 115200，或格式不符（用 `check_stream.py` 檢查） |
| pip install 找不到 tensorflow 2.16.2 | Python 版本不是 3.12：用 `python --version` 確認 |
| Windows 安裝 tensorflow 出現路徑太長的錯誤 | 把工具包放在較短的路徑（例如 `C:\tinyml\`），或開啟 Windows 的長路徑支援 |
| 波形有動，但沒有機率（windows classified 0） | 韌體沒有輸出推論行：檢查模型初始化的開機訊息 |
| 機率永遠貼在同一類 | 正規化或量化參數不一致（PROTOCOL.md 第 5 節第 6、9 條） |
| 認得到但名稱錯 | 類別順序不一致（第 5 節第 7 條） |
| 靜置時一直觸發 | none 不是第 0 類，或 none 的資料不夠多樣 |
| notebook 準確率高，板子上認不到 | 對照 PROTOCOL.md 第 5 節逐條檢查；並確認 X-CUBE-AI 匯入的是最新的模型（第 6 節的 MD5 核對） |
| 一直誤觸發 | 多錄一些 none；或提高閾值（韌體與 `mpu6050_live.py` 一起改） |

---

## 7. 版本與程式碼註解

- 測試過的版本：Python 3.12、TensorFlow 2.16.2、Keras 3.15.1、NumPy 1.26.4、scikit-learn 1.5.2、matplotlib 3.9.2、pyserial 3.5、ipykernel 7.4.0（`requirements.txt`）。
- `train_gesture_4class.py` 產生的 int8 模型，在原始 demo 專案中匯入 X-CUBE-AI 10.2.1 並在 NUCLEO-F446RE 上執行過。
- 程式註解裡的「contract row N」是 PROTOCOL.md 第 5 節契約表的第 N 條。註解提到的 GUI_GUIDE、PROJECT_SPEC 是原始 demo 專案的設計文件，沒有包含在這個工具包裡；使用上需要的內容都已整理在本文件與 PROTOCOL.md。
