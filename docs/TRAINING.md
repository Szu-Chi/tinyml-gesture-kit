# 訓練 notebook 說明

`notebooks/train_gesture_4class.ipynb` 讀取 `dataset/` 裡錄好的手勢資料，訓練一個一維 CNN，量化成 int8，產生要匯入 X-CUBE-AI 的模型檔。這份文件說明怎麼執行、每一步在做什麼、輸出怎麼看，以及準確率不理想時怎麼處理。**整個過程不需要修改程式。**

目錄：

1. [執行之前](#1-執行之前)
2. [三種執行方式](#2-三種執行方式)
3. [整體流程](#3-整體流程)
4. [每一步在做什麼](#4-每一步在做什麼)
5. [產生的檔案](#5-產生的檔案)
6. [準確率不理想時](#6-準確率不理想時)
7. [報告可以用的內容](#7-報告可以用的內容)
8. [維護說明](#8-維護說明)

---

## 1. 執行之前

- 已照 [README](../README.md) 安裝好環境（Python 3.12、`python -m pip install -r requirements.txt`），並啟用虛擬環境。
- `dataset/` 裡有 `none/`、`circle/`、`cross/`、`check/` 四個資料夾，裡面是用 `tools/mpu6050_collect.py` 錄的 CSV。每類至少 10 筆才能執行，**建議每類 100 筆以上**。
- 不需要 GPU；一般筆電約 1～2 分鐘，資料越多越久。

---

## 2. 三種執行方式

`notebooks/` 裡的 `.ipynb` 與 `.py` 是同一份程式，擇一執行即可。

| 方式 | 步驟 | 適合 |
|---|---|---|
| **VS Code**（建議） | 安裝 Python 與 Jupyter 擴充套件 → 開啟 `notebooks/train_gesture_4class.ipynb` → 右上角 **Select Kernel** 選工具包的 `.venv` → **Run All** | 逐步看說明、表格與圖 |
| **Jupyter** | `python -m pip install notebook` → 在工具包資料夾執行 `jupyter notebook` → 瀏覽器開啟 `notebooks/train_gesture_4class.ipynb` → **Run → Run All Cells** | 用瀏覽器操作 |
| **命令列** | 在工具包資料夾執行 `python notebooks/train_gesture_4class.py` | 只要結果；圖存在 `results/`，不另外開視窗 |

在 notebook 裡也可以一格一格執行（每格左邊的 ▶），但要**從第 1 格依序往下**：後面的格子會用到前面算出的變數。中途重錄了資料，就從第 1 格重新執行（Run All）。

---

## 3. 整體流程

```
dataset/<類別>/*.csv          每筆 200 × 6（2 秒、六軸）
        │
        ▼
正規化：加速度除以 2 g、角速度除以 250 °/s → 約 −1～+1
        │
        ├──► 5-fold 交叉驗證（評估用）
        │       每一折：訓練 float 模型 → PTQ 量化成 int8 → 兩者都預測沒看過的那一折
        │       結果：out-of-fold 準確率、量化損失、混淆矩陣
        │
        └──► 最終模型（部署用）
                用全部資料訓練 → 匯出 float 與 int8 模型
                結果：models/gesture_4class_int8.tflite → 匯入 X-CUBE-AI
```

交叉驗證回答「這個訓練方法有多準」；最終模型才是要放進板子的那一個。兩者用的是同一套模型與設定。

---

## 4. 每一步在做什麼

notebook 分成 7 步，每一步前面都有說明格。以下補充背景與「輸出怎麼看」；範例輸出是用 demo 資料中每類約 25 筆（共 101 筆）執行的結果，資料比建議的少，所以準確率偏低，正好可以用來說明混淆矩陣怎麼看。

### 步驟 1　環境與設定

載入套件，設定常數與路徑。常數分兩組：

**契約常數**（與韌體必須一致，見 [PROTOCOL.md](../PROTOCOL.md) 第 5 節，不要修改）

| 常數 | 值 | 意義 |
|---|---|---|
| `CLASSES` | `none, circle, cross, check` | 類別與順序；none 必須是第 0 類 |
| `WINDOW_N`、`N_CH` | 200、6 | 一筆資料：200 個時間點 × 6 個通道 |
| `ACCEL_SCALE`、`GYRO_SCALE` | 2.0、250.0 | 正規化用的量程（±2 g、±250 °/s） |

**訓練設定**

| 常數 | 值 | 意義 |
|---|---|---|
| `EPOCHS` | 80 | 最多訓練幾輪；通常會被 early stopping 提早停止 |
| `BATCH` | 16 | 每次更新權重用幾筆資料 |
| `PATIENCE` | 15 | 驗證 loss 連續幾輪沒有進步就停止，並回到最好的那一輪 |
| `VAL_FRAC` | 0.15 | 從訓練資料切 15% 當驗證集 |
| `N_FOLDS` | 5 | 交叉驗證分幾折 |
| `AUG_SHIFT`、`AUG_SIGMA` | 25、0.02 | 資料增強：時間平移 ±25 筆（±0.25 秒）、加雜訊（滿量程的 2%） |
| `REP_STRIDE` | 4 | PTQ 的代表性資料：每 4 筆訓練資料取 1 筆 |
| `SEED` | 42 | 亂數種子：同樣的資料，每次執行結果相同 |

### 步驟 2　讀取資料

逐一讀取 `dataset/<類別>/*.csv`：前 3 行註解、第 4 行欄位名之後，必須剛好 200 行 × 6 欄，形狀不對的檔案（例如錄到一半中斷）會被跳過並列出檔名。

```
  none        26 files
  circle      25 files
  cross       25 files
  check       25 files

skipped 0 files (every CSV is 200 x 6)
class counts : none=26, circle=25, cross=25, check=25
majority-class share = 25.7%
```

- **class counts**：每類幾筆。各類筆數差太多時，模型容易偏向多的那一類；none 可以比其他類多一些。
- **majority-class share**：最多那一類佔全部的比例。模型全部猜同一類也有這個準確率，所以模型的準確率要明顯高於它才算有學到東西。

圖 `results/dataset.png` 畫出每一類的第一筆資料（上排加速度、下排角速度，紅綠藍是 x、y、z）：

<p align="center"><img src="images/dataset.png" width="760" alt="每一類第一筆資料的波形"></p>

none 應該大致平穩（靜置時 z 軸約 1 g）；三種手勢的波形應該看得出差別。某一類的波形看起來和 none 一樣平，多半是錄的時候沒有做動作，或標籤選錯。

### 步驟 3　正規化

加速度除以 2、角速度除以 250，六個通道都落在約 −1～+1。神經網路對輸入的尺度很敏感：不正規化時，角速度的數值是加速度的上百倍，大的通道會主導訓練。韌體在推論前也要做同樣的除法（契約第 6 條）。

```
raw X  range : min=-250.100  max=+250.100
Xs     range : min=-1.000  max=+1.000   (+-1 = full scale)
saturated samples per channel (%):  ax=1.8  ay=0.2  az=0.0  gx=9.0  gy=13.6  gz=1.8
windows touching full scale at least once: 74 / 101  (expected, not a bug)
```

- `Xs range` 應該在 ±1 以內。
- **saturated**：剛好到量程上限（±2 g 或 ±250 °/s）的比例。快速的手勢常讓角速度飽和，這是正常的：錄資料與展示時板子上的截斷一樣，模型照樣學得起來。不要為此改大量程，否則已錄的資料就和新的韌體對不上，要全部重錄。

### 步驟 4　模型與工具函式

模型是課堂 CH02 的一維 CNN，只用 X-CUBE-AI 完整支援的層：

| 層 | 輸出形狀 | 參數 | 作用 |
|---|---|---|---|
| 輸入 | 200 × 6 | — | 2 秒、6 個通道 |
| Conv1D：16 個濾波器、K = 5、stride 2、ReLU | 100 × 16 | 496 | 找短的樣式；stride 2 讓長度減半 |
| MaxPooling1D(2) | 50 × 16 | — | 長度減半 |
| Conv1D：24 個濾波器、K = 5、stride 2、ReLU | 25 × 24 | 1,944 | 把短樣式組合成長的 |
| MaxPooling1D(2) | 12 × 24 | — | 長度減半 |
| GlobalAveragePooling1D | 24 | — | 每個通道平均成一個數 |
| Dropout(0.3) | 24 | — | 訓練時隨機關掉 30%，減少過擬合 |
| Dense(16)、ReLU | 16 | 400 | 全連接層 |
| Dense(4)、softmax | 4 | 68 | 四類的機率 |

參數數可以自己驗算：第一個卷積層 5 × 6 × 16 + 16 = 496，第二個 5 × 16 × 24 + 24 = 1,944，兩個全連接層 24 × 16 + 16 = 400、16 × 4 + 4 = 68，共 2,908 個。notebook 印出的模型摘要（`Total params: 2,908`）應該和這張表一致。

這一格也定義了幾個工具函式：

- **資料增強** `augment()`：每筆訓練資料多做 2 份，時間軸平移 ±0.25 秒並加一點雜訊。手勢在 2 秒視窗裡的位置每次都不一樣，增強讓模型不依賴「手勢剛好在視窗的哪裡」。只用在訓練資料，驗證與測試資料保持原樣，否則準確率會虛高。
- **int8 量化** `convert_int8()`：課堂 CH03 的 PTQ。用一部分訓練資料當代表性資料，估計每一層的數值範圍，轉成全整數的 TensorFlow Lite 模型；輸入與輸出也設成 int8，韌體才對得上（契約第 10 條）。
- **int8 預測** `int8_predict()`：用和韌體一樣的方法把輸入量化成 int8 再推論，所以這裡算出的 int8 準確率，就是板子上應該看到的。

### 步驟 5　5-fold 交叉驗證

資料只有幾百筆，只切一次訓練／測試，準確率會隨「哪幾筆剛好被分到測試」跳動很大。交叉驗證把資料分成 5 份（每份各類的比例相同），輪流拿 1 份當測試、其餘 4 份訓練，共做 5 次。每一次：

1. 從訓練的 4 份再切 15% 當驗證集（訓練時決定何時停止）。
2. 訓練資料做增強，訓練一個新的 float 模型。
3. 做 PTQ，得到 int8 模型。
4. float 與 int8 模型都預測沒參與訓練的那 1 份。

做完 5 次，每一筆資料都剛好被「沒看過它的模型」預測過一次，合起來就是 **out-of-fold 準確率**。

```
fold 1/5  n_test= 21  float=100.00%   int8=100.00%   (  8.0 s)
fold 2/5  n_test= 20  float= 85.00%   int8= 85.00%   ( 14.5 s)
fold 3/5  n_test= 20  float= 80.00%   int8= 80.00%   ( 22.5 s)
fold 4/5  n_test= 20  float= 95.00%   int8= 95.00%   ( 30.5 s)
fold 5/5  n_test= 20  float=100.00%   int8=100.00%   ( 38.5 s)

  out-of-fold float : 92.08%  (+- 8.1%)
  out-of-fold int8  : 92.08%  (+- 8.1%)
  quantisation loss : 0.000 percentage points
```

- **每一折的準確率**：每折只有約 20 筆，錯一筆就差 5%。各折差很多（例子是 80%～100%），代表資料少、結果不穩；資料越多，各折越接近。
- **out-of-fold float／int8**：報告要用的準確率。
- **quantisation loss**：float 減 int8，單位是百分點。兩者是在同一批資料上比的，所以可以直接相減；這個小模型通常是 0 或接近 0。

接著是 int8 的混淆矩陣：

```
int8 out-of-fold confusion matrix (rows = true, cols = pred)
                none  circle   cross   check
  none            21       0       2       3
  circle           0      23       2       0
  cross            0       1      24       0
  check            0       0       0      25
  errors: 8 / 101
  per-class accuracy (int8): none 80.8%, circle 92.0%, cross 96.0%, check 100.0%
```

<p align="center"><img src="images/confusion.png" width="760" alt="out-of-fold 混淆矩陣：float32 與 int8"></p>

每一列是實際的類別、每一欄是模型的預測；對角線是判對的。例子裡 none 有 5 筆被判成手勢（2 筆 cross、3 筆 check），none 的準確率只有 80.8%：展示時這代表**不做手勢也可能誤觸發**。改善的方向是多錄各種 none（見第 6 節），而不是只看總準確率。

### 步驟 6　最終模型

用全部資料重新訓練一次（同樣切 15% 當驗證集），匯出模型檔：

```
final model: 47 epochs (best epoch 32), val_acc=93.75%, params=2908

exported:
  models/gesture_4class.keras            72.9 KB
  models/gesture_4class_float.tflite     16.6 KB
  models/gesture_4class_int8.tflite      10.1 KB

final int8 model on the full dataset (train-set accuracy, NOT a CV number): 99.01%
```

- **47 epochs (best epoch 32)**：第 32 輪的驗證 loss 最低，之後 15 輪都沒有進步，所以在第 47 輪停止，並回到第 32 輪的權重。
- **最後一行**：最終模型對全部資料的準確率。這些資料它在訓練時都看過，數字一定偏高，**不能**當作模型的準確率；報告請用步驟 5 的 out-of-fold 數字。
- **檔案大小**：int8 模型約 10 KB。權重本身只有約 3 KB，檔案裡還有模型結構與量化參數，所以整個檔案沒有縮小到 float 版的 1/4。

訓練曲線 `results/training_curves.png`：

<p align="center"><img src="images/training_curves.png" width="760" alt="最終模型的訓練曲線"></p>

訓練與驗證的 loss 一開始一起下降；之後訓練 loss 繼續下降、驗證 loss 持平或回升，表示模型開始記住訓練資料（過擬合），early stopping 在那附近停止。虛線是最後保留的那一輪。驗證 loss 一路明顯上升、或驗證準確率遠低於訓練準確率，通常是資料太少。

### 步驟 7　契約檢查

```
TFLite 張量（X-CUBE-AI Analyze 報告應該一模一樣）：
  input  int8(1, 200, 6)    QLinear(scale=0.008345299, zero_point=-1)
  output int8(1, 4)         QLinear(scale=0.003906250, zero_point=-128)
========================================================================
model  : models/gesture_4class_int8.tflite  (10344 B)  <- import THIS one into X-CUBE-AI
MD5    : bd92110a20ed75c604ce2a6d50a4f15c  <- must equal model_hash in the X-CUBE-AI report
```

- **input／output 的 scale 與 zero point**：X-CUBE-AI Analyze 報告的輸入輸出應該是同樣的值。每次重新訓練都會變，所以韌體要從網路資訊讀取，不要寫死（[PROTOCOL.md](../PROTOCOL.md) 第 6 節）。
- **MD5**：模型檔的指紋。X-CUBE-AI 產生的 `X-CUBE-AI/App/<network name>_generate_report.txt` 裡的 `model_hash` 應該等於這個值；不一樣，代表板子上用的不是最新的模型（重新訓練後忘了重新匯入、重新產生程式碼）。
- 上半部印出的類別順序、視窗長度、正規化常數，是韌體裡要寫成一樣的值。

重點數字同時寫進 `results/summary.txt`。

---

## 5. 產生的檔案

| 檔案 | 內容 |
|---|---|
| `models/gesture_4class_int8.tflite` | **要匯入 X-CUBE-AI 的模型**（int8 輸入輸出） |
| `models/gesture_4class_float.tflite` | float32 版本，比較大小用 |
| `models/gesture_4class.keras` | Keras 原始模型，備查 |
| `results/summary.txt` | 筆數、out-of-fold 準確率、量化損失、混淆矩陣、模型大小、量化參數、MD5 |
| `results/dataset.png` | 每一類第一筆資料的波形 |
| `results/confusion.png` | out-of-fold 混淆矩陣（float32 與 int8） |
| `results/training_curves.png` | 最終模型的訓練曲線 |

每次執行都會覆蓋這些檔案；想保留某一次的結果，先把 `models/`、`results/` 複製到別的地方。

---

## 6. 準確率不理想時

**先改資料，不要先改模型。**這個模型對這類手勢已經足夠；準確率不好，幾乎都是資料的問題。

| 現象 | 可能的原因 | 處理 |
|---|---|---|
| 整體準確率偏低 | 每類筆數太少；同一類的做法不一致；標籤錯 | 每類補到 100 筆以上；固定握法與動作；用採集介面右上角看剛錄的波形，錄錯就刪 |
| 某兩類常互相判錯 | 兩個動作太像 | 讓動作更有區別（方向、幅度、節奏）；多錄這兩類 |
| none 被判成手勢 | none 不夠多樣 | 多錄各種「不是手勢」的情況：靜置、隨手晃、拿起放下、走動 |
| 手勢被判成 none | 手勢做得太小或太慢，2 秒內沒做完 | 動作做完整、在 2 秒內完成 |
| 各折的準確率差很多 | 資料少，或少數幾筆特別不同 | 多錄；從混淆矩陣找出常錯的類別，檢查那些資料 |
| 準確率剛好等於 majority-class share | 模型什麼都沒學到 | 用採集介面確認錄到的資料真的有在變化（韌體輸出正確、不是全 0） |
| 量化損失超過 2～3 個百分點 | 量化誤差影響了判斷 | 先多錄資料、重新訓練後再比較；看混淆矩陣是哪一類在 int8 變差 |
| notebook 準確率高，板子上認不到 | 訓練與韌體不一致 | 對照 [PROTOCOL.md](../PROTOCOL.md) 第 5 節逐條檢查；確認匯入的是最新的模型（MD5） |

改了資料之後，從頭重新執行 notebook，再重新匯入 X-CUBE-AI。

---

## 7. 報告可以用的內容

- `results/summary.txt`：每類筆數、out-of-fold 的 float 與 int8 準確率、量化損失、各類準確率。
- `results/confusion.png`：回答「哪兩類最容易混？為什麼？」。
- `results/training_curves.png`：說明訓練在第幾輪停止、有沒有過擬合。
- `results/dataset.png`：資料集的說明。
- 量化損失與模型大小（float 與 int8）：回答「量化損失是多少？為什麼？」。

---

## 8. 維護說明

- `notebooks/train_gesture_4class.py` 是原始檔，`.ipynb` 由它產生：修改時改 `.py`，再用 [jupytext](https://jupytext.readthedocs.io/) 轉成 `.ipynb`（轉出來的 notebook 不含執行結果）：

  ```
  python -m pip install jupytext
  jupytext --to ipynb notebooks/train_gesture_4class.py
  ```

- 這份文件的範例輸出與圖，是用 demo 資料中的 101 筆執行的；demo 的完整資料（516 筆）約為 99.6%。
