# 通訊協定與訓練↔韌體契約

PC 端的工具只讀 UART 送來的文字行。韌體的輸出符合本文件，採集、訓練、即時展示的工具就能直接使用，不需要修改任何 Python 程式。

本文件的內容：

| 節 | 內容 | 哪個里程碑需要 |
|---|---|---|
| 0 | 序列埠設定與共通規則 | M1 |
| 1 | 感測資料行（100 Hz） | M1 |
| 2 | 推論行（4 Hz） | M3 |
| 3 | 事件行（去彈跳後的手勢） | M3 |
| 4 | 其他行 | — |
| 5 | 訓練↔韌體契約表 | M1～M3 |
| 6 | X-CUBE-AI 部署要點 | M3 |
| 7 | 檢查清單 | M1～M3 |

---

## 0. 序列埠設定與共通規則

| 項目 | 規定 |
|---|---|
| 介面 | ST-LINK 虛擬序列埠（Nucleo 板上的 USB） |
| 鮑率 | **115200**，8 個資料位元、無同位、1 個停止位元（8N1） |
| 編碼 | ASCII 文字，一行一筆 |
| 行尾 | `\r\n`（只有 `\n` 也可以） |
| 數字 | **只用整數**。newlib-nano 的 `printf` 預設不支援 `%f`，所以加速度用 mg、角速度用 0.1 °/s 表示 |

工具的解析方式：逐行讀取，用正規表示式比對（`tools/mpu_serial.py` 的 `LINE_RE`、`AI_RE`、`EVT_RE`）；比對不到的行會被略過，不會報錯。格式錯一個字，畫面就是空白，所以每次改完韌體都先執行 `python tools/check_stream.py` 檢查。

---

## 1. 感測資料行（每 10 ms 一行，100 Hz）

格式：

```
A[mg] <ax> <ay> <az> | G[0.1dps] <gx> <gy> <gz>
```

範例（板子平放靜置）：

```
A[mg]    -12     34   1002 | G[0.1dps]      5    -12      3
```

對應的 `printf` 格式字串：

```c
"A[mg] %6d %6d %6d | G[0.1dps] %6d %6d %6d\r\n"
```

| 欄位 | 意義 | 單位 | 範圍 |
|---|---|---|---|
| `ax ay az` | 三軸加速度 | mg（1 g = 1000 mg），整數 | −2000～2000（量程 ±2 g） |
| `gx gy gz` | 三軸角速度 | 0.1 °/s，整數 | −2500～2500（量程 ±250 °/s） |

規則：

1. `A[mg]`、`|`、`G[0.1dps]` 照寫（大小寫、方括號都要一樣）；數字之間至少一個空白，寬度不限（`%6d` 只是為了對齊）。
2. 數字是整數，可以有負號；不能有小數點，也不能有 `+` 號。
3. 順序固定：先加速度 x、y、z，再角速度 x、y、z。
4. **100 Hz 要準**：每 10 ms 一行。排程用「下一次的期限每次加 10 ms」的方式（例如 `next_tick += 10`，等到 `HAL_GetTick()` 到達期限再做），不要在迴圈結尾寫 `HAL_Delay(10)`：讀感測器與 `printf` 的時間會累加上去，實際只剩 80～90 Hz。
5. 頻寬：一行約 60 bytes，100 Hz 約 6 kB/s；115200 bps 約 11.5 kB/s，夠用，但不要再加其他每 10 ms 一次的除錯輸出。

板子靜置時，三軸加速度的向量長度約 1000 mg（重力）；平放時 `az` 約 +1000，翻面約 −1000。這一條對了，代表量程、換算、位元組順序都對。

PC 端收到後換算成 g 與 °/s（除以 1000、除以 10），採集工具存成 CSV（見第 5 節第 2～6 條）。

---

## 2. 推論行（每 25 筆感測資料一行，4 Hz）

格式：

```
AI <p0> <p1> <p2> <p3> pred=<name> t_us=<n>
```

範例：

```
AI 2 95 1 2 pred=circle t_us=1816
```

| 欄位 | 意義 |
|---|---|
| `p0 p1 p2 p3` | 四類的機率，百分比整數（0～100），順序固定 **none、circle、cross、check**；四捨五入後加總約 100 |
| `pred=<name>` | 機率最大的類別名稱，小寫：`none`、`circle`、`cross`、`check` |
| `t_us=<n>` | 這一次推論花的時間，微秒，整數（可用 DWT 週期計數器或計時器量測） |

規則：

1. 每收到 25 筆感測資料（0.25 秒）推論一次；輸入是**最近 200 筆**（2 秒）資料，由舊到新排列。
2. 開機後還沒累積到 200 筆之前，不推論、不輸出推論行。
3. 推論行接在第 25、50、75……筆感測資料行之後輸出，與感測資料行交錯。

---

## 3. 事件行（去彈跳後的手勢）

格式：

```
EVT <name>
```

`<name>` 只能是 `circle`、`cross`、`check`（none 不發事件）。

每次推論後：

1. **接受**：`pred` 不是 none，且該類機率 ≥ **75%**；否則這一次視為 none。
2. **LD2**：這一次被接受（不是 none）就亮，否則熄滅。
3. **事件**：這一次被接受的類別，和上一次推論被接受的類別相同（連續兩個視窗一致），而且距離上一個事件至少 **1.5 秒**，才輸出一行 `EVT <name>`。

連續兩個視窗相隔 0.25 秒，所以事件一定比動作結束晚 0.25～0.5 秒，這是設計，不是錯誤。

下圖是一次畫圓的例子（數值是假設的）：circle 的機率在 3.25 秒第一次超過 75%（被接受，LD2 亮），3.5 秒第二次被接受、類別相同，於是輸出 `EVT circle`；之後 1.5 秒內即使仍被接受，也不再發事件。

<p align="center"><img src="docs/images/protocol_timeline.png" width="760" alt="三種行的時間關係：感測資料行每 10 ms 一行；滿 200 筆後每 0.25 s 一行推論行；circle 的機率連續兩次 ≥ 75% 時輸出 EVT circle，之後 1.5 s 內不再發事件"></p>

75% 的閾值也寫在 `tools/mpu6050_live.py` 的 `CONF_THRESHOLD = 75`（畫面上的閾值線）。韌體改了閾值，這個常數也要一起改（第 5 節第 12 條）。

---

## 4. 其他行

不符合第 1～3 節格式的行（開機訊息、錯誤訊息）都會被工具略過。建議開機時印出初始化結果，例如：

```
MPU6050 init OK
GestureAI init OK
```

除錯訊息不要以 `A[`、`AI `、`EVT ` 開頭，以免和資料行混淆。

---

## 5. 訓練↔韌體契約表

下表每一條，訓練端（工具已固定）與韌體端都必須一致。任何一條不一致，常見的症狀都是：**notebook 的準確率很高，板子上卻認不到，而且沒有任何錯誤訊息**。工具程式註解裡的「contract row N」就是這張表的第 N 條。

| # | 項目 | 訓練端（工具） | 韌體端 | 不一致時的症狀 |
|---|---|---|---|---|
| 1 | 視窗長度 | 200 筆 | 模型輸入 200 × 6 | X-CUBE-AI 匯入或執行時形狀不符 |
| 2 | 取樣率 | 100 Hz（錄資料時） | 感測器輸出率 100 Hz、10 ms 排程 | 動作在時間軸上被拉長或壓縮，全部認成 none |
| 3 | 通道順序 | ax ay az gx gy gz | 輸入第 0～5 通道同樣順序 | 亂認 |
| 4 | 加速度量程 | ±2 g | 感測器設定 ±2 g | 數值差好幾倍 |
| 5 | 角速度量程 | ±250 °/s | 感測器設定 ±250 °/s | 數值差好幾倍 |
| 6 | 正規化 | 加速度除以 2 g、角速度除以 250 °/s | 餵模型前做同樣的除法（單位是 g 與 °/s） | 機率永遠貼在某一類 |
| 7 | 類別順序 | none, circle, cross, check | 名稱表同樣順序 | 認得到但名稱錯（畫圓顯示打叉） |
| 8 | none 是第 0 類 | 類別表第一個 | `pred` 不是 0 才是手勢 | 靜置時一直觸發 |
| 9 | 量化參數 | 轉檔時決定，每次重訓都會變 | 從 X-CUBE-AI 產生的網路資訊讀取，不要寫死（第 6 節） | 重訓後機率永遠貼在同一類 |
| 10 | 輸入／輸出型別 | int8／int8 | int8 緩衝區 | 結果沒有意義 |
| 11 | UART 行格式 | 第 1～3 節 | 第 1～3 節 | 畫面空白 |
| 12 | 信心閾值 | `mpu6050_live.py` 的 `CONF_THRESHOLD = 75` | 韌體的閾值 75% | 畫面的閾值線與板子的行為不一致 |
| 13 | X-CUBE-AI 網路名稱 | — | 程式呼叫的 API 名稱與 CubeMX 填的 Network name 一致 | 編譯通過、開機正常，但永遠沒有推論行 |
| 14 | 感測器型號 | 錄資料用的那一顆 | 初始化程式認得實際的晶片（見下方） | 卡在初始化，或資料看似正常卻認不到 |
| 15 | 訓練輸入的尺度 | notebook 已處理（`Xs = X / SCALE`） | — | 準確率剛好等於最多那一類的比例 |

第 6、9、10 條合起來，就是韌體把一筆感測資料放進模型輸入的方法（課堂 CH03 的仿射量化）：

```
x = 加速度[g] / 2.0      或      角速度[°/s] / 250.0
q = clamp(round(x / S_in) + Z_in, −128, 127)          （int8）
```

模型輸出的反量化：

```
p = (q_out − Z_out) × S_out          （0～1 的機率，乘 100 再四捨五入成百分比）
```

`S_in`、`Z_in`、`S_out`、`Z_out` 是模型的量化參數。反量化是單調遞增的，所以取 int8 原始輸出最大的那一類，和取反量化後最大的那一類結果相同。

第 14 條：市售的 GY-521 模組，有不少是 MPU-6500 家族的晶片，`WHO_AM_I`（0x75）讀回 0x70～0x77，而不是 MPU-6050 的 0x68。兩者的暫存器大致相容，但 MPU-6500 家族的加速度計有自己的低通濾波設定暫存器 `ACCEL_CONFIG2`（0x1D），`CONFIG`（0x1A）只影響陀螺儀；要讓兩者的頻寬一致，需另外設定 `ACCEL_CONFIG2`。詳細內容請查該晶片的 register map。

感測器的低通濾波建議設在取樣率的一半以下（例如約 44 Hz 搭配 100 Hz 取樣），避免混疊；錄資料與展示必須用同一份設定。

---

## 6. X-CUBE-AI 部署要點

1. 匯入 `models/gesture_4class_int8.tflite`（**int8**，不是 float 那一個）；Compression 選 None。
2. **Network name** 會變成檔名與 API 名稱：預設是 `network`，產生 `network.c/.h`、`ai_network_create_and_init()`、`AI_NETWORK_DATA_ACTIVATIONS_SIZE`……；填其他名字，所有名稱都跟著改。程式用的名稱必須和實際產生的一致（第 5 節第 13 條）。
3. 勾選 **Allocate inputs / outputs** 時，輸入與輸出緩衝區放在 activation buffer 裡，直接使用網路提供的指標，不要另外配置。activation buffer 依 X-CUBE-AI 的要求對齊（例如 `AI_ALIGNED(32)`）。
4. 量化參數從網路的輸入／輸出 buffer 讀取：

   ```c
   S_in  = AI_BUFFER_META_INFO_INTQ_GET_SCALE(input->meta_info, 0);
   Z_in  = AI_BUFFER_META_INFO_INTQ_GET_ZEROPOINT(input->meta_info, 0);
   S_out = AI_BUFFER_META_INFO_INTQ_GET_SCALE(output->meta_info, 0);
   Z_out = AI_BUFFER_META_INFO_INTQ_GET_ZEROPOINT(output->meta_info, 0);
   ```

5. 確認匯入的是最新的模型：產生的 `X-CUBE-AI/App/<network name>_generate_report.txt` 裡的 `model_hash`，應等於模型檔的 MD5。訓練 notebook 的最後一步會印出 MD5（也寫在 `results/summary.txt`）；也可以自己算：

   ```
   macOS    md5 -q models/gesture_4class_int8.tflite
   Windows  certutil -hashfile models\gesture_4class_int8.tflite MD5
   ```

   重新訓練之後，要重新匯入模型並重新產生程式碼，兩個值一致才算更新成功。輸入的 scale 不適合拿來核對：資料正規化後常常剛好落在 ±1，scale 換了資料也可能不變。

6. notebook 最後印出的 int8 輸入／輸出 scale 與 zero point，應該和 X-CUBE-AI Analyze 報告的值相同。

---

## 7. 檢查清單

**M1 串流與資料採集**

- [ ] `python tools/check_stream.py`：感測資料行約 100 Hz、靜置時加速度約 1000 mg、沒有 `[!!]`
- [ ] （選用）`python tools/mpu6050_viewer.py`：轉動板子，3D 板子跟著轉
- [ ] `python tools/mpu6050_collect.py`：每類至少 100 筆；每個 CSV 是 204 行（3 行註解 + 1 行欄位名 + 200 行資料）

**M2 訓練與量化**

- [ ] 訓練 notebook（`notebooks/train_gesture_4class.ipynb`）跑完：5-fold 的 float 與 int8 準確率、量化損失、混淆矩陣（`results/summary.txt`）
- [ ] `models/gesture_4class_int8.tflite` 約 10 KB

**M3 部署與展示**

- [ ] 開機訊息顯示感測器與模型初始化成功
- [ ] `python tools/check_stream.py`：推論行約 4 Hz、機率加總約 100、`pred` 是機率最大的類別
- [ ] `python tools/mpu6050_live.py`：做三種手勢都出現對應的事件、LD2 亮；靜置不誤觸發
