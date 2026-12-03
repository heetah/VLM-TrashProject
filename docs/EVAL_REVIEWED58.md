# Reviewed-58 首次真實案例評估（Qwen3-VL-4B）

日期：2026-12-03；分支 `feature/reviewed58-eval`。本機輸出 `outputs/eval-reviewed58-full-20261203/`（Git ignored）。

## 結論

在 58 支人工複核的亂丟垃圾正例上，固定 prompt 的 4B 多圖 baseline **幾乎找不到事件**：

| run | 嚴格 recall（有效 present / 58） | 寬鬆診斷 present | 輸出不合契約 |
|---|---|---|---|
| 全片 16 幀，262,144 px/幀 | **6/58 = 10.3%**（95% Wilson 4.8–20.8%） | 8/58 = 13.8% | 52/58 |
| 全片 16 幀，1,048,576 px/幀 | **7/58 = 12.1%**（6.0–22.9%） | 12/58 = 20.7% | 51/58 |
| 離手前片段（衍生負例），262,144 px | 誤報 0/55（0–6.5%） | 0/55 | 55/55 |

- 模型幾乎總是回答 `absent`；誤報率低是因為它很少說 present，不代表有辨識能力。
- 抽幀不是主要瓶頸：57/58 支的 16 張取樣中有一張落在離手 ±1 秒內，但仍然漏判。
- 物件大小影響明顯：litter bbox 對角線 < 40 px 的 18 案，兩種解析度皆 0 命中。
- 命中多為「人把紙箱／垃圾袋放到地上」等大型、明顯的動作；車內丟出小物件幾乎全漏。
- 部分 present 理由不對：引用地上已存在的杯子（case 50、51「靜止、沒有看到離手」），
  或受畫面告示牌文字影響（case 143）。present 引用影格落在離手 ±1 秒內的只有 3/6、4/7。
- **車牌臆測**：prompt 明確禁止，模型仍在 10/58（低解析）與 22/58（高解析）案填入車牌，
  同一車在不同 run 給出不同號碼。契約已全部拒絕；這是不可直接串接 production 的安全證據。

此 baseline 未達可用水準。實驗 2 顯示即使給定正確時間與 ROI，嚴格 recall 仍只有 10–12%；
實驗 3 的 prompt v2 解決了大部分契約違規（車牌臆測歸零），oracle ROI 嚴格 recall 升到 20.7%，
但寬鬆 present 沒有增加，盲測仍是 10.3%。瓶頸是 4B 模型本身的 absent 偏誤，不是取樣、解析度或格式。
實驗 4 換成 8B（同輸入、同 prompt v2）：盲測 recall 升到 32.8%、oracle ROI 55.2%，輸出 100% 合契約；
但衍生負例 present 也升到 9/55、6/30，這 15 個視窗須人工判定後才能得出誤報率。

## 實驗 2：事件中心取樣與原像素 ROI（oracle 上限）

本機輸出 `outputs/eval-reviewed58-event-roi-20261203/`。目的：檢查實驗 1 的漏判是否來自
「取樣不夠密」或「物件太小」。prompt、模型、16 幀與每幀 1,048,576 px 全部不變，一次只改一項。

- `event_full`：標註離手點 ±2 秒，全畫面。**使用標註時間**。
- `event_roi`：同一時間窗，裁切「丟出者 bbox ∪ litter bbox ∪ 離手點」外擴 50%、至少 640 px
  的原像素區域，整窗固定。**使用標註時間與位置**，等同「完美候選產生器」的上限。
  ROI 中位寬 1,111 px；與全畫面相比，litter 的線性解析度約只提高 2 倍。
- `pre_event_*`：離手起點前 0.5 秒結束的同長度 4 秒窗，同一 crop（30 案有足夠前段）。

| run | 嚴格 recall／誤報 | 寬鬆 present | present 引用在離手 ±1 秒 |
|---|---|---|---|
| event_full | 6/58 = 10.3%（4.8–20.8%） | 10/58 | 5/6 |
| event_roi | 7/58 = 12.1%（6.0–22.9%） | 14/58 | 7/7 |
| pre_event_full | 誤報 0/30（0–11.4%） | 2/30 | — |
| pre_event_roi | 誤報 0/30（0–11.4%） | 2/30 | — |

配對比較（同案例）：

- full_clip@1MP vs event_full：嚴格 present 不一致 4 vs 3，**密集取樣沒有幫助**。
- event_full vs event_roi：寬鬆 present 不一致 2 vs 6（exact McNemar p≈0.29），ROI 只有微弱跡象。
- 三個正例條件中曾被嚴格判為 present 的案例共 12 個，但每個條件只有 6–7 個，且彼此重疊少，
  表示命中不穩定，像是在強烈 absent 偏誤周圍的雜訊。
- 有 present 時，引用影格的時間位置變準（5/6、7/7 在離手 ±1 秒內）。
- 車牌臆測更多：event_roi 32/58、event_full 25/58。
- 寬鬆 present 的負例：case 143 兩次皆因告示牌文字；case 145 描述離手前已有人放置物品，
  可能是未標註的較早動作，需要人工確認，不應直接算誤報或正確。

**判讀**：就算給定正確時間與位置，4B baseline 的嚴格 recall 仍在 10–12%。
主要瓶頸不是取樣密度或解析度，而是模型的 absent 偏誤與不遵守輸出契約
（85–90% 的回答是未引用影格的 absent）。下一步應先處理 prompt／輸出約束，或比較更大的模型；
在那之前不建議再投入 ROI 調參。

## 實驗 3：prompt v2（輸出契約與任務說明）

本機輸出 `outputs/eval-reviewed58-v2-20261203/`。v2（`inference.PROMPT_V2`）只改 prompt，
沿用實驗 1、2 已做好且重新驗證 hash、時間窗與 crop 的 201 個 evidence packets；模型、取樣、像素不變。

v2 依實驗 1 的失敗類型**一次寫成**，只在 4 案 smoke 檢查格式後即跑全量，沒有反覆調整：

- 明確說明 absent 也要引用檢視過的影格、observation 不可空白、先寫 observation 再下 verdict。
- 回覆只含 observation／verdict／evidence_frame_ids／uncertainty；不再展示 actor_id、vehicle_id、
  plate 欄位。嚴格契約不變：若回覆仍帶這些值，照樣拒絕。
- 描述此場景的亂丟形式（車門／車窗旁新出現的小物件），並區分「第一幀就已在地上」的物件。
- 告示牌等畫面文字不是事件證據。

**注意**：v2 是看過這 58 案的 v1 結果後寫的，沒有獨立測試集，以下數字偏樂觀。

| run | v1 嚴格 | v2 嚴格 | v1 寬鬆 present | v2 寬鬆 present | v2 有效輸出 |
|---|---|---|---|---|---|
| full_clip@262144 recall | 6/58 | 6/58（10.3%） | 8/58 | 6/58 | 24/58 |
| event_roi@1MP recall | 7/58 | **12/58（20.7%，12.3–32.8%）** | 14/58 | 12/58 | 34/58 |
| pre_release@262144 誤報 | 0/55 | 1/55 | 0/55 | 1/55 | 14/55 |
| pre_event_roi@1MP 誤報 | 0/30 | 1/30 | 2/30 | 1/30 | 19/30 |

- **契約問題大部分解決**：車牌臆測 0、空 observation 0（v1 分別多達 32、32）。
  剩下的違規只有「absent 未引用影格」，在 262,144 px 條件仍多（34/58、41/55）。
- **偵測能力沒有變好**：寬鬆 present 沒有增加（event_roi 14→12、full_clip 8→6）。
  event_roi 嚴格 recall 上升，主要是原本因格式被判無效的 present 變成有效（配對：v2 only 6、v1 only 1），
  不是看見更多事件。
- 盲測 full_clip 仍是 6/58；absent 偏誤完全保留。
- 第一次出現嚴格誤報：case 78 把「拿著塑膠袋走動」判成 present（錯誤）；case 145 同實驗 2，
  描述離手前已有物品落地，需人工確認是否為未標註事件。

**判讀**：prompt 可以讓 4B 守契約，但不能讓它看見大多數亂丟事件。4B 多圖 baseline
在此任務上的能力上限約為：給定正確時間與位置時 recall 約 20%、盲測約 10%。
繼續調 prompt 預期收益很小；下一步應比較 8B（同輸入、同 v2 prompt），或改變任務形式
（例如逐對影格比較地面新物件、先定位再判斷），並建立人工複核的負例與獨立測試集。

## 實驗 4：Qwen3-VL-8B（同輸入、同 prompt v2）

本機輸出 `outputs/eval-reviewed58-8b-v2-20261203/`。只換模型（8B，revision `0c351dd…`，
權重 SHA-256 已驗證），重用同一批 201 個已驗證 packets 與 prompt v2；生成、像素、影格數不變。

| run | 4B v2 | **8B v2** | 配對（4B only／8B only） |
|---|---|---|---|
| full_clip@262144 recall（盲測） | 6/58（10.3%） | **19/58（32.8%，22.1–45.6%）** | 0／13，exact McNemar p=0.0002 |
| event_roi@1MP recall（oracle） | 12/58（20.7%） | **32/58（55.2%，42.5–67.3%）** | 3／23，p=0.0001 |
| pre_release@262144 present | 1/55 | **9/55（16.4%，8.9–28.3%）** | 1／9，p=0.02 |
| pre_event_roi@1MP present | 1/30 | **6/30（20.0%，9.5–37.3%）** | 0／5，p=0.06 |

- 8B 全部 201 個回答都通過嚴格契約，0 違規、0 車牌臆測。
- 偵測能力明顯提升：盲測 recall 3 倍以上；oracle ROI 下 27/32 個 present 引用落在離手 ±1 秒內。
  < 40 px 物件在 ROI 條件命中 9/18（4B 為 2/18），全片條件仍只有 2/18。
- 首次看到 4B 從未命中的「駕駛把手伸出車窗丟下小物件」型案例被正確描述（如 case 7 ROI）。
- **衍生負例的 present 也大幅增加**（9/55、6/30）。15 個視窗人工尚未判定，因此**不能**直接當誤報率：
  - 約 3–4 個違反 prompt 規則：自己描述「物件從 f000 就在同一位置」仍判 present（case 15、66、116、143）。
  - 約 11 個描述在標註離手前有人丟下／地面新出現物件（case 13、17、21、30、50、76、145、167、194）。
    可能是模型幻覺、標註離手時間偏晚，或確實存在未標註的較早事件。
  - 待判清單：本機 `outputs/eval-reviewed58-8b-v2-20261203/fp_review.csv`，含視窗、標註時間、
    引用影格路徑與模型描述，請人工填寫 reviewer_verdict。
- 成本：生成中位數 2.7 s（262,144 px）／3.9 s（1 MP）；峰值 allocated 17.6／21.3 GiB；0 錯誤。

**判讀**：模型規模是目前最大的單一槓桿，8B 盲測 recall 約 33%、oracle ROI 約 55%，
且格式完全可靠。但在人工釐清 15 個衍生負例前，誤報率只能說
介於約 4/85（模型自述物件早已在地上卻判 present，仍待人工確認）與 15/85（17.6%）之間；若多數是真誤報，以 production 的負例比例來看仍不可用。
下一步：(1) 人工判定 `fp_review.csv`，並建立真正人工複核的背景負例；
(2) 在負例乾淨後，再考慮「新物件需在前幾幀不存在」的兩階段檢查、或 8B + ROI 的候選複核流程。

## 方法

- 資料：`data/reviewed_58/cases_58.jsonl`，58 支可用原片各一筆人工複核 litter 事件。
  標註幀號視為原片 0-based 解碼順序；58 支解碼幀數皆與標註專案一致，時間取實際 PTS。
- `full_clip`：整支原片均勻 PTS 取 16 幀，**不使用任何標註時間**（盲測條件）。
- `pre_release`：片頭到「標註離手起點 − 0.5 秒」，至少 1 秒才建立（55/58 案）。
  這是由同一片段衍生的負例，**沒有獨立人工複核該段無其他事件**，只能當誤報率的粗略參考。
- prompt、schema 與 greedy 生成設定沿用 `inference.py`，未針對此資料調整。
- 嚴格指標：只有通過 `parse_review` 的回答才算 present／absent／uncertain；
  invalid_output 與執行錯誤保留在分母。
- 寬鬆診斷：只讀可解析 JSON 的 verdict 欄位，同時統計違規類型。**不是有效複核**，
  用來區分「不守契約」與「看不到事件」。主要違規是 absent 未引用影格（契約要求確定判斷需引用）。
- 時間檢查：取樣影格或引用影格與標註離手時間差 ≤ 1 秒。
- 信賴區間是逐案 Wilson；攝影機分組未知，案例可能相關，區間可能偏窄。

## 執行成本

| run | input tokens | 生成時間中位數／最大 | PyTorch 峰值 allocated |
|---|---|---|---|
| 262,144 px | 3,397–4,425 | 1.09 s／2.96 s | 9.4 GiB |
| 1,048,576 px | 16,221–16,233 | 2.76 s／8.24 s | 12.4 GiB |

171 個視窗 0 個執行錯誤。整體約 37 分鐘，其中大部分是在 NAS 上寫入全解析度 PNG 證據。

### Conv3d 效能問題與修正

第一次 smoke 每個視窗需 57 秒（高解析 235 秒）。分段計時後發現時間幾乎全在視覺編碼器的
`Conv3d` patch embedding：Torch 2.9.1 + cuDNN 9.10 + sm_120 的 bf16 Conv3d 對 15k patches
需約 56 秒，而等價矩陣乘法只需 0.3 ms。因 kernel 等於 stride、無 padding，兩者數學上相同。
`load_model` 現在把它換成同權重的 linear（`config.patch_embed` 有紀錄）：

- fp64 最大差 3e-15；bf16 下 7/9 個 smoke 原始輸出與 Conv3d 版逐字相同，其餘 2 個 verdict 相同。
- 正式評估全程使用 linear 版本；smoke-1（Conv3d）結果只作等價檢查，不併入統計。

## 限制

- 只有正例與衍生負例，**不能**計算 production 意義的 precision；需要人工複核的背景負例。
- 這 58 案曾用於既有系統開發，不是 locked test；尚無攝影機分組切分。
- 單一人工複核者的歷史標註；本次未重新盲標。
- 測了 4B（v1、v2）與 8B（v2）；v2 在同一資料上寫成，偏樂觀；native video、其他架構未測。
- 衍生負例未經人工複核；8B 的 15 個 present 負例視窗待判，誤報率目前未知。
- ROI 與事件中心窗使用人工標註的位置與時間，是上限而非可部署條件。
- `git_dirty=true`：評估時程式碼尚未提交；runner 與 inference hash 保存在每筆結果。

## 重跑

```bash
source .venv-gpu/bin/activate
HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 python scripts/eval_reviewed58.py \
  --output outputs/eval-reviewed58-<new-run>

# 實驗 2：事件中心窗與 ROI
HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 python scripts/eval_reviewed58.py \
  --output outputs/eval-reviewed58-<new-run> \
  --runs event_full@1048576,event_roi@1048576,pre_event_full@1048576,pre_event_roi@1048576

# 實驗 3：prompt v2，重用已驗證的 packets（hash、時間窗、crop 不符即記為 error）
HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 python scripts/eval_reviewed58.py --prompt v2 \
  --output outputs/eval-reviewed58-<new-run> \
  --runs full_clip@262144,pre_release@262144,event_roi@1048576,pre_event_roi@1048576 \
  --packets-from outputs/eval-reviewed58-full-20261203 \
  --packets-from outputs/eval-reviewed58-event-roi-20261203

# 實驗 4：同上，加 --model qwen3-vl-8b
```

輸出：`plan.json`（PTS 與視窗）、`packets/`、`results/<run>/case_*.json`（raw output、
prompt hash、設定、runtime）、`items.jsonl`、`summary.json`、`summary.md`、`manifest.json`。
