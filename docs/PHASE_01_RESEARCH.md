# Phase-01：VLM 導入方案

研究日期：2026-12-02。這是針對現有專案與單張 RTX 5090 的起始方案，並非最新模型排名。

## 決策與現有介面

先做 **原始影片片段的離線事件複核**。VLM 回答是否有可見的垃圾釋放／落地證據，
輸出 present / absent / uncertain 與影格引用。先固定輸入、模型和輸出契約，
再評估是否增加辨識能力。第一版保留原系統的事件確認、人物歸因與 OCR 職責。

已讀取的 baseline live code：

- `scripts/main.py` / `pipeline/detect.py`：actor gate、Pose/STGCN、四通道 RT-DETR。
- `pipeline/litter_tracker.py`：垃圾確認與反追蹤串接。
- `pipeline/backtrack/resolver.py`：Kalman/RTS、反向軌跡、成本與 min-cost flow。
- `pipeline/events.py`：analysis schema 2.1.0；事件時間可能是模型推定，非人工真值。
- `pipeline/backtrack/sidecar.py`：候選、軌跡與成本的研究紀錄。
- `UI/backend/runner.py`：單 worker 推論，SQLite 另存人工複核。

baseline HEAD 是 `f39cf73f4e31498ac25f739ea9735fd22ecaf874`，但有大量未提交變更。
HEAD **不足以重現目前 production**。正式比較前須記錄乾淨 commit 或原始檔 hash manifest，
保存生效設定與權重 hash。不要把 `.env` 或個案資料提交到公開 repository。

## 模型選擇與硬體

| 選項 | 角色 | 理由與限制 |
|---|---|---|
| Qwen3-VL-4B-Instruct | 起始 baseline | 官方 Transformers 支援；先減少顯存壓力、驗證資料流程 |
| Qwen3-VL-8B-Instruct | 品質比較組 | 同家族便於控制輸入與 prompt；是否更準必須實測 |
| InternVL3.5-8B-Instruct | 後續跨架構比較 | 官方提供圖像／影片用法；需另一個 adapter 與版本驗證 |
| 遠端託管 VLM API | 可選比較 | 涉及費用、模型版本與影片外傳，不作預設路徑 |

選 Instruct 是為了先控制生成長度與結構化輸出，不代表它在本任務優於 reasoning model。
4B BF16 權重粗估約 8 GB、8B 約 16 GB（十進位，參數數量 × 2 bytes），
**不等於總顯存需求**；還有 encoder、KV cache、影格數、解析度與 CUDA 工作區。
本機讀取當下總顯存 32,607 MiB，可用約 25,501 MiB。先與原 CV pipeline 分時執行。

模型 revision 已由官方 Hub API 查得並固定在 `src/vlm_trash/models.py`：

- 4B：`ebb281ec70b05090aa6165b016eac8ec08e71b17`
- 8B：`0c351dd01ed87e9c1b53cbc748cba10e6187ff3b`

來源：[Qwen3-VL 官方 repo](https://github.com/QwenLM/Qwen3-VL)、
[4B 模型卡](https://huggingface.co/Qwen/Qwen3-VL-4B-Instruct)、
[8B 模型卡](https://huggingface.co/Qwen/Qwen3-VL-8B-Instruct)、
[技術報告](https://arxiv.org/abs/2511.21631)、
[InternVL 模型卡](https://huggingface.co/OpenGVLab/InternVL3_5-8B-Instruct)。

## 要搭配哪些演算法

| 機制 | 階段 | 責任 |
|---|---|---|
| PTS 時間抽幀 | 第一版已實作 | variable-FPS 不用 frame/FPS 猜時間；保存實際時間 |
| 事件中心密集抽幀 | 待實驗 | 在可能離手時刻增加取樣；和相同 frame budget 的均勻抽幀比較 |
| 人車／物件追蹤 | 歸因階段必要 | 沿用既有候選 ID；VLM 不能只靠文字猜 ID |
| 全景 + 原像素 ROI | 小物體研究候選 | 全景保留關係，crop 保留細節；插值放大不能創造證據 |
| 時序證據整合 | 動作判斷必要 | 區分拿著、丟出、放進桶中、拾起；單張 bbox 不等於事件 |
| JSON schema + 引用驗證 | 第一版已實作 | 拒絕虛構 frame ID、不合法欄位與錯誤格式 |
| 不確定／拒答 | 第一版已實作 | 遮擋、抽幀漏失、物件太小時保留 uncertain |
| Kalman/RTS、min-cost flow | 既有 baseline | 繼續處理軌跡與關係；先不換一套 tracker |
| 光流、分割、homography | 非必需 | 只有失敗分析證明需要才加入 |
| RAG / 向量資料庫 | 第一版不需要 | 檢索無法補回影片沒有拍到的離手瞬間 |
| LoRA / QLoRA | 後續選項 | 先有人工標註與穩定 baseline；微調無法解決取樣漏失 |

第一版是帶時間標記的多圖輸入，**不是原生 video token 路徑**。兩者應獨立比較。
原生 video adapter 要遵循官方 processor 的 timestamps／metadata，避免二次抽幀。

## 參數依據與研究假設

| 設定 | 起點 | 依據／驗證方式 |
|---|---|---|
| 時間目標 | `t_i = start + i × (end-start)/N`，`i=0..N-1` | 單位秒；取第一張 PTS ≥ 目標的影格，保存實際 PTS |
| 影格數 | 16，上限 64 | 工程預算，不是最佳值；比較 8/16/32，其他條件一致 |
| 每張像素預算 | 262,144 | 工程起點；processor 對齊可能改變實際大小，應記錄 grid/token |
| 片段區間 | 使用者明確提供 start/end | 確認時間可能晚於離手，需檢查是否涵蓋前後證據 |
| 生成 | greedy，最多 512 tokens | 控制成本，不保證跨硬體 bitwise deterministic |
| 肯定回答 | 至少一個合法影格引用 | 只驗證結構，不能證明語意正確 |
| 信心融合 | 先不設任意加權門檻 | detector 與 VLM 分數不能直接平均；須開發集校準 |

未來 ROI 必須記錄原圖尺寸、crop box、resize 與 letterbox 轉換。
像素距離不能稱物理距離。不能只因舊預設存在就宣稱具有實證支持。

## 資料流與邊界

```text
原始影片 + analysis.json（候選時間）+ sidecar（可選候選）
  -> 片段／影格／實際 PTS -> evidence packet + SHA256
  -> VLM -> raw output + schema 驗證 + run metadata
  -> 與人工標註比較 / 人工複核
```

CLI 已支援指定原始影片與時間區間；analysis/sidecar 自動匯入尚未實作。
analysis 的 annotated filename 不能當原始影片來源，需要 source manifest 對應。
第一版 actor_id、vehicle_id、plate 固定 null。歸因功能要另有影格上的候選定位、
可對應的 ID、明確 NULL route 與合法候選驗證，才能開始評估。

不把人工答案、baseline 結論或 annotated 框線送入盲測 prompt。
只抽 confirmed events 只能量測條件式複核，不能評估漏判恢復；還要有人工審核的背景負例、
未確認候選與原系統完全沒發現的事件。

## 評估與驗收

建立標註表：case_id、source_video_hash、camera_id、事件區間、類別、可見性、
人物／車輛真值（允許未知）、reviewer、reviewed_at、標註版本。
同影片、相鄰片段與同源裁切不得跨切分；攝影機 holdout 用於跨場景泛化。
開發集調 prompt／抽幀，鎖定測試集只做最終比較。樣本量需盤點後決定。

先比較 A 現有系統、B 4B 均勻抽幀、C 8B 同輸入，再比較 D 密集抽幀與 E 全景+ROI。
不要同時更換模型、取樣、prompt 和候選來源。所有方法使用相同 case identities。

- 事件：precision / recall / F1、誤判／漏判數，另列 uncertain 與 invalid_output 比率。
- 拒答：coverage（確定判斷比例）與確定判斷子集錯誤率一起報告。
- 端到端：保留未檢出的人工事件，區別 candidate-only 與全系統 recall。
- 歸因：後續分開算 actor/vehicle correctness 與 NULL；OCR 不由 VLM 猜測。
- 成本：分開報模型載入、前處理、生成時間、峰值顯存、input tokens。
- 誤差區間：以來源影片／攝影機為單位重抽樣，不把相鄰幀當獨立樣本。
- 分層案例：遮擋、夜間、小物體、畫面抖動、無車行人、投入垃圾桶、拾起垃圾。

production 門檻須依誤判成本與實測決定；現在不宣稱提升百分比。

## 後續 feature 分支

1. `feature/phase-01-foundation`：本次基礎、文件、CI、抽幀與推論入口。
2. `feature/reviewed-case-manifest`：來源、人工標註、切分、baseline provenance。
3. `feature/qwen-gpu-baseline`：固定權重下載、真實案例 GPU smoke／評估。
4. `feature/temporal-roi-ablation`：取樣／ROI 消融。
5. `feature/grounded-attribution`：候選定位、ID 約束與 NULL-aware 歸因。
6. `feature/review-ui-adapter`：研究成熟後規劃人工複核介面整合。

每個分支各自 PR 到 develop；Phase-01 release 才由 develop PR 到 main。
