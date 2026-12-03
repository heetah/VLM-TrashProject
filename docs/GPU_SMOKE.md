# Qwen3-VL 4B 首次 GPU smoke

日期：2026-12-03；來源分支 `feature/qwen-gpu-smoke`；[PR #6](https://github.com/heetah/VLM-TrashProject/pull/6)。

## 實測結果

| 項目 | 結果 |
|---|---|
| 模型 | Qwen/Qwen3-VL-4B-Instruct |
| revision | `ebb281ec70b05090aa6165b016eac8ec08e71b17` |
| 環境 | Python 3.11.16、Torch 2.9.1+cu128、torchvision 0.24.1+cu128 |
| 推論套件 | Transformers 4.57.6、Accelerate 1.12.0、Pydantic 2.12.5 |
| GPU／驅動 | RTX 5090，595.91.07；CUDA build 12.8，sm_120 |
| 輸入 | 320×240 合成影片，取兩張原始 PTS 影格；沒有真實監視器資料或人工標註 |
| 每張像素預算 | 65,536；實際 image_grid_thw 為兩個 `[1,12,18]` |
| 生成 | BF16／SDPA／greedy，max_new_tokens 512 |
| tokens | 497 input tokens、70 generated tokens |
| 狀態 | return code 0、smoke_pass、valid JSON 與合法影格引用 |
| 模型回覆 | absent，引用 f000／f001；仍為 review_required |
| 生成階段 host elapsed | 3.4067 秒，包含此次 prefill 與 decode，前後 CUDA synchronize |
| PyTorch peak allocated | 9,003,891,200 bytes，約 8.39 GiB |
| 載入／前處理／生成計時欄位 | 527.30 秒 |
| runner 子程序總 wall time | 571.48 秒，另包含 Python／套件啟動等成本 |

這是單次合成啟動測試，不是準確率、正式速度基準或即時處理保證。
峰值 allocated 是本程序 PyTorch tensor 配置，**不是**整張 GPU 使用量、reserved memory
或正式影片的需求上限；影格、解析度、prompt 與生成長度都會改變需求。

checkpoint 日誌顯示兩個 NAS 權重分檔載入約 522.6 秒。這次主要等待在讀取／載入階段，
不能把子程序總時間當成 GPU 生成耗時。尚未比較 SSD／NAS 或多次 warm run。
程序結束後，nvidia-smi used memory 回到測試前的 6,611 MiB；該值含其他既有程序。

generation_config 中 sampling flags 的警告保留在 stderr。實際呼叫 do_sample=False，
沒有因該警告改變 greedy 設定，也沒有自動修復或美化模型回覆。

## 保存的證據

本機 `outputs/gpu-smoke-20261203/`（Git ignored）包含：

- `doctor.json`、`pip-check.log`、`environment-freeze.txt` 與安裝日誌。
- `run-001/manifest.json`：命令、來源 commit、工作目錄狀態、模型 hash 報告、
  套件、driver、合成資料來源、source/frame hash、offline overrides。
- `run-001/packet/`：影格與實際時間戳；`synthetic.mp4`：原始合成影片。
- `run-001/result.json`：raw output、prompt、模型 revision、hash、生成與顯存紀錄。
- `run-001/execution.json`、`stdout.log`、`stderr.log`：過程成功／失敗依據。

執行程式來源 commit 為 `811d9c4c3ab0b6efe9e13ace535b212cf4b46363e91ac1401a3d1ac8c0b3c26f`。
result 的 git_dirty=true 是因套件版本快照當時尚未提交；此快照不參與推論。
manifest 同時保存 runner hash，result 保存 inference.py hash；沒有在該次生成期間改動推論程式。
權重使用先前已比對官方 SHA-256 的下載報告，沒有為每次 smoke 重複雜湊 8.88 GB。

## 重跑

```bash
source .venv-gpu/bin/activate
vlm-trash doctor
python scripts/gpu_smoke.py --cache-dir models/hub --output outputs/smoke-qwen4b-next
```

每次必須使用新目錄，失敗結果也保留。完整推論不放入一般 CPU CI。
CPU CI 僅檢查 prepare-only 不需要模型／GPU、原始證據 hash、拒絕覆寫與資料契約。

下一階段需指定原始監視器片段與人工審核資料，才能評估是否看清小物體、是否漏掉離手瞬間，
以及事件／人車歸因品質。此合成測試沒有提供上述能力的準確率證據。
