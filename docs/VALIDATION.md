# Foundation 驗證紀錄

日期：2026-12-02；branch：`feature/phase-01-foundation`。

## 本機已驗證

- Python 3.11.16 獨立 `.venv`，CPU 測試不依賴 Torch 或模型權重。
- 32 個 pytest 測試：資料契約、拒絕虛構證據／車牌、PR 來源、管理員保護設定、
  真正的合成 MP4 編解碼、variable frame interval PTS、hash 修改偵測、輸出覆寫拒絕。
- Ruff lint 與 format 檢查。
- wheel／sdist 建置、CLI doctor、下載計畫預覽、pip check。
- YAML 結構讀取；GitHub Actions 真正執行結果另見 foundation PR。
- 官方模型 repository 存在，4B／8B revision 已由 Hub metadata 查證。
- 實際 Qwen3-VL processor smoke：Transformers 4.57.6、固定 4B revision，兩張
  640×480 合成圖，pixel budget 262144，產生 input_ids `[1,498]`、
  image_grid_thw `[[1,26,36],[1,26,36]]`、pixel_values `[1872,1536]`。
  只下載 processor/tokenizer metadata，沒有模型權重。
- GPU 小型運算成功：RTX 5090，既有 Torch `2.13.0+cu130`，四個 CUDA ones 加總為 4。
  此 probe 使用 `/tmp` 的拋棄式環境，唯讀沿用原環境 Torch；沒有修改原 `rtdetr`。
  這不等於 SETUP.md 的候選 Torch 2.9.1 組合或完整 VLM 已驗證。
- 主機 GPU inventory：RTX 5090，32,607 MiB 總顯存；可用量會隨其他工作改變。

## 遠端執行情況

2026-12-03：已改用登入的 GitHub CLI，成功推送功能分支並建立
[foundation PR #1](https://github.com/heetah/VLM-TrashProject/pull/1)。
main 與 develop/Phase-01 均已透過 administration API 套用並讀回 bootstrap 保護：
要求 PR、quality / bootstrap-policy、分支 up-to-date、conversation resolution，
包含管理員，禁止 force push 與刪除。遠端 CI／合併與最終 enforced 階段以 PR 紀錄為準。
完成導入後可執行 `python scripts/configure_github.py --stage enforced --verify` 讀回驗證。

本 repository 使用 SHA-256 Git object format（64 字元 commit ID）。固定的 checkout v4
無法將該 ID 當 commit 抓取，已改成明確 ref，再核對 checkout HEAD 與事件 commit ID。
runner 的 git init 亦透過 `GIT_DEFAULT_HASH=sha256` 對齊，避免 SHA-1／SHA-256 fetch 不相容。
可信政策仍只抓取受保護 base，若 base 在排程期間移動則檢查失敗，需重新執行事件。

## 尚未完成的驗證

- 未下載模型權重；沒有宣稱 GPU 推論、模型正確率、延遲或記憶體預算已驗證。
- `infer` 已依官方 Transformers API 建立，尚須完整 GPU smoke。
- analysis/sidecar 自動匯入、native video、人物車輛定位／歸因與 production 串接未實作。
- 人工標註品質、camera/video holdout 與 baseline dirty working tree 的重現性待建立。
- bootstrap 保護已實際套用；最終 branch-policy 仍需依 GOVERNANCE.md 的首次導入順序啟用。
- main 的可信來源政策必須透過 develop → main PR 導入，不能直接推送。

## 已知限制

- 第一版均勻時間目標抽幀會漏掉短暫動作；16 幀與 pixel budget 是待驗證的工程設定。
- 本地套件測試不會執行大模型。有效 JSON／合法引用不代表事件判斷正確。
- CUDA OOM／模型載入錯誤目前由 CLI traceback 與非零 exit 表示，尚未有批次失敗台帳；
  批次 runner 實作前，請保存 stderr，不能把失敗案例排除於評估分母。
- GPU 套件只固定候選直接版本，尚未產生完整環境 lockfile。
- 原始影片與輸出含個案證據，放在 Git ignored 的本機目錄。
