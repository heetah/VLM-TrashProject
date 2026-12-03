# Foundation 驗證紀錄

日期：2026-12-02；branch：`feature/phase-01-foundation`。

## 本機已驗證

- Python 3.11.16 獨立 `.venv`，CPU 測試不依賴 Torch 或模型權重。
- 33 個 pytest 測試：資料契約、拒絕虛構證據／車牌、PR 來源、管理員保護設定、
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
- GPU smoke feature 新增 CPU-only 證據包流程測試，目前共 34 個 pytest 測試通過。

## 遠端執行情況

2026-12-03：已使用登入的 GitHub CLI 完成遠端導入：

- [PR #1](https://github.com/heetah/VLM-TrashProject/pull/1)：feature → develop，CI 通過並以 merge commit 合併。
- [PR #2](https://github.com/heetah/VLM-TrashProject/pull/2)：同 repository develop → main，CI 通過並以 merge commit 合併。
- 兩個整合分支皆已套用並讀回 enforced 保護：要求 PR、quality / branch-policy、
  分支 up-to-date、conversation resolution；包含管理員，禁止 force push 與刪除。
- `python scripts/configure_github.py --stage enforced --verify` 已對兩分支驗證成功。
- 可信來源政策取自受保護 base；main 只允許同 repository 的 develop/Phase-01 PR。
- 最後設定紀錄另由 chores topic PR 驗證可信 branch-policy，不直接提交整合分支。
- Actions event policy 僅允許 `.github/workflows/pr-policy.yml` 使用 pull_request_target，
  處理 GitHub 公開 repo 的預設事件封鎖；管理腳本一併檢查該政策。

本 repository 使用 SHA-256 Git object format（64 字元 commit ID）。固定的 checkout v4
無法將該 ID 當 commit 抓取，已改成明確 ref，再核對 checkout HEAD 與事件 commit ID。
runner 的 git init 亦透過 `GIT_DEFAULT_HASH=sha256` 對齊，避免 SHA-1／SHA-256 fetch 不相容。
可信政策仍只抓取受保護 base，若 base 在排程期間移動則檢查失敗，需重新執行事件。

## 尚未完成的驗證

- 4B 權重下載、兩分檔 SHA-256、713 個張量索引與完整 GPU 合成 smoke 已驗證，
  詳見 [GPU smoke](GPU_SMOKE.md)。
- 2026-12-03 已在 58 支人工複核正例上評估 4B baseline，詳見
  [Reviewed-58 評估](EVAL_REVIEWED58.md)。人工複核負例、precision 與 locked test 仍未建立。
- 8B 權重（4 分檔 SHA-256、750 張量索引）已驗證並完成同條件評估；見 SETUP 與評估文件。
- analysis/sidecar 自動匯入、native video、人物車輛定位／歸因與 production 串接未實作。
- 人工標註品質、camera/video holdout 與 baseline dirty working tree 的重現性待建立。

## 已知限制

- 第一版均勻時間目標抽幀會漏掉短暫動作；16 幀與 pixel budget 是待驗證的工程設定。
- 本地套件測試不會執行大模型。有效 JSON／合法引用不代表事件判斷正確。
- 單一 packet CLI 的 CUDA OOM／載入錯誤仍以 traceback 與非零 exit 表示；
  `scripts/eval_reviewed58.py` 會把每個失敗視窗記為 error 並保留在分母。
- Qwen3-VL 視覺 patch embedding 以等價 linear 取代 Conv3d（Torch 2.9.1 sm_120 bf16 Conv3d
  極慢）；bf16 捨入可能使少數輸出與原始實作不同，見評估文件。
- GPU 套件版本快照已提供；尚非跨平台或包含完整 wheel hash 的 lockfile。
- 原始影片與輸出含個案證據，放在 Git ignored 的本機目錄。
