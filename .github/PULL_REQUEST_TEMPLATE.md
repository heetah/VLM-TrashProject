## 問題與變更

描述具體問題、修改後行為與研究假設。

## 驗證

- [ ] `ruff check .`、`ruff format --check .`、`pytest -q`、`python -m build`
- [ ] 若執行模型：附 model revision、設定、資料切分、run manifest 與限制
- [ ] 沒有把模型 confidence 或未審核結果當 accuracy
- [ ] 沒有提交影片、權重、token 或個案個資

## 分支路徑

- 功能／修正：topic branch → `develop/Phase-01`
- 發布：同一 repository 的 `develop/Phase-01` → `main`；使用 merge commit

## 尚未驗證

明列 GPU、真實影片或 GitHub 設定等未完成項目。
