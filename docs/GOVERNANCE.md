# 分支、PR 與 CI

## 日常流程

```bash
git fetch origin
git switch develop/Phase-01
git pull --ff-only origin develop/Phase-01
git switch -c feature/your-feature
# 修改與測試
git add <changed-files>
git commit -m 'feat: describe the behavior'
git push -u origin feature/your-feature
gh pr create --base develop/Phase-01 --head feature/your-feature --fill
```

允許 `feature/`、`fix/`、`chores/`、`docs/`、`test/`、`refactor/`、`perf/`，
後接小寫英數與連字號。Commit 採 Conventional Commits（維護可用 `chore:`）。
topic PR 經 CI 後合併 develop。發布只允許同 repository 的 develop → main PR，
使用 merge commit 保留長期分支共同祖先。兩個整合分支禁止直接 push／force push／刪除。

## CI

- `quality`：Python 3.11、Ruff lint/format、CPU pytest、build、CLI smoke。
- `bootstrap-policy`：PR 分支路徑檢查，用於新 repo 的首次導入。
- `branch-policy`：`pull_request_target` 只 checkout base SHA 的可信政策，
  檢查 head/base 名稱及 repository；絕不執行 PR head、安裝依賴或使用 secrets。
- 固定 action commit、唯讀 token、timeout；一般 PR 不用 GPU／模型／個案資料。
- GitHub branch protection 必須要求 checks，包含管理員；workflow 檔案本身不會禁止直接 push。

預設 approving reviews 為 0，仍要求 PR 與 checks，支援單一維護者。
有第二位 reviewer 後可設成 1。CODEOWNERS 提供歸屬提示，本身不強制 review。

## 首次啟用順序

空白 main/develop 沒有 trusted workflow，不能要求不存在的 check 再用 admin bypass 解鎖。

1. foundation topic 提交 PR → develop，確認真實 head/base 與 CPU CI。
2. 兩分支套用 `--stage bootstrap`，要求 `quality` + `bootstrap-policy`。
   此時政策來自 PR code，**尚非最終可信來源限制**，首次 PR 必須人工核對來源。
3. 經 PR 合併 foundation 到 develop，再將 develop 升級 `--stage enforced`。
4. 首次 main 發布由 develop 開 PR，通過 checks 與來源核對後以 merge commit 合併。
5. main 有可信政策檔後，升級 main 為 `--stage enforced`。之後來源政策來自 protected base，
   PR 不能藉修改自己的腳本繞過來源檢查。

尚未發布 main 時可先維持 bootstrap 保護，須明列最終 gate 尚未完成。
管理者仍可在 GitHub 設定撤銷保護，規則不能防止管理者改規則本身。

## 管理命令

本次 GitHub 外掛支援 commit／branch／PR／merge，但未提供 branch protection 設定工具。
管理腳本需要 `gh` CLI 登入與 repository administration 權限。
Token 不進 repo 或聊天，使用 `gh auth login` 或受控環境變數。

```bash
python scripts/configure_github.py --stage bootstrap  # 只預覽
python scripts/configure_github.py --stage bootstrap --apply
python scripts/configure_github.py --branch develop/Phase-01 --stage enforced --apply
python scripts/configure_github.py --branch main --stage enforced --apply
python scripts/configure_github.py --stage enforced --verify
```

腳本讀回驗證 required checks（綁 GitHub Actions app 15368）、up-to-date、PR、
conversation resolution、admin enforcement、禁止 force push 與刪除。
若日後手動增加更嚴格規則，重跑 apply 前先比較，避免覆寫額外要求。
測試 feature → main、fork 同名 develop → main、無效命名 → develop 必須失敗。
用管理 API 讀回驗證直接 push 限制，不透過真的改 main 測試。

來源：[Protected branches](https://docs.github.com/en/repositories/configuring-branches-and-merges-in-your-repository/managing-protected-branches/about-protected-branches)、
[Protection API](https://docs.github.com/en/rest/branches/branch-protection)、
[pull_request_target](https://docs.github.com/en/actions/reference/workflows-and-actions/events-that-trigger-workflows#pull_request_target)。

## 已啟用狀態（2026-12-03）

foundation 已經 PR #1 → develop、PR #2 → main。兩分支均已升級 enforced，
管理 API 讀回驗證成功。往後直接使用日常 topic → develop → main PR 流程，
無須重做 bootstrap 或降低保護。Git 更新採 fast-forward only、fetch 自動 prune，
預設 push 只推目前同名分支。

GitHub 自 2026-12-02 對受影響公開 repo 預設封鎖 pull_request_target。
已設定 active Actions event policy，只對 `.github/workflows/pr-policy.yml` 允許此事件；
沒有放行其他 workflow。管理腳本 enforced apply／verify 會建立或讀回驗證此限定政策，
若同名政策內容不同則拒絕覆寫，要求先檢查。
參考：[官方事件政策說明](https://docs.github.com/en/actions/reference/security/securely-using-pull_request_target)。

每次 main 發布產生 merge commit 後，下次發布前須在新的 chores topic branch
合併 origin/main，透過 topic → develop PR 同步共同歷史，再發布 develop → main。
這能滿足 strict up-to-date 檢查，且不需要直接更新 develop、force push 或略過保護。
