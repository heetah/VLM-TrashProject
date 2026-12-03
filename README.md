# VLM-TrashProject

固定監視器環保事件的 VLM 研究專案。Phase-01 先建立可重現的離線事件複核，
對照既有 `trashProject`，量測 VLM 能否提供額外的可見證據。

目前提供：依影片 PTS 抽幀、證據 SHA256、嚴格資料契約、固定模型版本下載、
本機 Qwen3-VL 多圖推論入口、原始回答保存、CPU CI 與 GitHub 分支管理腳本。
4B 完整 GPU 合成 smoke 已通過，實測與限制見 [GPU smoke 紀錄](docs/GPU_SMOKE.md)。
58 支人工複核正例評估：4B 盲測 recall 約 10%；8B + prompt v2 盲測 32.8%、
oracle ROI 55.2%，衍生負例的誤報待人工判定。見 [Reviewed-58 評估](docs/EVAL_REVIEWED58.md)。
尚未完成：人工複核負例與 precision、ROI／事件中心取樣、native-video adapter、
候選人物的視覺定位與歸因、production 串接。

閱讀順序：

1. [研究與導入方案](docs/PHASE_01_RESEARCH.md)：模型、演算法、實驗與資料切分。
2. [安裝、下載與使用](docs/SETUP.md)：獨立環境、顯存檢查與執行命令。
3. [版本控制與 CI](docs/GOVERNANCE.md)：分支、PR、保護規則與首次啟用流程。
4. [驗證紀錄](docs/VALIDATION.md)：已驗證範圍與待完成項目。
5. [Reviewed-58 評估](docs/EVAL_REVIEWED58.md)：真實案例準確率、成本與限制。

```text
src/vlm_trash/       # contracts、evidence、models、inference、CLI
tests/              # CPU contract / media / branch-policy tests
scripts/            # PR policy / GitHub protection administration
.github/workflows/  # CPU CI + trusted PR source gate
docs/               # 研究方案、環境與開發流程
data/, models/, outputs/  # 本機產物，Git ignored
```

開發環境快速開始（Python 3.11）：

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -e '.[dev,media,download]'
ruff check .
ruff format --check .
pytest -q
python -m build
vlm-trash doctor
vlm-trash download  # 只顯示下載計畫
```

分支路徑：`feature/*`／`fix/*`／`chores/*` 等 → PR → `develop/Phase-01`
→ PR → `main`。禁止直接提交或 push 到兩個整合分支。
workflow 檔案存在不代表 GitHub 已強制保護，必須讀回遠端設定驗證。
