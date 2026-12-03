# 環境、下載與使用

## 獨立開發環境

建議 Python 3.11，與現有 `rtdetr` 分開，不在原環境升級 Torch／Transformers。

```bash
conda create -n vlm-phase01 python=3.11 -y
conda activate vlm-phase01
python -m pip install -e '.[dev,media,download]'
vlm-trash doctor
pytest -q
```

本次開發測試使用 repository `.venv`（Python 3.11），沒有修改 `rtdetr`。
GPU 環境另外使用 `.venv-gpu`，不與 CPU CI 的 `.venv` 共用套件。

```bash
# 使用 Python 3.11 建立；請先確認 python --version
python -m venv .venv-gpu
source .venv-gpu/bin/activate
```

## GPU 已驗證環境

RTX 5090 是 Blackwell。PyTorch 2.7 開始支援 Blackwell／CUDA 12.8；
選相容驅動與官方 wheel，不只依 `nvidia-smi` 的 CUDA 顯示值判斷。
以下組合已於 2026-12-03 在 RTX 5090 通過 doctor 與完整 4B 合成 smoke：

```bash
python -m pip install torch==2.9.1 torchvision==0.24.1 --index-url https://download.pytorch.org/whl/cu128
python -m pip install -e '.[inference,media,download]'
python -m pip check
vlm-trash doctor
```

doctor 檢查 CUDA、GPU architecture、compiled arches，並執行小型 CUDA kernel。
正式實驗另存 `pip freeze` 與驅動版本；完整套件版本快照見
`requirements/gpu-linux-py311-cu128.txt`，只適用 Linux x86_64／Python 3.11／CUDA 12.8，
不是跨平台或含全部 wheel hash 的 lockfile。重建可使用：

```bash
python -m pip install -r requirements/gpu-linux-py311-cu128.txt
python -m pip install --no-deps -e .
python -m pip check
```

本機 `.venv-gpu` 的 torch／torchgen／functorch／transformers／pip 套件目錄連至
`~/.local/share/vlm-trashproject/gpu-python` 的 SSD 儲存，CUDA 大型函式庫保留在獨立環境。
此配置避免 NAS 上大量套件小檔案的安裝延遲，不會使用或修改原 `rtdetr` 的 Torch。
搬移至其他主機時請依版本快照重建環境，不要直接複製這些指向主機 SSD 的 symlink。
第一版使用 SDPA／BF16；FlashAttention、量化與 vLLM 待正確性 baseline 後再測。

來源：[PyTorch Blackwell](https://pytorch.org/blog/pytorch-2-7/)、
[版本安裝表](https://pytorch.org/get-started/previous-versions/)、
[Qwen3-VL Transformers 文件](https://huggingface.co/docs/transformers/model_doc/qwen3_vl)。

## 固定版本下載

```bash
vlm-trash download --model qwen3-vl-4b  # 預覽
vlm-trash download --model qwen3-vl-4b --cache-dir ./models/hub --execute
# 後續比較組
vlm-trash download --model qwen3-vl-8b --cache-dir ./models/hub --execute
```

使用 `snapshot_download` 固定 commit revision，只取模型／processor 必要格式。
不下載模型 Python code，不啟用 `trust_remote_code`。Hub cache 可供續傳與重用。
推論 `local_files_only=True` 不會自動下載，須使用相同 cache-dir。權重不進 Git。

官方 CLI 等價下載：

```bash
hf download Qwen/Qwen3-VL-4B-Instruct --revision ebb281ec70b05090aa6165b016eac8ec08e71b17 --cache-dir ./models/hub
```

來源：[Hugging Face 下載與 revision](https://huggingface.co/docs/huggingface_hub/guides/download)。

## 建立證據包與推論

替換下列範例為實際原始影片；start/end 為相對影片起點的秒數。

```bash
vlm-trash prepare --video /absolute/path/to/original.mp4 \
  --case-id case-001 --start 10 --end 16 --frames 16 \
  --output data/packets/case-001
vlm-trash validate data/packets/case-001/packet.json
vlm-trash infer data/packets/case-001/packet.json \
  --model qwen3-vl-4b --cache-dir ./models/hub \
  --max-pixels 262144 --max-new-tokens 512 \
  --output outputs/case-001-qwen4b.json
```

抽幀保存實際 decoded PTS、PNG、hash 與 manifest。低幀率可能少於要求張數；
不足兩張會報錯。第一版從頭解碼至區間結束，尚無長影片 seek 優化。
不要用 annotated MP4 做原圖 baseline，避免模型標註洩漏進輸入。

OOM 時降低影格數或 pixel budget，並記錄為不同實驗，不悄悄切 CPU 或刪掉失敗案例。
輸出保存 raw answer、驗證狀態、revision、prompt、hash、套件版本、時間與顯存。
既有輸出拒絕覆寫。無效 JSON／引用會保存 raw output 並 exit 2。
`valid` 只代表格式與引用合法，語意仍需人工驗證。

4B 固定版本的 12 個檔案已下載完成，兩個權重分檔 SHA-256 與 713 個張量索引驗證通過。
下載報告保存在本機 `outputs/qwen4b-download-verification.json`，不提交到 Git。

8B（`0c351dd…`）於 2026-12-03 下載：14 個檔案大小與 Hub 一致，四個權重分檔共 17.53 GB 的
SHA-256 與 Hub LFS 值相符，索引 750 個張量；報告在本機 `outputs/qwen8b-download-verification.json`。
系統碟空間不足時，把 Hugging Face 暫存與 Xet cache 指到 NAS，避免下載寫爆根目錄：

```bash
HF_HOME=$PWD/models/.hf-home HF_XET_CACHE=$PWD/models/.hf-home/xet \
  vlm-trash download --model qwen3-vl-8b --cache-dir models/hub --execute
```

8B 推論峰值 allocated 約 17.6 GiB（16×262,144 px）至 21.3 GiB（16×1,048,576 px）；
首次從 NAS 冷讀載入約 20 分鐘，page cache 熱時約 4 分鐘。

## 可重跑的合成 GPU smoke

```bash
# CPU-only：建立合成影片、兩張有 PTS 的影格與 manifest，不載入模型
.venv/bin/python scripts/gpu_smoke.py --output outputs/smoke-preparation --prepare-only

# GPU：須先安裝上述推論環境。每次使用新目錄，保留失敗日誌。
.venv-gpu/bin/python scripts/gpu_smoke.py \
  --cache-dir models/hub --output outputs/smoke-qwen4b-001
```

smoke 使用兩張影格、每張 65,536 像素預算、最多 512 個生成 tokens。
這些是小型啟動測試的工程設定，不是正式研究的最佳參數。
全程離線讀取固定模型，保存 `manifest.json`、`result.json`、`execution.json` 與 stdout/stderr。
manifest 引用先前權重驗證報告，不會每次重新讀取 8.88 GB 來計算雜湊。
`smoke_pass` 代表模型完成推論且回覆通過契約；合成圖不代表真實監視器辨識能力。
已驗證範圍見 [驗證紀錄](VALIDATION.md)。
完整首次實測結果與時間／顯存的解讀見 [GPU smoke 紀錄](GPU_SMOKE.md)。
