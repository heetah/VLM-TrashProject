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

## GPU 候選環境

RTX 5090 是 Blackwell。PyTorch 2.7 開始支援 Blackwell／CUDA 12.8；
選相容驅動與官方 wheel，不只依 `nvidia-smi` 的 CUDA 顯示值判斷。
以下是固定版本的候選組合，通過 doctor 與真實模型 smoke 後才是已驗證環境：

```bash
python -m pip install torch==2.9.1 torchvision==0.24.1 --index-url https://download.pytorch.org/whl/cu128
python -m pip install -e '.[inference,media,download]'
python -m pip check
vlm-trash doctor
```

doctor 檢查 CUDA、GPU architecture、compiled arches，並執行小型 CUDA kernel。
正式實驗另存 `pip freeze` 與驅動版本；目前固定直接依賴，尚非完整 GPU transitive lockfile。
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

本版本未下載大模型，也未完成真實 GPU 推論；已驗證範圍見 [驗證紀錄](VALIDATION.md)。
