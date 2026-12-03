"""Reviewed model identities. Weight download is always explicit."""

MODELS = {
    "qwen3-vl-4b": {
        "repo_id": "Qwen/Qwen3-VL-4B-Instruct",
        "revision": "ebb281ec70b05090aa6165b016eac8ec08e71b17",
    },
    "qwen3-vl-8b": {
        "repo_id": "Qwen/Qwen3-VL-8B-Instruct",
        "revision": "0c351dd01ed87e9c1b53cbc748cba10e6187ff3b",
    },
}


def download_model(key: str, cache_dir: str | None = None) -> str:
    from huggingface_hub import snapshot_download

    return snapshot_download(
        **MODELS[key],
        cache_dir=cache_dir,
        allow_patterns=["*.json", "*.safetensors", "*.txt", "*.jinja", "*.model", "LICENSE*"],
    )
