"""Qwen2.5-1.5B-Instruct の Q4_K_M を Hugging Face から取得する。"""

import os
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
REPO = os.environ.get("GROUNDED_MODEL_REPO", "Qwen/Qwen2.5-1.5B-Instruct-GGUF")
FILE = os.environ.get("GROUNDED_MODEL_FILE", "qwen2.5-1.5b-instruct-q4_k_m.gguf")
DEST = Path(os.environ.get("GROUNDED_MODEL", ROOT / "models" / FILE))


def main() -> None:
    DEST.parent.mkdir(parents=True, exist_ok=True)
    if DEST.is_file() and DEST.stat().st_size > 0:
        print(f"既にあります: {DEST}")
        return
    url = f"https://huggingface.co/{REPO}/resolve/main/{FILE}"
    print(f"取得します: {url}")
    tmp = DEST.with_suffix(DEST.suffix + ".part")
    request = urllib.request.Request(url, headers={"User-Agent": "grounded-graphrag"})
    with urllib.request.urlopen(request) as response, tmp.open("wb") as handle:
        total = int(response.headers.get("Content-Length") or 0)
        done = 0
        while True:
            chunk = response.read(1024 * 256)
            if not chunk:
                break
            handle.write(chunk)
            done += len(chunk)
            if total and done // (1024 * 1024) != (done - len(chunk)) // (1024 * 1024):
                print(f"{done / 1e6:.0f} / {total / 1e6:.0f} MB", flush=True)
    tmp.replace(DEST)
    print(f"保存しました: {DEST}")


if __name__ == "__main__":
    main()
