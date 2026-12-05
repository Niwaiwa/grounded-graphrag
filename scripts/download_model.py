"""固定リビジョンの GGUF を取得し、大きさと sha256 を確認する。"""

import hashlib
import os
from pathlib import Path

from huggingface_hub import hf_hub_download

ROOT = Path(__file__).resolve().parents[1]
REPO = "Qwen/Qwen2.5-1.5B-Instruct-GGUF"
FILE = "qwen2.5-1.5b-instruct-q4_k_m.gguf"
REVISION = "91cad51170dc346986eccefdc2dd33a9da36ead9"
SHA256 = "6a1a2eb6d15622bf3c96857206351ba97e1af16c30d7a74ee38970e434e9407e"
SIZE = 1117320736
DEST = Path(os.environ.get("GROUNDED_MODEL", ROOT / "models" / FILE))


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def matches(path: Path) -> bool:
    return path.is_file() and path.stat().st_size == SIZE and _sha256(path) == SHA256


def main() -> None:
    DEST.parent.mkdir(parents=True, exist_ok=True)
    if not matches(DEST):
        if DEST.exists():
            DEST.unlink()
        saved = Path(
            hf_hub_download(
                repo_id=REPO,
                filename=FILE,
                revision=REVISION,
                local_dir=DEST.parent,
            )
        )
        if saved.resolve() != DEST.resolve():
            saved.replace(DEST)
    if not matches(DEST):
        raise SystemExit(f"モデルが一致しません: size={DEST.stat().st_size} sha256={_sha256(DEST)}")
    print(f"確認しました: {DEST} revision={REVISION}")


if __name__ == "__main__":
    main()
