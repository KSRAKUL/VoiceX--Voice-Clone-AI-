"""Download the OpenVoice V2 voice model (131 MB, MIT license) into `checkpoints/`.

Usage: python scripts/download_models.py
Safe to run again: a complete download is kept.
"""

import hashlib
import sys
import urllib.request
from pathlib import Path

URL = "https://huggingface.co/myshell-ai/OpenVoiceV2/resolve/main/converter/checkpoint.pth"
SHA256 = "9652c27e92b6b2a91632590ac9962ef7ae2b712e5c5b7f4c34ec55ee2b37ab9e"
TARGET = Path(__file__).resolve().parent.parent / "checkpoints" / "openvoice" / "converter_v2.pth"


def is_valid(path: Path) -> bool:
    if not path.exists():
        return False
    with path.open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest() == SHA256


def show_progress(blocks: int, block_size: int, total: int) -> None:
    done = min(blocks * block_size, total)
    print(f"\r  {done / 1e6:.0f} / {total / 1e6:.0f} MB", end="", flush=True)


def main() -> int:
    if is_valid(TARGET):
        print(f"Voice model is ready: {TARGET}")
        return 0

    print("Downloading the voice model...")
    TARGET.parent.mkdir(parents=True, exist_ok=True)
    partial = TARGET.with_suffix(".part")
    try:
        urllib.request.urlretrieve(URL, partial, show_progress)
    except OSError as error:
        print(f"\nDownload failed: {error}", file=sys.stderr)
        return 1
    print()
    if not is_valid(partial):
        partial.unlink()
        print("The download was corrupted. Please try again.", file=sys.stderr)
        return 1
    partial.replace(TARGET)
    print(f"Voice model is ready: {TARGET}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
