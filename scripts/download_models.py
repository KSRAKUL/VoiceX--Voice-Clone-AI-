"""
Voice X AI — Pretrained Model Downloader

Downloads all required pretrained checkpoints from Hugging Face:
- HuBERT base (content encoder) — hubert_base.pt
- RMVPE (pitch extractor) — rmvpe.pt
- RVC v2 pretrained weights — f0G40k.pth, f0D40k.pth

Usage:
    python scripts/download_models.py           # Download all models
    python scripts/download_models.py --verify  # Verify existing downloads
"""

import sys
import os
import argparse
from pathlib import Path

# Add project root to path
PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT / "backend"))


# Model registry: (repo_id, filename, local_relative_path)
MODELS = [
    {
        "name": "HuBERT Base",
        "repo_id": "lj1995/VoiceConversionWebUI",
        "filename": "hubert_base.pt",
        "local_path": "checkpoints/hubert/hubert_base.pt",
        "size_mb": 360,
        "description": "Content encoder — extracts 768-dim linguistic features",
    },
    {
        "name": "RMVPE",
        "repo_id": "lj1995/VoiceConversionWebUI",
        "filename": "rmvpe.pt",
        "local_path": "checkpoints/rmvpe/rmvpe.pt",
        "size_mb": 180,
        "description": "Pitch extractor — extracts F0 contour with minimal artifacts",
    },
    {
        "name": "RVC v2 Generator (40k)",
        "repo_id": "lj1995/VoiceConversionWebUI",
        "filename": "pretrained_v2/f0G40k.pth",
        "local_path": "checkpoints/pretrained_v2/f0G40k.pth",
        "size_mb": 550,
        "description": "Pretrained RVC v2 generator — base model for fine-tuning",
    },
    {
        "name": "RVC v2 Discriminator (40k)",
        "repo_id": "lj1995/VoiceConversionWebUI",
        "filename": "pretrained_v2/f0D40k.pth",
        "local_path": "checkpoints/pretrained_v2/f0D40k.pth",
        "size_mb": 550,
        "description": "Pretrained RVC v2 discriminator — adversarial training",
    },
]


def download_model(model_info: dict, project_root: Path) -> bool:
    """Download a single model from Hugging Face."""
    from huggingface_hub import hf_hub_download

    local_path = project_root / model_info["local_path"]

    if local_path.exists():
        print(f"  ✓ {model_info['name']} already exists ({local_path})")
        return True

    print(f"  ↓ Downloading {model_info['name']} (~{model_info['size_mb']}MB)...")
    print(f"    From: {model_info['repo_id']}/{model_info['filename']}")

    try:
        local_path.parent.mkdir(parents=True, exist_ok=True)

        downloaded_path = hf_hub_download(
            repo_id=model_info["repo_id"],
            filename=model_info["filename"],
            local_dir=str(local_path.parent.parent),
            local_dir_use_symlinks=False,
        )

        # Move to expected location if needed
        downloaded = Path(downloaded_path)
        if downloaded.resolve() != local_path.resolve():
            import shutil
            shutil.move(str(downloaded), str(local_path))

        print(f"  ✓ {model_info['name']} downloaded successfully")
        return True

    except Exception as e:
        print(f"  ✗ Failed to download {model_info['name']}: {e}")
        return False


def verify_models(project_root: Path) -> bool:
    """Verify that all required models exist."""
    all_ok = True
    print("\n=== Verifying Pretrained Models ===\n")

    for model in MODELS:
        local_path = project_root / model["local_path"]
        if local_path.exists():
            size_mb = local_path.stat().st_size / (1024 * 1024)
            print(f"  ✓ {model['name']}: {size_mb:.1f} MB — {model['description']}")
        else:
            print(f"  ✗ {model['name']}: MISSING — {local_path}")
            all_ok = False

    if all_ok:
        print("\n✓ All models verified successfully!")
    else:
        print("\n✗ Some models are missing. Run: python scripts/download_models.py")

    return all_ok


def main():
    parser = argparse.ArgumentParser(description="Download Voice X AI pretrained models")
    parser.add_argument("--verify", action="store_true", help="Only verify existing downloads")
    args = parser.parse_args()

    project_root = PROJECT_ROOT

    if args.verify:
        success = verify_models(project_root)
        sys.exit(0 if success else 1)

    print("=" * 60)
    print("  Voice X AI — Pretrained Model Downloader")
    print("=" * 60)
    print(f"\n  Project root: {project_root}")
    print(f"  Models will be saved to: {project_root / 'checkpoints'}\n")

    total = len(MODELS)
    success = 0

    for i, model in enumerate(MODELS, 1):
        print(f"\n[{i}/{total}] {model['name']}")
        if download_model(model, project_root):
            success += 1

    print(f"\n{'=' * 60}")
    print(f"  Downloaded: {success}/{total} models")

    if success == total:
        print("  ✓ All models ready! You can now start the Voice X backend.")
    else:
        print("  ✗ Some downloads failed. Please check your internet connection and retry.")
    print(f"{'=' * 60}")

    sys.exit(0 if success == total else 1)


if __name__ == "__main__":
    main()
