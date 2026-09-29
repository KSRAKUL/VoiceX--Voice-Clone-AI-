"""
Voice X AI — FFmpeg Downloader for Windows

Downloads static FFmpeg binaries (ffmpeg.exe and ffprobe.exe) from gyan.dev
and extracts them directly to backend/venv/Scripts so that FFmpeg is available
to the Python subprocess.

Usage:
    python scripts/download_ffmpeg.py
"""

import sys
import os
import urllib.request
import zipfile
import shutil
import tempfile
from pathlib import Path

# Add project root to path
PROJECT_ROOT = Path(__file__).resolve().parent.parent
VENV_SCRIPTS = PROJECT_ROOT / "backend" / "venv" / "Scripts"


def main():
    print("=" * 60)
    print("  Voice X AI — FFmpeg Downloader for Windows")
    print("=" * 60)

    if not VENV_SCRIPTS.exists():
        print(f"✗ Virtual environment directory not found at: {VENV_SCRIPTS}")
        print("  Please make sure you have successfully created the venv.")
        sys.exit(1)

    ffmpeg_target = VENV_SCRIPTS / "ffmpeg.exe"
    ffprobe_target = VENV_SCRIPTS / "ffprobe.exe"

    if ffmpeg_target.exists() and ffprobe_target.exists():
        print("✓ FFmpeg is already installed in your virtual environment Scripts folder!")
        sys.exit(0)

    url = "https://www.gyan.dev/ffmpeg/builds/ffmpeg-release-essentials.zip"
    print(f"\nDownloading FFmpeg release essentials (~100MB)...")
    print(f"From: {url}")

    try:
        # Download zip to temp file
        with tempfile.NamedTemporaryFile(suffix=".zip", delete=False) as tmp_file:
            tmp_path = Path(tmp_file.name)
            
            # Progress callback helper
            def reporthook(blocknum, blocksize, totalsize):
                readsofar = blocknum * blocksize
                if totalsize > 0:
                    percent = readsofar * 1e2 / totalsize
                    s = f"\r  Downloading: {percent:3.1f}% [{readsofar / 1024 / 1024:.1f}MB / {totalsize / 1024 / 1024:.1f}MB]"
                    sys.stdout.write(s)
                    sys.stdout.flush()
                else:
                    sys.stdout.write(f"\r  Downloading: {readsofar / 1024 / 1024:.1f}MB")
                    sys.stdout.flush()

            urllib.request.urlretrieve(url, tmp_path, reporthook)
            sys.stdout.write("\n")
            
        print("\nExtracting files...")
        with zipfile.ZipFile(tmp_path, 'r') as zip_ref:
            # Find the bin/ffmpeg.exe and bin/ffprobe.exe inside the nested folder of zip
            extracted_ffmpeg = None
            extracted_ffprobe = None
            
            for file_info in zip_ref.infolist():
                if file_info.filename.endswith("bin/ffmpeg.exe"):
                    extracted_ffmpeg = file_info.filename
                elif file_info.filename.endswith("bin/ffprobe.exe"):
                    extracted_ffprobe = file_info.filename

            if not extracted_ffmpeg or not extracted_ffprobe:
                raise ValueError("Could not find ffmpeg.exe or ffprobe.exe inside the downloaded zip.")

            # Extract them to a temporary directory
            with tempfile.TemporaryDirectory() as temp_extract_dir:
                temp_extract_path = Path(temp_extract_dir)
                
                # Extract specific files
                zip_ref.extract(extracted_ffmpeg, temp_extract_path)
                zip_ref.extract(extracted_ffprobe, temp_extract_path)

                # Move them to venv/Scripts
                shutil.move(str(temp_extract_path / extracted_ffmpeg), str(ffmpeg_target))
                shutil.move(str(temp_extract_path / extracted_ffprobe), str(ffprobe_target))

        print(f"\n✓ FFmpeg successfully installed to virtual environment:")
        print(f"  - {ffmpeg_target}")
        print(f"  - {ffprobe_target}")
        print("\nFFmpeg is now ready for use by the backend!")

    except Exception as e:
        print(f"\n✗ Failed to download/install FFmpeg: {e}")
        sys.exit(1)
    finally:
        # Clean up temp file
        if 'tmp_path' in locals() and tmp_path.exists():
            tmp_path.unlink(missing_ok=True)


if __name__ == "__main__":
    main()
