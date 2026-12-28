import os
import tempfile

# Must be set before `config` is imported, so tests never touch real recordings.
os.environ["STORAGE_DIR"] = tempfile.mkdtemp(prefix="voicex-tests-")
