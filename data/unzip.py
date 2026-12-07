import os
import tarfile

archive_path = "data/english_XLSum_v2.0.tar.bz2"  # Or "data/english_XLSum_v2.0.tar.bz2"
extract_dir = "xlsum_english"

os.makedirs(extract_dir, exist_ok=True)
with tarfile.open(archive_path, "r:bz2") as tar:
    # filter="data" safely extracts archives in Python 3.12+
    tar.extractall(path=extract_dir, filter="data")