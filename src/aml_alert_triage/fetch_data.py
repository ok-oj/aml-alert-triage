"""Download the HI-Small transaction file only.

The dataset contains HI-Large, HI-Medium and several account/pattern files
totalling far more than this project needs. ``-f`` fetches the single 475 MB
CSV instead of the whole archive.
"""

from __future__ import annotations

import shutil
import subprocess
import sys
import zipfile
from pathlib import Path

from aml_alert_triage.data import DEFAULT_DATA_FILE

DATASET = "ealtman2019/ibm-transactions-for-anti-money-laundering-aml"
FILE = "HI-Small_Trans.csv"
RAW_DIR = DEFAULT_DATA_FILE.parent


def fetch(dest_dir: Path = RAW_DIR) -> Path:
    dest_dir.mkdir(parents=True, exist_ok=True)
    target = dest_dir / FILE
    if target.exists():
        print(f"already present: {target}")
        return target
    if shutil.which("kaggle") is None:
        raise SystemExit(
            "the kaggle CLI is not on PATH. Install it with `uv tool install kaggle`, "
            "put ~/.kaggle/kaggle.json in place, then re-run."
        )
    subprocess.run(
        [
            "kaggle",
            "datasets",
            "download",
            "-d",
            DATASET,
            "-f",
            FILE,
            "-p",
            str(dest_dir),
        ],
        check=True,
    )
    archive = dest_dir / f"{FILE}.zip"
    if archive.exists():
        with zipfile.ZipFile(archive) as zf:
            zf.extractall(dest_dir)
        archive.unlink(missing_ok=True)
    if not target.exists():
        raise SystemExit(f"expected {FILE} after download")
    return target


def main() -> int:
    print(f"dataset ready: {fetch()}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
