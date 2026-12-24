"""Package sandbox-rlvr-agent into a Linux-friendly POSIX-slash zip for AutoDL upload.

Converts `.sh` files to Unix LF line endings and excludes cache/temp directories.
"""

from __future__ import annotations

import shutil
from pathlib import Path
import zipfile

ROOT = Path(__file__).resolve().parent.parent
EXCLUDE_DIRS = {"__pycache__", ".pytest_cache", ".git", ".venv", "venv", "outputs"}
EXCLUDE_SUFFIXES = {".pyc", ".pyo", ".zip"}


def build_zip(dest_path: Path) -> int:
    dest_path.parent.mkdir(parents=True, exist_ok=True)
    count = 0
    with zipfile.ZipFile(dest_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for path in sorted(ROOT.rglob("*")):
            if path.is_dir():
                continue
            rel = path.relative_to(ROOT)
            if any(part in EXCLUDE_DIRS for part in rel.parts):
                continue
            if path.suffix in EXCLUDE_SUFFIXES:
                continue
            arcname = rel.as_posix()
            data = path.read_bytes()
            if path.suffix == ".sh":
                data = data.replace(b"\r\n", b"\n")
            zf.writestr(arcname, data)
            count += 1
    return count


def main() -> int:
    out_zip = ROOT.parent / "sandbox-rlvr-agent.zip"
    n = build_zip(out_zip)
    print(f"Packaged {n} files -> {out_zip} ({out_zip.stat().st_size / 1024:.1f} KB)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
