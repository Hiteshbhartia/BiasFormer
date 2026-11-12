"""
scripts/download_real_data.py
=============================
Download the public REAL data used by the Person 4 real-data pipeline and
verify SHA-256 checksums.  Files are written under ``data/`` (gitignored).

Sources
-------
* Psych-101 (Binz et al., 2024; Apache-2.0):
  https://huggingface.co/datasets/marcelbinz/Psych-101  → prompts_training.jsonl
* Jansen, Rafferty & Griffiths (2021) OSF project https://osf.io/er9ms :
  - GrammarData_deidentified.csv        (authors' de-identified responses + SC0 score)
  - Grammar_SA_MTurk_-_attchecks.qsf    (Qualtrics survey incl. official answer key)

Usage
-----
    python scripts/download_real_data.py            # download missing files, verify
    python scripts/download_real_data.py --verify   # only verify existing files

Downloads resume (HTTP Range) if a partial file exists.
"""

from __future__ import annotations

import argparse
import hashlib
import sys
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

FILES = [
    {
        "path": ROOT / "data" / "psych101" / "prompts_training.jsonl",
        "url": "https://huggingface.co/datasets/marcelbinz/Psych-101/resolve/main/prompts_training.jsonl",
        # git-LFS oid published by Hugging Face for this file
        "sha256": "7a370a94084acd6f73f20d6559214683cfadcab8a1f69e369df285ba75ccef01",
        "size": 859179475,
    },
    {
        "path": ROOT / "data" / "external" / "jansen2021" / "GrammarData_deidentified.csv",
        "url": "https://osf.io/download/qg96f/",
        "sha256": "33113f102a5ab65a235fe3332b9c756ec8d67ed61e164a740615b3534c4d13a3",
        "size": 4354608,
    },
    {
        "path": ROOT / "data" / "external" / "jansen2021" / "Grammar_SA_MTurk_-_attchecks.qsf",
        "url": "https://osf.io/download/e3wkr/",
        "sha256": "ff4da3ed571f3bde6cca6ff2171f6aec5deee83049c49a5d447570cb9cef4dc5",
        "size": 252611,
    },
]


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def download(url: str, path: Path, expected_size: int) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    have = path.stat().st_size if path.exists() else 0
    if have >= expected_size:
        return
    req = urllib.request.Request(url, headers={"User-Agent": "biasformer-person4-downloader"})
    if have:
        req.add_header("Range", f"bytes={have}-")
    with urllib.request.urlopen(req) as resp, path.open("ab" if have else "wb") as out:
        if have and resp.status != 206:  # server ignored Range: restart
            out.seek(0)
            out.truncate()
        while True:
            chunk = resp.read(1 << 20)
            if not chunk:
                break
            out.write(chunk)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Download + verify Person 4 real data")
    ap.add_argument("--verify", action="store_true", help="only verify existing files")
    args = ap.parse_args(argv)
    ok = True
    for f in FILES:
        p: Path = f["path"]
        if not args.verify:
            print(f"downloading {f['url']} -> {p.relative_to(ROOT)}")
            download(f["url"], p, f["size"])
        if not p.exists():
            print(f"  MISSING {p.relative_to(ROOT)}")
            ok = False
            continue
        digest = sha256(p)
        good = digest == f["sha256"]
        ok &= good
        print(f"  {'OK ' if good else 'BAD'} sha256={digest} size={p.stat().st_size} {p.relative_to(ROOT)}")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
