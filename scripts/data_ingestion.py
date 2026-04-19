"""
Step 1 — Data Ingestion (DVC)

Pulls raw data from a configured source (local path, S3, or URL) and writes
it to dataset/raw/. DVC then tracks the directory as a versioned artifact.

Run directly:
    python scripts/data_ingestion.py

Or via DVC pipeline:
    dvc repro ingest
"""

import argparse
import hashlib
import json
import logging
import os
import shutil
import urllib.request
from pathlib import Path

logging.basicConfig(level=logging.INFO, format="%(levelname)s | %(message)s")
log = logging.getLogger(__name__)

RAW_DIR = Path("dataset/raw")
MANIFEST_FILE = RAW_DIR / "manifest.json"


# ─────────────────────────────────────────────────────────────────────────────
# Helpers
# ─────────────────────────────────────────────────────────────────────────────

def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(8192), b""):
            h.update(chunk)
    return h.hexdigest()


def write_manifest(files: list[Path], source: str) -> None:
    """Write a JSON manifest so every dataset version is traceable."""
    entries = {str(p.relative_to(RAW_DIR)): sha256(p) for p in files}
    manifest = {"source": source, "files": entries}
    MANIFEST_FILE.write_text(json.dumps(manifest, indent=2))
    log.info("Manifest written → %s", MANIFEST_FILE)


# ─────────────────────────────────────────────────────────────────────────────
# Ingestion strategies
# ─────────────────────────────────────────────────────────────────────────────

def ingest_from_local(src: str) -> list[Path]:
    src_path = Path(src)
    if not src_path.exists():
        raise FileNotFoundError(f"Source path not found: {src_path}")

    files: list[Path] = []
    if src_path.is_file():
        dest = RAW_DIR / src_path.name
        shutil.copy2(src_path, dest)
        files.append(dest)
        log.info("Copied %s → %s", src_path, dest)
    else:
        for item in src_path.rglob("*"):
            if item.is_file():
                dest = RAW_DIR / item.relative_to(src_path)
                dest.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(item, dest)
                files.append(dest)
        log.info("Copied %d file(s) from %s", len(files), src_path)

    return files


def ingest_from_url(url: str) -> list[Path]:
    filename = url.split("/")[-1].split("?")[0] or "download"
    dest = RAW_DIR / filename
    log.info("Downloading %s → %s", url, dest)
    urllib.request.urlretrieve(url, dest)  # noqa: S310 — URL comes from CLI arg
    log.info("Downloaded %.1f KB", dest.stat().st_size / 1024)
    return [dest]


def ingest_from_s3(s3_uri: str) -> list[Path]:
    # Delegates to AWS CLI so boto3 is not required at ingestion time.
    import subprocess
    log.info("Pulling from S3: %s", s3_uri)
    result = subprocess.run(
        ["aws", "s3", "sync", s3_uri, str(RAW_DIR), "--no-progress"],
        check=True,
        capture_output=True,
        text=True,
    )
    if result.stdout:
        log.info(result.stdout.strip())
    files = list(RAW_DIR.rglob("*"))
    files = [f for f in files if f.is_file() and f.name != "manifest.json"]
    log.info("Synced %d file(s) from S3.", len(files))
    return files


# ─────────────────────────────────────────────────────────────────────────────
# Entry point
# ─────────────────────────────────────────────────────────────────────────────

def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Ingest raw data into dataset/raw/")
    group = p.add_mutually_exclusive_group(required=True)
    group.add_argument("--local", metavar="PATH", help="Local file or directory to copy")
    group.add_argument("--url",   metavar="URL",  help="HTTP/HTTPS URL to download")
    group.add_argument("--s3",    metavar="URI",  help="S3 URI to sync (e.g. s3://bucket/prefix)")
    return p.parse_args()


def main() -> None:
    args = parse_args()

    RAW_DIR.mkdir(parents=True, exist_ok=True)
    log.info("Raw data directory: %s", RAW_DIR.resolve())

    if args.local:
        files = ingest_from_local(args.local)
        source = f"local:{args.local}"
    elif args.url:
        files = ingest_from_url(args.url)
        source = args.url
    else:
        files = ingest_from_s3(args.s3)
        source = args.s3

    if not files:
        log.warning("No files were ingested.")
        return

    write_manifest(files, source)
    log.info("Ingestion complete. %d file(s) ready in %s", len(files), RAW_DIR)


if __name__ == "__main__":
    main()
