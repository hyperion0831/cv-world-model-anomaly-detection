"""Fetch exactly ten numbered official real PushT train episodes, CPU only.

The five already-local mini val episodes are verified against the full dataset
at the same pinned revision; they are never downloaded or relabeled as train.
Run from the project root: .venv/Scripts/python.exe experiments/temporal_scorer/fetch_sources.py
"""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import re
import time
import urllib.parse
import urllib.request

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "experiments/temporal_scorer/data"
REPOSITORY = "yixuan1999/interactive-world-sim-data"
REVISION = "6c3010b4d8c0fae8b683856ca1c550869d5bdb04"
TRAIN_COUNT = 10


def sha256(path):
    result = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(4 * 1024 * 1024), b""):
            result.update(chunk)
    return result.hexdigest()


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    temporary.replace(path)


def tree(split):
    url = f"https://huggingface.co/api/datasets/{REPOSITORY}/tree/{REVISION}/pusht/{split}?recursive=false&limit=1000"
    entries, pages = [], []
    while url:
        with urllib.request.urlopen(url, timeout=60) as response:
            page = json.load(response)
            if not isinstance(page, list):
                raise ValueError("Unexpected Hugging Face tree response")
            pages.append({"url": url, "entries": page})
            entries.extend(page)
            link = response.headers.get("Link", "")
        match = re.search(r'<([^>]+)>;\s*rel="next"', link)
        url = match.group(1) if match else None
        if url and not url.startswith(f"https://huggingface.co/api/datasets/{REPOSITORY}/tree/{REVISION}/"):
            raise ValueError("Unexpected pagination URL")
    write_json(DATA / f"hf_{split}_metadata.json", {"repository": REPOSITORY, "revision": REVISION, "pages": pages})
    selected = []
    for entry in entries:
        match = re.fullmatch(rf"pusht/{split}/episode_(\d+)\.hdf5", entry.get("path", ""))
        if entry.get("type") == "file" and match:
            oid = entry.get("lfs", {}).get("oid", "")
            if not re.fullmatch(r"[0-9a-f]{64}", oid):
                raise ValueError("An episode has no LFS SHA256")
            selected.append((int(match.group(1)), entry))
    selected.sort(key=lambda pair: pair[0])
    if len({number for number, _ in selected}) != len(selected):
        raise ValueError("Duplicate episode numbers")
    return selected


def verify(path, item):
    path = Path(path)
    return path.is_file() and path.stat().st_size == item["size_bytes"] and sha256(path) == item["source_sha256"]


def download(item):
    target = (ROOT / item["source_hdf5"]).resolve()
    if not target.is_relative_to(DATA.resolve()):
        raise ValueError("Train destination escaped the data directory")
    target.parent.mkdir(parents=True, exist_ok=True)
    if target.exists():
        if not verify(target, item):
            raise RuntimeError(f"Existing file failed size/SHA256: {target.name}")
        print(f"Verified existing {item['sequence_id']}", flush=True)
        return item
    partial = target.with_suffix(target.suffix + ".part")
    for attempt in range(1, 4):
        try:
            offset = partial.stat().st_size if partial.exists() else 0
            if offset > item["size_bytes"]:
                raise RuntimeError("Partial file exceeds expected size")
            if offset < item["size_bytes"]:
                headers = {"User-Agent": "pusht-temporal-scorer-source-fetch/1.0"}
                if offset:
                    headers["Range"] = f"bytes={offset}-"
                request = urllib.request.Request(item["source_url"], headers=headers)
                with urllib.request.urlopen(request, timeout=90) as response:
                    append = offset > 0 and response.status == 206
                    if append and not response.headers.get("Content-Range", "").startswith(f"bytes {offset}-"):
                        raise RuntimeError("Unexpected HTTP resume range")
                    with partial.open("ab" if append else "wb") as output:
                        for chunk in iter(lambda: response.read(1024 * 1024), b""):
                            output.write(chunk)
            if not verify(partial, item):
                raise RuntimeError("Downloaded size/SHA256 mismatch")
            partial.replace(target)
            print(f"Verified {item['sequence_id']}: {item['size_bytes']:,} bytes", flush=True)
            return item
        except Exception as error:
            print(f"Retry {attempt}/3 {item['sequence_id']}: {type(error).__name__}: {error}", flush=True)
            if attempt == 3:
                raise
            time.sleep(2 * attempt)


def source_item(episode, entry, split):
    relative = f"experiments/temporal_scorer/data/train/episode_{episode}.hdf5" if split == "train" else f"interactive_world_sim/data/mini/pusht/val/episode_{episode}.hdf5"
    return {
        "sequence_id": f"official_{split}_episode_{episode:03d}",
        "source_split": split, "episode": episode,
        "source_hdf5": relative, "source_sha256": entry["lfs"]["oid"],
        "size_bytes": entry["size"], "source_repository": REPOSITORY,
        "source_revision": REVISION, "source_path": entry["path"],
        "source_url": f"https://huggingface.co/datasets/{REPOSITORY}/resolve/{REVISION}/{urllib.parse.quote(entry['path'])}?download=true",
        "availability": "downloaded_train" if split == "train" else "preexisting_mini_val_byte_identical_to_full_data",
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=3, choices=range(1, 4))
    args = parser.parse_args()
    print(f"fetch_sources PID={os.getpid()}, CPU/network workers={args.workers}", flush=True)
    train = tree("train")
    if len(train) < TRAIN_COUNT:
        raise RuntimeError("Fewer than ten official train episodes")
    train_items = [source_item(number, entry, "train") for number, entry in train[:TRAIN_COUNT]]
    val = dict(tree("val"))
    val_items = [source_item(number, val[number], "val") for number in range(5)]
    manifest = {
        "schema": "pusht-temporal-sources-v1", "status": "planned",
        "repository": REPOSITORY, "revision": REVISION,
        "selection": "First ten train episodes sorted by numeric episode id; existing mini val episode_0..4 verified against full-data revision",
        "train_episodes_available_in_tree": len(train),
        "download_file_count": len(train_items),
        "download_bytes": sum(row["size_bytes"] for row in train_items),
        "sequences": train_items + val_items,
        "verification": "Local file size and SHA256 equal pinned Hugging Face LFS metadata",
        "fetch_code_sha256": sha256(__file__),
    }
    write_json(DATA / "source_manifest.json", manifest)
    for item in val_items:
        if not verify(ROOT / item["source_hdf5"], item):
            raise RuntimeError(f"Existing mini val verification failed: {item['source_hdf5']}")
    print(f"Verified 5 existing val episodes; fetching exactly {len(train_items)} train files ({manifest['download_bytes']/1e9:.3f} GB)", flush=True)
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        list(pool.map(download, train_items))
    manifest.update(status="verified", verified_utc=datetime.now(timezone.utc).isoformat())
    write_json(DATA / "source_manifest.json", manifest)
    print("All 15 sources verified; source_manifest.json is ready.", flush=True)


if __name__ == "__main__":
    main()
