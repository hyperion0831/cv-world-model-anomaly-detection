"""Download the pinned PushT assets from the committed source manifest."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path, PurePosixPath
import re
import sys
import time
import urllib.parse
import urllib.request


ROOT = Path(__file__).resolve().parents[1]
MANIFEST = ROOT / "research/references/DOWNLOAD_MANIFEST.json"


def load_plan(manifest: Path, root: Path) -> list[dict]:
    document = json.loads(manifest.read_text(encoding="utf-8"))
    plan = document["files"]
    revisions = document["source_revisions"]
    seen = set()
    for item in plan:
        local = PurePosixPath(item["local_path"])
        target = (root / local).resolve()
        asset_root = (root / "interactive_world_sim").resolve()
        if local.is_absolute() or ".." in local.parts or not target.is_relative_to(asset_root):
            raise ValueError(f"Asset path escapes the upstream directory: {local}")
        if target in seen:
            raise ValueError(f"Duplicate asset destination: {target}")
        seen.add(target)
        parsed = urllib.parse.urlsplit(item["url"])
        if parsed.scheme != "https" or parsed.netloc != "huggingface.co":
            raise ValueError(f"Unexpected asset host: {item['url']}")
        repository, separator, revision_and_file = parsed.path.lstrip("/").partition("/resolve/")
        repository = repository.removeprefix("datasets/")
        revision, _, remote_path = revision_and_file.partition("/")
        if not separator or revisions.get(repository) != revision or not re.fullmatch(r"[0-9a-f]{40}", revision):
            raise ValueError(f"Asset URL does not use its pinned source revision: {item['url']}")
        entry = item["entry"]
        if urllib.parse.unquote(remote_path) != entry["path"] or not isinstance(entry["size"], int) or entry["size"] < 0:
            raise ValueError(f"Invalid asset metadata for {local}")
        expected = entry["lfs"]["oid"] if "lfs" in entry else entry["oid"]
        hash_length = 64 if "lfs" in entry else 40
        if not re.fullmatch(rf"[0-9a-f]{{{hash_length}}}", expected):
            raise ValueError(f"Invalid asset checksum for {local}")
    if sum(item["entry"]["size"] for item in plan) != document["total_bytes"]:
        raise ValueError("Manifest byte total does not match its entries.")
    return plan


def verify(path: Path, entry: dict) -> bool:
    if not path.is_file() or path.stat().st_size != entry["size"]:
        return False
    digest = hashlib.sha256() if "lfs" in entry else hashlib.sha1()
    if "lfs" not in entry:
        digest.update(f"blob {entry['size']}\0".encode())
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(4 * 1024 * 1024), b""):
            digest.update(block)
    expected = entry["lfs"]["oid"] if "lfs" in entry else entry["oid"]
    return digest.hexdigest() == expected


def download(item: dict, root: Path) -> None:
    entry = item["entry"]
    target = root / item["local_path"]
    target.parent.mkdir(parents=True, exist_ok=True)
    if target.exists():
        if not verify(target, entry):
            raise RuntimeError(f"Existing asset failed verification; not overwritten: {target}")
        return
    partial = target.with_name(target.name + ".part")
    offset = partial.stat().st_size if partial.exists() else 0
    if offset > entry["size"]:
        raise RuntimeError(f"Partial download is larger than expected; inspect or move it before retrying: {partial}")
    if offset != entry["size"]:
        headers = {"User-Agent": "cv-world-model-anomaly-detection/1.0"}
        if offset:
            headers["Range"] = f"bytes={offset}-"
        request = urllib.request.Request(item["url"], headers=headers)
        with urllib.request.urlopen(request, timeout=90) as response:
            if offset and (response.status != 206 or not response.headers.get("Content-Range", "").startswith(f"bytes {offset}-")):
                raise RuntimeError(f"Server did not accept resume; existing partial kept: {partial}")
            mode = "ab" if partial.exists() else "xb"
            last_report = time.monotonic()
            with partial.open(mode) as output:
                while block := response.read(1024 * 1024):
                    output.write(block)
                    offset += len(block)
                    if offset > entry["size"]:
                        raise RuntimeError(f"Received more bytes than expected: {partial}")
                    if time.monotonic() - last_report >= 10:
                        print(f"{target.name}: {offset / 1e6:.1f}/{entry['size'] / 1e6:.1f} MB", flush=True)
                        last_report = time.monotonic()
    if not verify(partial, entry):
        raise RuntimeError(f"Partial download failed verification; inspect or move it before retrying: {partial}")
    # A hard link publishes the verified bytes without replacing a target that
    # another process might have created during this download. Both paths are
    # in the same directory. On unsupported filesystems, leave the .part intact.
    try:
        os.link(partial, target)
    except FileExistsError:
        if not verify(target, entry):
            raise RuntimeError(f"Another asset appeared and failed verification; not overwritten: {target}")
    partial.unlink()
    print(f"Verified: {item['local_path']} ({entry['size']:,} bytes)", flush=True)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--list", action="store_true", help="list pinned files and URLs without reading or downloading asset bytes")
    mode.add_argument("--verify-only", action="store_true", help="verify existing files; no downloads or filesystem changes")
    args = parser.parse_args()
    try:
        plan = load_plan(MANIFEST, ROOT)
        print(f"Pinned assets: {len(plan)} files, {sum(item['entry']['size'] for item in plan):,} bytes", flush=True)
        if args.list:
            for item in plan:
                print(f"{item['local_path']} ({item['entry']['size']:,} bytes)\n  {item['url']}")
            return 0
        missing = []
        failed = []
        # Check every existing final file before downloading anything.
        for item in plan:
            path = ROOT / item["local_path"]
            if not path.exists():
                missing.append(item)
                print("Missing:", item["local_path"])
            elif verify(path, item["entry"]):
                print("Verified existing:", item["local_path"], flush=True)
            else:
                failed.append(item["local_path"])
        if failed:
            raise RuntimeError("Existing assets failed verification; no files were overwritten:\n" + "\n".join(failed))
        if args.verify_only:
            return 1 if missing else 0
        if not (ROOT / "interactive_world_sim/.git").exists():
            raise RuntimeError("Set up the upstream checkout first: python scripts/setup_upstream.py")
        for item in missing:
            print("Downloading:", item["local_path"], flush=True)
            download(item, ROOT)
        print("All pinned assets verified. The committed manifest was not changed.")
    except (OSError, ValueError, KeyError, RuntimeError) as error:
        print(f"Asset setup failed: {error}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
