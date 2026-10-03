"""Download and verify the official PushT inference assets using Python stdlib."""

from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import time
import urllib.parse
import urllib.request


ROOT = Path(__file__).resolve().parents[1]
REPO = ROOT / "interactive_world_sim"
SOURCES = [
    ("models", "yixuan1999/interactive-world-sim-checkpoints", "pusht_cam1", "outputs"),
    ("datasets", "yixuan1999/interactive-world-sim-min-data", "pusht/val", "data/mini"),
]


def read_json(url):
    with urllib.request.urlopen(url, timeout=60) as response:
        return json.load(response)


def verify(path, entry):
    if path.stat().st_size != entry["size"]:
        return False
    digest = hashlib.sha256() if "lfs" in entry else hashlib.sha1()
    if "lfs" not in entry:
        digest.update(f"blob {entry['size']}\0".encode())
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(4 * 1024 * 1024), b""):
            digest.update(block)
    expected = entry.get("lfs", {}).get("oid", entry["oid"])
    return digest.hexdigest() == expected


def download(item):
    entry = item["entry"]
    target = ROOT / item["local_path"]
    target.parent.mkdir(parents=True, exist_ok=True)
    if target.exists():
        if not verify(target, entry):
            raise RuntimeError(f"Existing file failed verification: {target}")
        print(f"Verified existing: {item['local_path']}", flush=True)
        return item
    partial = target.with_name(target.name + ".part")
    for attempt in range(1, 5):
        try:
            offset = partial.stat().st_size if partial.exists() else 0
            if offset != entry["size"]:
                headers = {"User-Agent": "cv-course-project-download/1.0"}
                if offset:
                    headers["Range"] = f"bytes={offset}-"
                request = urllib.request.Request(item["url"], headers=headers)
                with urllib.request.urlopen(request, timeout=90) as response:
                    append = offset > 0 and response.status == 206
                    if append and not response.headers.get("Content-Range", "").startswith(f"bytes {offset}-"):
                        raise RuntimeError("Unexpected resume range")
                    if not append:
                        offset = 0
                    last_report = time.monotonic()
                    with partial.open("ab" if append else "wb") as output:
                        while block := response.read(1024 * 1024):
                            output.write(block)
                            offset += len(block)
                            if time.monotonic() - last_report >= 15:
                                print(f"Downloading {target.name}: {offset / 1e6:.1f}/{entry['size'] / 1e6:.1f} MB", flush=True)
                                last_report = time.monotonic()
            if not verify(partial, entry):
                raise RuntimeError(f"Size or hash mismatch: {partial.name}")
            partial.replace(target)
            print(f"Verified: {item['local_path']} ({entry['size']:,} bytes)", flush=True)
            return item
        except Exception as error:
            print(f"Attempt {attempt} failed for {target.name}: {type(error).__name__}", flush=True)
            if attempt == 4:
                raise
            time.sleep(2 * attempt)


def main():
    if not (REPO / ".git").is_dir():
        raise RuntimeError("Clone the official interactive_world_sim repository first.")
    plan = []
    revisions = {}
    for kind, name, prefix, local_prefix in SOURCES:
        revision = read_json(f"https://huggingface.co/api/{kind}/{name}")["sha"]
        revisions[name] = revision
        entries = read_json(f"https://huggingface.co/api/{kind}/{name}/tree/{revision}/{prefix}?recursive=true")
        remote_prefix = "datasets/" if kind == "datasets" else ""
        for entry in entries:
            if entry["type"] != "file":
                continue
            target = (REPO / local_prefix / entry["path"]).resolve()
            if not target.is_relative_to(REPO.resolve()):
                raise RuntimeError("Asset path escaped the project directory")
            plan.append({
                "url": f"https://huggingface.co/{remote_prefix}{name}/resolve/{revision}/{urllib.parse.quote(entry['path'])}?download=true",
                "local_path": target.relative_to(ROOT).as_posix(),
                "entry": entry,
            })
    print(f"Downloading {len(plan)} files, {sum(p['entry']['size'] for p in plan) / 1e9:.3f} GB total", flush=True)
    with ThreadPoolExecutor(max_workers=2) as pool:
        completed = list(pool.map(download, plan))
    manifest = {
        "verified_utc": datetime.now(timezone.utc).isoformat(),
        "source_revisions": revisions,
        "verification": "SHA-256 for LFS files; Git blob SHA-1 for configuration files",
        "total_bytes": sum(p["entry"]["size"] for p in completed),
        "files": completed,
    }
    manifest_path = ROOT / "research/references/DOWNLOAD_MANIFEST.json"
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print("All assets downloaded and verified. research/references/DOWNLOAD_MANIFEST.json written.", flush=True)


if __name__ == "__main__":
    main()
