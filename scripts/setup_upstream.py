"""Fetch the recorded upstream revision; never reset an existing checkout."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import re
import shutil
import subprocess
import sys


ROOT = Path(__file__).resolve().parents[1]
MANIFEST = ROOT / "research/references/DOWNLOAD_MANIFEST.json"


def git(*args: str, cwd: Path | None = None) -> str:
    result = subprocess.run(
        ["git", *args], cwd=cwd, check=True, text=True,
        encoding="utf-8", errors="replace", stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
    )
    return result.stdout.strip()


def inspect_checkout(destination: Path, commit: str) -> list[str]:
    """Read only. Reject a different revision, modified sources or submodules."""
    top = Path(git("rev-parse", "--show-toplevel", cwd=destination)).resolve()
    if top != destination.resolve():
        raise RuntimeError(f"Not a standalone upstream checkout: {destination}")
    head = git("rev-parse", "HEAD", cwd=destination)
    if head != commit:
        raise RuntimeError(
            f"Existing upstream HEAD is {head}; expected {commit}. "
            "No files were changed. Keep that checkout elsewhere before retrying."
        )
    status = git("status", "--porcelain", "--untracked-files=no", cwd=destination)
    if status:
        raise RuntimeError(
            "Existing upstream has tracked changes; leaving it untouched:\n" + status
        )
    # Preserve the first status character: '-' means uninitialized, '+' a
    # revision mismatch, and 'U' a conflict. Leading spaces mean a matching HEAD.
    result = subprocess.run(
        ["git", "submodule", "status", "--recursive"], cwd=destination,
        check=True, text=True, encoding="utf-8", errors="replace",
        stdout=subprocess.PIPE, stderr=subprocess.PIPE,
    )
    submodules = result.stdout.splitlines()
    if any(line.startswith(("+", "U")) for line in submodules):
        raise RuntimeError(
            "An existing upstream submodule is on another revision or conflicted; "
            "leaving it untouched:\n" + "\n".join(submodules)
        )
    return submodules


def ensure_checkout(destination: Path, url: str, commit: str, verify_only: bool) -> None:
    if destination.exists():
        if not destination.is_dir() or not (destination / ".git").exists():
            raise RuntimeError(
                f"Destination already exists but is not an upstream Git checkout: {destination}"
            )
        submodules = inspect_checkout(destination, commit)
        if verify_only and any(line.startswith("-") for line in submodules):
            raise RuntimeError("Upstream submodules are not initialized. Run setup without --verify-only.")
        if any(line.startswith("-") for line in submodules):
            git("submodule", "update", "--init", "--recursive", "--depth", "1", cwd=destination)
    elif verify_only:
        raise RuntimeError(f"Upstream checkout is missing: {destination}")
    else:
        destination.parent.mkdir(parents=True, exist_ok=True)
        print(f"Cloning {url} at {commit}", flush=True)
        git("clone", "--no-checkout", "--filter=blob:none", url, str(destination))
        git("fetch", "--depth", "1", "origin", commit, cwd=destination)
        git("checkout", "--detach", commit, cwd=destination)
        git("submodule", "update", "--init", "--recursive", "--depth", "1", cwd=destination)
    submodules = inspect_checkout(destination, commit)
    if any(line.startswith("-") for line in submodules):
        raise RuntimeError("One or more upstream submodules are still uninitialized.")
    print(f"Verified upstream: {destination}\nRevision: {commit}")
    for line in submodules:
        print("Submodule:", line.strip())


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verify-only", action="store_true", help="check local revisions without cloning, fetching or updating")
    args = parser.parse_args()
    if shutil.which("git") is None:
        parser.error("Git is required. Install Git and reopen the terminal.")
    try:
        source = json.loads(MANIFEST.read_text(encoding="utf-8"))["code_source"]
        if not re.fullmatch(r"[0-9a-f]{40}", source["commit"]):
            raise ValueError("The manifest must pin a full 40-character Git commit.")
        if source["url"] != "https://github.com/WangYixuan12/interactive_world_sim":
            raise ValueError("Unexpected upstream URL in the recorded manifest.")
        ensure_checkout(ROOT / "interactive_world_sim", source["url"], source["commit"], args.verify_only)
    except (OSError, ValueError, KeyError, RuntimeError, subprocess.CalledProcessError) as error:
        detail = error.stderr if isinstance(error, subprocess.CalledProcessError) else str(error)
        print(f"Setup failed: {detail}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
