"""Preserve explicitly selected project files and verify a work-step snapshot.

This is a local file-identity record, not proof of historical execution or a
tamper-proof external timestamp. Does not import ML libraries or launch jobs.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import shutil

ROOT = Path(__file__).resolve().parents[1]


def inside(path: Path, root: Path = ROOT) -> Path:
    resolved = path.resolve()
    resolved.relative_to(root.resolve())
    return resolved


def digest(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def create(spec_path: Path, output: Path) -> dict:
    spec_path, output = inside(spec_path), inside(output)
    spec = json.loads(spec_path.read_text(encoding="utf-8"))
    if not spec.get("record_kind") or not spec.get("note"):
        raise ValueError("Specify record_kind and note, including retrospective scope")
    selected = {}
    for mode in ("reference", "copy"):
        for pattern in spec.get(mode, []):
            if Path(pattern).is_absolute() or ".." in Path(pattern).parts:
                raise ValueError(f"Use a project-relative pattern: {pattern}")
            matches = [inside(p) for p in ROOT.glob(pattern) if p.is_file()]
            if not matches:
                raise FileNotFoundError(f"No files match {pattern}")
            for path in matches:
                if path == output or output in path.parents:
                    raise ValueError("Snapshot cannot include its own output")
                selected[path] = mode
    if not selected:
        raise ValueError("Select at least one file")
    # Existing output is an error, even if empty or left by an interrupted run.
    output.mkdir(parents=True, exist_ok=False)
    rows = []
    for source, mode in sorted(selected.items(), key=lambda item: str(item[0])):
        relative = source.relative_to(ROOT).as_posix()
        fingerprint = digest(source)
        row = {"path": relative, "size_bytes": source.stat().st_size,
               "sha256": fingerprint, "mode": mode}
        if mode == "copy":
            target = output / "files" / relative
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(source, target)
            if digest(target) != fingerprint:
                raise RuntimeError(f"Source changed during copy: {relative}")
            row["snapshot"] = target.relative_to(output).as_posix()
        rows.append(row)
    manifest = {"schema": "project-work-snapshot-v1", "status": "complete",
                "created_utc": datetime.now(timezone.utc).isoformat(),
                "record_kind": spec["record_kind"], "note": spec["note"],
                "spec_path": spec_path.relative_to(ROOT).as_posix(),
                "spec_sha256": digest(spec_path), "files": rows}
    with (output / "manifest.json").open("x", encoding="utf-8") as stream:
        json.dump(manifest, stream, ensure_ascii=False, indent=2)
        stream.write("\n")
    return {"status": "created", "manifest": str(output / "manifest.json"),
            "copied": sum(r["mode"] == "copy" for r in rows),
            "referenced": sum(r["mode"] == "reference" for r in rows)}


def verify(manifest_path: Path, strict_live: bool = False) -> dict:
    manifest_path = inside(manifest_path)
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if manifest.get("status") != "complete":
        raise ValueError("Snapshot is not marked complete")
    snapshot_errors, live_changes = [], []
    for row in manifest["files"]:
        source = inside(ROOT / row["path"])
        if not source.is_file() or digest(source) != row["sha256"]:
            live_changes.append(row["path"])
        if row["mode"] == "copy":
            saved = inside(manifest_path.parent / row["snapshot"], manifest_path.parent)
            if not saved.is_file() or digest(saved) != row["sha256"]:
                snapshot_errors.append(row["path"])
    passed = not snapshot_errors and (not strict_live or not live_changes)
    return {"status": "passed" if passed else "failed",
            "checked_files": len(manifest["files"]), "strict_live": strict_live,
            "snapshot_errors": snapshot_errors, "live_changes": live_changes,
            "note": "Current live files may legitimately change after capture; archived copies must not."}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    capture = sub.add_parser("create")
    capture.add_argument("--spec", type=Path, required=True)
    capture.add_argument("--output", type=Path, required=True)
    check = sub.add_parser("verify")
    check.add_argument("--manifest", type=Path, required=True)
    check.add_argument("--strict-live", action="store_true")
    args = parser.parse_args()
    if args.command == "create":
        result = create(args.spec, args.output)
    else:
        result = verify(args.manifest, args.strict_live)
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return int(result["status"] == "failed")


if __name__ == "__main__":
    raise SystemExit(main())
