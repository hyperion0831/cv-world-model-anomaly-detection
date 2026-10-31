"""Persistent SAM 3 feedback in its own Python environment.

The client needs NumPy only. The worker loads local SAM code/weights once, uses
the existing single/mosaic adapter, and retains each request plus all candidates.
No model download or weight conversion is performed.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import queue
import re
import subprocess
import sys
import threading
import time
import traceback

import numpy as np

ROOT = Path(__file__).resolve().parents[1]


def _save_json(path, value):
    with Path(path).open("x", encoding="utf-8") as stream:
        json.dump(value, stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.write("\n")


def _save_npz(path, **arrays):
    if any(np.asarray(value).dtype.hasobject for value in arrays.values()):
        raise ValueError("Object arrays are not allowed in feedback archives")
    with Path(path).open("xb") as stream:
        np.savez_compressed(stream, **arrays)


def _frames(value):
    value = np.asarray(value)
    if value.dtype != np.uint8 or value.ndim != 4 or value.shape[1:] != (128, 128, 3) or len(value) < 1:
        raise ValueError("Expected nonempty uint8 RGB frames shaped (N,128,128,3)")
    return np.ascontiguousarray(value)


class SamFeedback:
    def __init__(self, python, source, checkpoint, output_dir, timeout_s=180.0):
        self.output_dir = Path(output_dir).resolve()
        self.timeout_s = float(timeout_s)
        if self.timeout_s <= 0:
            raise ValueError("timeout_s must be positive")
        python, source, checkpoint = Path(python).resolve(), Path(source).resolve(), Path(checkpoint).resolve()
        if not python.is_file() or not checkpoint.is_file() or not (source / "sam3/model_builder.py").is_file():
            raise FileNotFoundError("Need an existing Python executable, local SAM checkout and checkpoint")
        self.output_dir.mkdir(parents=True, exist_ok=False)
        self._lock = threading.RLock()
        self._messages = queue.Queue()
        self._process = None
        self._closed = False
        self._log = (self.output_dir / "worker_stderr.log").open("x", encoding="utf-8")
        env = os.environ.copy()
        env.update(PYTHONUNBUFFERED="1", PYTHONIOENCODING="utf-8", HF_HUB_OFFLINE="1",
                   TRANSFORMERS_OFFLINE="1", TOKENIZERS_PARALLELISM="false", OMP_NUM_THREADS="1")
        command = [str(python), str(Path(__file__).resolve()), "--worker", "--source", str(source),
                   "--checkpoint", str(checkpoint), "--output", str(self.output_dir)]
        try:
            self._process = subprocess.Popen(command, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                             stderr=self._log, text=True, encoding="utf-8", errors="strict",
                                             bufsize=1, env=env, cwd=str(ROOT),
                                             creationflags=subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0)
            self._reader = threading.Thread(target=self._read_stdout, daemon=True)
            self._reader.start()
            self.ready = self._receive()
            if self.ready.get("status") != "ready":
                raise RuntimeError(f"SAM startup failed: {self.ready}; see {self._log.name}")
        except BaseException:
            self.close()
            raise

    def _read_stdout(self):
        try:
            for line in self._process.stdout:
                try:
                    self._messages.put(json.loads(line))
                except Exception as error:
                    self._messages.put(RuntimeError(f"Invalid worker JSON: {error}: {line[:300]}"))
        except Exception as error:
            self._messages.put(error)
        finally:
            self._messages.put(None)

    def _receive(self):
        try:
            reply = self._messages.get(timeout=self.timeout_s)
        except queue.Empty as error:
            raise TimeoutError(f"SAM worker exceeded {self.timeout_s}s; see {self._log.name}") from error
        if reply is None:
            raise RuntimeError(f"SAM worker exited (code {self._process.poll()}); see {self._log.name}")
        if isinstance(reply, BaseException):
            raise reply
        if not isinstance(reply, dict):
            raise RuntimeError("SAM worker returned a non-object response")
        return reply

    def predict(self, frames, mode="mosaic", tag=None):
        frames = _frames(frames)
        if mode not in ("mosaic", "single"):
            raise ValueError("mode must be mosaic or single")
        if not isinstance(tag, str) or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,127}", tag):
            raise ValueError("Provide a unique simple tag containing letters/digits/underscore/dot/hyphen")
        with self._lock:
            if self._closed:
                raise RuntimeError("SAM worker is closed")
            output = self.output_dir / tag
            output.mkdir(exist_ok=False)
            request_path = output / "input.npz"
            _save_npz(request_path, frames=frames)
            request = dict(command="predict", tag=tag, mode=mode, input=str(request_path), output=str(output))
            _save_json(output / "request.json", request)
            start = time.perf_counter()
            try:
                self._process.stdin.write(json.dumps(request) + "\n")
                self._process.stdin.flush()
                reply = self._receive()
                if reply.get("status") != "ok" or reply.get("tag") != tag:
                    raise RuntimeError(f"SAM prediction failed: {reply}; see {self._log.name}")
                with np.load(output / "result.npz", allow_pickle=False) as archive:
                    result = {key: archive[key].copy() for key in archive.files}
                if result["masks"].shape != (len(frames), 128, 128) or result["scores"].shape != (len(frames),):
                    raise RuntimeError("SAM returned inconsistent frame counts")
                result.update(elapsed_s=reply["elapsed_s"], wall_elapsed_s=time.perf_counter() - start,
                              diagnostics_json=reply["diagnostics_json"], archive_paths=reply["archive_paths"],
                              request_path=str(request_path))
                return result
            except BaseException:
                self.close()
                raise

    def close(self):
        with getattr(self, "_lock", threading.RLock()):
            if getattr(self, "_closed", False):
                return
            self._closed = True
            process = self._process
            if process is not None:
                if process.poll() is None:
                    try:
                        process.stdin.write('{"command":"close"}\n')
                        process.stdin.flush()
                        process.wait(timeout=5)
                    except (OSError, ValueError, subprocess.TimeoutExpired):
                        process.kill()
                        process.wait(timeout=10)
                if process.stdin is not None:
                    process.stdin.close()
                if hasattr(self, "_reader"):
                    self._reader.join(timeout=2)
                if process.stdout is not None:
                    process.stdout.close()
            self._log.close()

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, tb):
        self.close()


def _archive_block(path, prediction):
    arrays = {"selected_masks": prediction["masks"], "selected_scores": prediction["scores"]}
    for group in ("candidates", "raw_candidates"):
        for index, candidate in enumerate(prediction[group]):
            for key, value in candidate.items():
                arrays[f"{group}_{index:03d}_{key}"] = value
    for key, value in prediction["global_candidates"].items():
        arrays[f"global_{key}"] = value
    _save_npz(path, **arrays)


def _selected_identity(prediction):
    metadata = prediction["metadata"]
    local = np.asarray(metadata["selected_candidate_indices"], dtype=np.int64)
    raw = np.asarray(metadata.get("selected_raw_candidate_ids", local), dtype=np.int64)
    cross = np.zeros(len(local), dtype=bool)
    mapping = {item["candidate_id"]: item for item in metadata.get("candidate_mapping", [])}
    for index, candidate_id in enumerate(raw):
        if candidate_id >= 0 and int(candidate_id) in mapping:
            cross[index] = bool(mapping[int(candidate_id)]["cross_tile"])
    return local, raw, cross


def _worker_request(request, output_root, processor, torch, predict):
    output = Path(request["output"]).resolve()
    output.relative_to(output_root)
    if output.parent != output_root or output.name != request["tag"]:
        raise ValueError("Request output must be one tag directory beneath the worker output root")
    input_path = Path(request["input"]).resolve()
    if input_path != output / "input.npz":
        raise ValueError("Request input must be its archived input.npz")
    with np.load(input_path, allow_pickle=False) as archive:
        frames = _frames(archive["frames"])
    mode = request["mode"]
    if mode not in ("mosaic", "single"):
        raise ValueError("Unsupported prediction mode")
    size = 9 if mode == "mosaic" else 1
    masks, scores, crosses, locals_, raws, block_ids = [], [], [], [], [], []
    blocks, archives, elapsed = [], [], 0.0
    with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
        for block, start in enumerate(range(0, len(frames), size)):
            batch = frames[start:start + size]
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            prediction = predict(processor, batch, "pink object", mode)
            torch.cuda.synchronize()
            seconds = time.perf_counter() - t0
            elapsed += seconds
            local, raw, cross = _selected_identity(prediction)
            path = output / f"block_{block:04d}.npz"
            _archive_block(path, prediction)
            archives.append(str(path))
            blocks.append(dict(block_id=block, start_frame=start, frame_count=len(batch), elapsed_s=seconds,
                               archive=str(path), metadata=prediction["metadata"]))
            masks.extend(prediction["masks"])
            scores.extend(prediction["scores"])
            crosses.extend(cross)
            locals_.extend(local)
            raws.extend(raw)
            block_ids.extend([block] * len(batch))
    result_path = output / "result.npz"
    _save_npz(result_path, masks=np.asarray(masks, dtype=bool), scores=np.asarray(scores, dtype=np.float32),
              cross_tile=np.asarray(crosses, dtype=bool), selected_candidate_indices=np.asarray(locals_, dtype=np.int64),
              selected_raw_candidate_ids=np.asarray(raws, dtype=np.int64), block_ids=np.asarray(block_ids, dtype=np.int64))
    diagnostics_path = output / "diagnostics.json"
    _save_json(diagnostics_path, dict(tag=request["tag"], mode=mode, frame_count=len(frames),
                                    elapsed_s=elapsed, blocks=blocks,
                                    timing="CUDA-synchronized prediction, including CPU masks; excludes archive IO and model load",
                                    candidate_scope="All adapter candidates above fixed confidence 0.5; pre-threshold model queries are not exposed"))
    return dict(status="ok", tag=request["tag"], elapsed_s=elapsed, diagnostics_json=str(diagnostics_path),
                archive_paths=archives + [str(result_path)])


def _worker(source, checkpoint, output_root):
    # Keep a dedicated original-stdout descriptor for JSON. Redirect Python AND
    # native-library stdout chatter to stderr before any model imports.
    protocol = os.fdopen(os.dup(sys.stdout.fileno()), "w", encoding="utf-8", buffering=1)
    os.dup2(sys.stderr.fileno(), sys.stdout.fileno())
    sys.stdout = sys.stderr
    os.environ.update(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", TOKENIZERS_PARALLELISM="false")

    def emit(value):
        protocol.write(json.dumps(value, ensure_ascii=False, allow_nan=False) + "\n")
        protocol.flush()

    try:
        source, checkpoint, output_root = source.resolve(), checkpoint.resolve(), output_root.resolve()
        sys.path.insert(0, str(ROOT))
        sys.path.insert(0, str(source))
        import torch
        import cv2
        from sam3.model_builder import build_sam3_image_model
        from sam3.model.sam3_image_processor import Sam3Processor
        from experiments.sam3_batch_mosaic.inference import predict

        if not torch.cuda.is_available():
            raise RuntimeError("SAM feedback worker needs CUDA")
        torch.set_num_threads(1)
        torch.set_num_interop_threads(1)
        cv2.setNumThreads(1)
        torch.manual_seed(42)
        torch.cuda.manual_seed_all(42)
        np.random.seed(42)
        def git(*args):
            result = subprocess.run(["git", "-C", str(source), *args], capture_output=True, text=True, check=True)
            return result.stdout.strip()
        with checkpoint.open("rb") as stream:
            checkpoint_sha = hashlib.file_digest(stream, "sha256").hexdigest()
        started = time.perf_counter()
        model = build_sam3_image_model(checkpoint_path=str(checkpoint), load_from_HF=False,
                                      enable_inst_interactivity=False, compile=False, device="cuda")
        model.eval()
        processor = Sam3Processor(model, resolution=1008, device="cuda", confidence_threshold=0.5)
        torch.cuda.synchronize()
        ready = dict(status="ready", pid=os.getpid(), started_utc=datetime.now(timezone.utc).isoformat(),
                     source=str(source), source_commit=git("rev-parse", "HEAD"), source_dirty=git("status", "--porcelain"),
                     checkpoint=str(checkpoint), checkpoint_sha256=checkpoint_sha, python=sys.version,
                     python_executable=sys.executable, cuda=torch.version.cuda, gpu=torch.cuda.get_device_name(),
                     packages={name: importlib.metadata.version(name) for name in ("torch", "torchvision", "numpy", "Pillow")},
                     prompt="pink object", confidence_threshold=0.5, mask_probability_threshold=0.5,
                     resolution=1008, precision="torch.autocast(cuda,bfloat16)", seed=42,
                     load_seconds=time.perf_counter() - started)
        _save_json(output_root / "worker_provenance.json", ready)
        emit(ready)
        for line in sys.stdin:
            request = json.loads(line)
            if request.get("command") == "close":
                emit(dict(status="closed"))
                break
            if request.get("command") != "predict":
                raise ValueError("Unknown worker command")
            try:
                emit(_worker_request(request, output_root, processor, torch, predict))
            except Exception as error:
                failure = dict(status="error", tag=request.get("tag"), error=repr(error), traceback=traceback.format_exc())
                output = Path(request.get("output", output_root)).resolve()
                if output.parent == output_root and output.is_dir():
                    _save_json(output / "failure.json", failure)
                emit(failure)
                return 2
        return 0
    except Exception as error:
        emit(dict(status="error", error=repr(error), traceback=traceback.format_exc()))
        return 2
    finally:
        protocol.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--worker", action="store_true", required=True)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    raise SystemExit(_worker(args.source, args.checkpoint, args.output))
