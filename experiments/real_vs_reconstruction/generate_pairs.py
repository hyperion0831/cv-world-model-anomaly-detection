"""Pair native preprocessed real captures with official encoder/decoder outputs.

No dynamics transitions or physical shape-ground-truth labels are generated.
The existing GPU runtime supplies the unchanged official model and normalizer.
"""
from __future__ import annotations

from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import shutil
import sys
import time

import cv2
import h5py
import numpy as np
import torch

BASE = Path(__file__).resolve().parent
ROOT = BASE.parents[1]
sys.path.insert(0, str(ROOT))
from local_runtime.pusht_runtime import PushTRuntime, _square_image


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2) + "\n", encoding="utf-8")


def save_rgb(path, rgb):
    if not cv2.imwrite(str(path), cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)):
        raise IOError(f"Failed to save {path}")


def main():
    manifest_path = BASE / "pairs_manifest.json"
    if manifest_path.exists():
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        for pair in manifest["pairs"]:
            for family in ("real_capture_reference", "autoencoder_reconstruction"):
                if sha256(ROOT / pair[family]["path"]) != pair[family]["sha256"]:
                    raise RuntimeError("Existing paired image differs from its manifest")
        print("SKIP_COMPLETE", len(manifest["pairs"]), "pairs", flush=True)
        return
    status_path = BASE / "status.json"
    if status_path.exists():
        raise RuntimeError("Existing incomplete generation is preserved; inspect it before making a new attempt.")
    write_json(status_path, {"phase": "generating_pairs", "started_utc": datetime.now(timezone.utc).isoformat()})
    (BASE / "images").mkdir(exist_ok=False)
    (BASE / "source_snapshots").mkdir(exist_ok=False)
    source_paths = [ROOT / f"interactive_world_sim/data/mini/pusht/val/episode_{episode}.hdf5" for episode in range(5)]
    checkpoint = ROOT / "interactive_world_sim/outputs/pusht_cam1/checkpoints/best.ckpt"
    config = checkpoint.parent.parent / ".hydra/config.yaml"
    shared_template = ROOT / "analyses/first_baseline_20260922/template.json"
    shutil.copy2(config, BASE / "source_snapshots/model_config.yaml")
    shutil.copy2(shared_template, BASE / "source_snapshots/shared_human_v1_template.json")
    provenance = {str(path.relative_to(ROOT)): sha256(path) for path in
                  [*source_paths, checkpoint, config, shared_template, ROOT / "local_runtime/pusht_runtime.py"]}
    runtime = PushTRuntime(ROOT, episode=0, seed=42)
    model, normalizer = runtime.model, runtime.normalizer
    from interactive_world_sim.algorithms.common.diffusion_helper import render_img_cm
    pairs = []
    start = time.perf_counter()
    with torch.inference_mode():
        for episode, source in enumerate(source_paths):
            with h5py.File(source, "r") as data:
                frames = data["obs/images/camera_1_color"]
                indices = np.linspace(0, len(frames) - 1, 10).round().astype(int)
                for frame_index in indices:
                    pair_id = f"episode_{episode}_frame_{frame_index:03d}"
                    original = frames[frame_index]
                    real = _square_image(original, runtime.resolution)
                    tensor = torch.from_numpy(real / 255.0).permute(2, 0, 1).unsqueeze(0)
                    tensor = normalizer["camera_1_color"].normalize(tensor).to(device=model.device, dtype=model.dtype)
                    latent = model.encoder_forward(tensor)
                    # Common decoder random noise across frames; no dynamics step.
                    torch.manual_seed(42)
                    torch.cuda.manual_seed_all(42)
                    rendered = render_img_cm(model, latent, runtime.resolution, normalizer=normalizer, num_views=1)
                    reconstructed = np.clip(rendered.permute(0, 2, 3, 1).cpu().numpy()[0] * 255, 0, 255).astype(np.uint8)
                    raw_path = BASE / "images" / f"{pair_id}_real.png"
                    recon_path = BASE / "images" / f"{pair_id}_reconstruction.png"
                    save_rgb(raw_path, real)
                    save_rgb(recon_path, reconstructed)
                    pair = {"id": pair_id, "episode": episode, "source_frame": int(frame_index),
                            "source_hdf5": str(source.relative_to(ROOT)), "source_hdf5_sha256": provenance[str(source.relative_to(ROOT))],
                            "source_dataset": "obs/images/camera_1_color", "source_rgb_shape": list(original.shape),
                            "source_rgb_array_sha256": hashlib.sha256(original.tobytes()).hexdigest(),
                            "preprocessing": "Official square center crop then cv2.INTER_AREA resize to128x128, RGBuint8",
                            "native_output_shape": list(real.shape), "decoder_seed": 42,
                            "decoder_inference_steps": int(model.dec_infer_steps), "dynamics_invoked": False,
                            "object_shape_ground_truth_available": False,
                            "real_capture_reference": {"source_type": "real_capture_reference", "path": str(raw_path.relative_to(ROOT)), "sha256": sha256(raw_path)},
                            "autoencoder_reconstruction": {"source_type": "autoencoder_reconstruction", "path": str(recon_path.relative_to(ROOT)), "sha256": sha256(recon_path)},
                            "rgb_mean_absolute_difference_0_255": float(np.abs(real.astype(float) - reconstructed.astype(float)).mean())}
                    pairs.append(pair)
            print("PAIRED_EPISODE", episode, "count", len(pairs), flush=True)
    manifest = {"created_utc": datetime.now(timezone.utc).isoformat(), "pairs": pairs, "pair_count": len(pairs),
                "sampling": "Ten rounded equally spaced frame indices per real-capture episode, including both endpoints.",
                "source_identity": "Official mini PushT real ALOHA capture references; no MuJoCo state or T shape ground truth.",
                "comparison": "Real preprocessed RGB versus encoder+consistency-decoder reconstruction, with no latent dynamics transition.",
                "provenance_sha256": provenance, "generator_sha256": sha256(Path(__file__)),
                "torch": torch.__version__, "cuda": torch.version.cuda, "gpu": torch.cuda.get_device_name(0),
                "elapsed_seconds_after_model_load": time.perf_counter() - start}
    write_json(manifest_path, manifest)
    write_json(status_path, {"phase": "pairs_complete_pending_measurement", "pair_count": len(pairs),
                             "finished_utc": datetime.now(timezone.utc).isoformat()})
    print("COMPLETE", len(pairs), "pairs", manifest["elapsed_seconds_after_model_load"], flush=True)


if __name__ == "__main__":
    main()
