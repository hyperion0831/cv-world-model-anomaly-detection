"""Zero-shot Robometer reward server (runs in the Robometer environment, NOT in iws).

    /mnt/slow/robometer/.venv/bin/python rl/reward/robometer_server.py \
        --model-path robometer/Robometer-4B --sock /tmp/foundation_reward.sock

Loads the published checkpoint as-is (``load_model_from_hf``: a local directory or a
HuggingFace id; nothing is fine-tuned, no adapter is loaded) and answers the protocol in
rl/reward/protocol.py: per clip, the per-frame expected progress (softmax over the
10 progress bins x bin centres, exactly ``compute_batch_outputs`` in discrete mode) and the
success head's sigmoid. Clips are scored one at a time (Robometer's collator is built for
one trajectory per sample; cross-env batching is a later optimisation).

``--backend dummy`` serves a deterministic stand-in with no model (progress of frame k =
min(k / 15, 1), so a 16-frame prefix reads 1.0; success = progress) so the RL plumbing can
be exercised from any environment; it announces itself as ``dummy`` in every ping, so a
run cannot mistake it for the model. ``--selftest`` only imports the Robometer package and
exits.

CHANGED (2026-11-02, bottle RL with the best prompt in the paper's input format, user: "那我们就用P5结合pushT的reward设计先开始本地的
RL训练"): ``--upsample N`` resizes every frame to N x N (PIL bicubic, as the prompt study's scorer) before the processor (Robometer
was trained on 240 px frames, which the Qwen3-VL processor turns into 256 px; 0 = off, the frames as sent). The first clip's actual
model inputs (frame array, task text, processor tensor shapes) are printed for the first clip and for the first clip of 8 or more
frames; ``--dump-first PATH`` also saves the latter (.npz).

The Robometer package itself lives outside this repo (/mnt/slow/robometer,
``uv sync --extra robometer``); its weights are 8 GB (outputs/robometer_4b when present,
else the HF id above downloads them on first use).
"""
from __future__ import annotations

import argparse
import os
import sys
import time

import numpy as np

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from rl.reward.protocol import serve                      # noqa: E402

DEFAULT_MODEL = "robometer/Robometer-4B"


def dummy_scorer(clips):
    out = []
    for frames, _task in clips:
        n = int(frames.shape[0])
        prog = np.minimum(np.arange(n, dtype=np.float32) / 15.0, 1.0)
        out.append((prog, prog.copy()))
    return out


def build_robometer_scorer(model_path: str, device_str: str = "cuda", upsample: int = 0,
                           dump_first: str = ""):   # CHANGED (2026-11-02): upsample, dump_first
    import torch
    from robometer.data.dataset_types import ProgressSample, Trajectory
    from robometer.evals.eval_server import compute_batch_outputs
    from robometer.utils.save import load_model_from_hf
    from robometer.utils.setup_utils import setup_batch_collator

    device = torch.device(device_str if torch.cuda.is_available() else "cpu")
    t0 = time.time()
    exp_config, tokenizer, processor, reward_model = load_model_from_hf(model_path=model_path, device=device)
    reward_model.eval()
    collator = setup_batch_collator(processor, tokenizer, exp_config, is_eval=True)
    loss_cfg = getattr(exp_config, "loss", None)
    is_discrete = (getattr(loss_cfg, "progress_loss_type", "l2").lower() == "discrete") if loss_cfg else False
    num_bins = (getattr(loss_cfg, "progress_discrete_bins", None)
                or getattr(exp_config.model, "progress_discrete_bins", 10))
    print(f"[robometer_server] model {model_path} loaded on {device} in {time.time() - t0:.1f}s "
          f"(discrete={is_discrete}, bins={num_bins})", flush=True)

    first = {"any": True, "full": True}         # CHANGED (2026-11-02): report the model inputs of the first (full) clip

    @torch.inference_mode()
    def scorer(clips):
        out = []
        for k, (frames, task) in enumerate(clips):
            frames = np.ascontiguousarray(frames, dtype=np.uint8)
            if upsample and tuple(frames.shape[1:3]) != (upsample, upsample):   # CHANGED (2026-11-02)
                from PIL import Image
                frames = np.stack([np.asarray(Image.fromarray(f).resize((upsample, upsample), Image.BICUBIC)) for f in frames])
            T = int(frames.shape[0])
            traj = Trajectory(frames=frames, frames_shape=tuple(frames.shape), task=str(task), id=f"clip{k}",
                              metadata={"subsequence_length": T}, video_embeddings=None)
            batch = collator([ProgressSample(trajectory=traj, sample_type="progress")])
            pin = batch["progress_inputs"]
            for key, v in pin.items():
                if hasattr(v, "to"):
                    pin[key] = v.to(device)
            if first["any"] or (first["full"] and T >= 8):   # CHANGED (2026-11-02)
                full = T >= 8
                first["any"] = False
                first["full"] = first["full"] and not full
                shapes = ", ".join(f"{key} {tuple(v.shape)}" for key, v in pin.items() if hasattr(v, "shape"))
                print(f"[robometer_server] first clip: frames {frames.shape} {frames.dtype}, task {str(task)!r}; model inputs: {shapes}",
                      flush=True)
                if dump_first and full:
                    np.savez_compressed(dump_first, frames=frames, task=str(task))
            res = compute_batch_outputs(reward_model, tokenizer, pin, sample_type="progress",
                                        is_discrete_mode=is_discrete, num_bins=num_bins)
            pp = res.get("progress_pred") or [[]]
            prog = np.asarray(pp[0], np.float32).reshape(-1)
            sp = (res.get("outputs_success") or {}).get("success_probs") or []
            succ = (np.asarray(sp[0], np.float32).reshape(-1) if sp
                    else np.full(prog.shape, np.nan, np.float32))
            out.append((prog, succ))
        return out

    return scorer


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--sock", default="/tmp/foundation_reward.sock")
    ap.add_argument("--backend", choices=("robometer", "dummy"), default="robometer")
    ap.add_argument("--model-path", default=DEFAULT_MODEL, help="local checkpoint dir or HF id")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--selftest", action="store_true", help="import the Robometer stack and exit")
    ap.add_argument("--quiet", action="store_true")
    ap.add_argument("--upsample", type=int, default=0,
                    help="resize frames to N x N before the processor (0 = off)")   # CHANGED (2026-11-02)
    ap.add_argument("--dump-first", default="", help="save the first scored clip to this .npz")   # CHANGED (2026-11-02)
    a = ap.parse_args(argv)
    log = None if a.quiet else (lambda m: print(f"[robometer_server] {m}", flush=True))
    if a.selftest:
        import torch
        import robometer
        from robometer.evals.eval_server import compute_batch_outputs      # noqa: F401
        from robometer.utils.save import load_model_from_hf                # noqa: F401
        from robometer.utils.setup_utils import setup_batch_collator       # noqa: F401
        print(f"robometer ok ({os.path.dirname(robometer.__file__)}), torch {torch.__version__}, "
              f"cuda {torch.cuda.is_available()}")
        return 0
    if a.backend == "dummy":
        print("[robometer_server] WARNING: dummy backend, no model; plumbing tests only", flush=True)
        serve(a.sock, dummy_scorer, backend="dummy", model="none", log=log)
        return 0
    scorer = build_robometer_scorer(a.model_path, a.device, upsample=a.upsample, dump_first=a.dump_first)   # CHANGED (2026-11-02)
    serve(a.sock, scorer, backend="robometer", model=a.model_path, log=log)
    return 0


if __name__ == "__main__":
    sys.exit(main())
