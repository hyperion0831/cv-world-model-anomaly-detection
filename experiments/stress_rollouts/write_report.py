"""Write the factual stress-suite report from completed saved measurements."""
import json
from pathlib import Path

BASE=Path(__file__).resolve().parent


def main():
    summary=json.loads((BASE/"analysis_summary.json").read_text())
    validation=json.loads((BASE/"artifact_validation.json").read_text())
    assert validation["status"]=="passed"
    lines=["# Predeclared exploratory stress suite","",
        "Four400-transition scripted world-model runs are complete:1,604 raw RGB frames and84 sampled fixed-template measurements. The four protocols and horizon were declared before model inference; no extra runs were added in response to outcomes. These are separate from human teleoperation, real-capture references and exact real-action replay.","",
        "| Initial episode / seed | Key phase | Valid pink masks /401 | Max sampled1−IoU | Max tolerant error | Possible overlap at sampled frames |",
        "|---|---|---:|---:|---:|---:|"]
    for run in summary["runs"]:
        error=run["shape_error"].get("max")
        tolerance=run["tolerant_shape_error"].get("max")
        lines.append(f"| {run['episode']} / {run['seed']} | {run['key_phase']} ×100 | {run['valid_segmentation_frames']} | {error:.4f} | {tolerance:.4f} | {len(run['sampled_possible_occlusion_frames'])} |")
    lines += ["", "Both episode0 inward runs reach their largest sampled residual at frame100:0.5658/0.5940 raw and0.4680/0.5038 with one-pixel tolerance. Visual review of the phase contact sheets shows the pink silhouette narrowing around80–120 and changing further during the constant-target phase. These are priority review candidates. Fragmentation flags occur around the narrow-silhouette interval; seed42 additionally touches the image border in15 late frames. All1,604 frames still contain a valid pink mask, so mask existence alone would miss these large silhouette discrepancies.","",
        "The episode1 opposed-control runs retain much lower tolerant discrepancies, with maxima0.0113/0.0130. This comparison varies both initial episode and control protocol, so it does not isolate a causal effect of control type.","",
        "These are image-mask discrepancies, not deformation labels or anomaly probabilities. Per-frame missing segmentation, border contact and possible gripper overlap are recorded separately. Absence of an orange-overlap flag does not verify clean visibility. Native128 sampling and segmentation also affect residuals; occlusion and out-of-plane appearance have not been ruled out.","",
        "## Fixed protocol","",
        "Episode0 seeds42/43 receive `d+j` for100 model transitions, then300 explicit same-absolute-action transitions. Episode1 seeds42/43 receive `w+k` for100 transitions, then the same300-step advancement. The hold phase invokes the original dynamics and renderer at every transition; it is not a GUI pause.","",
        "Before clipping, `d+j` changes physical world targets in directions `[0, −Y0, 0, +Y1]`, and `w+k` changes `[+X0, 0, −X1, 0]`. The numeric first-step normalized/physical mapping is verified against the official action normalizer and saved per run. GUI bounds are the original normalized `[-1,1]` clamp; this does not certify physical reachability, force or contact.","",
        "| Episode / seed | Key-phase boundary steps /100 | Key-phase zero actual delta /100 | Hold boundary steps /300 | Hold target exactly constant |",
        "|---|---:|---:|---:|---|"]
    for run in summary["runs"]:
        key,hold=run["phase_statistics"]
        lines.append(f"| {run['episode']} / {run['seed']} | {key['normalized_boundary_steps']} | {key['zero_action_delta_steps']} | {hold['normalized_boundary_steps']} | {run['hold_exactly_constant_verified']} |")
    lines += ["", "A repeated key at the clamp can have zero physical action delta while still advancing the model. The report retains both the boundary fraction and actual zero-delta fraction. Prolonged target holding therefore remains explicit and auditable.","",
        "## Measurements and preserved evidence","",
        "All raw frames receive the same fixed HSV segmentation. Every20th frame, including0 and400, receives an independent translation/rotation fit of the shared first-human-recording v1 T template. Dimensions remain identical across all four runs; missing masks do not receive an invented deformation score. One-pixel-tolerant discrepancy supplements1−IoU.","",
        "- `plan.json`: immutable expanded commands, horizon and predeclaration timestamp.",
        "- `dataset_manifest.json`: four raw source paths, trajectory hashes and phase-specific saturation statistics.",
        "- `runs/*/input_provenance.json`: checkpoint/config/runtime/helper/generator/source-data hashes.",
        "- `runs/*/mapping_validation.json`: numeric control mapping, physical training ranges and first-step verification.",
        "- `runs/*/capture/*/trajectory.hdf5`: lossless128RGB,401 images/400 actions, commands, wall/monotonic times and protocol metadata.",
        "- `runs/*/capture/*/preview_10fps.mp4`: viewing preview; constant10fps is not real-world timing.",
        "- `runs/*/analysis/`: all-frame color/quality CSV, sampled metrics, summaries and phase contact sheets.",
        "- `analysis_summary.json`, `sampled_shape_metrics.csv` / `.json`, `stress_measurements.png`: descriptive findings.",
        "- `review_candidates.json`: separate human-review queue with source hashes; selections are not labels.",
        "- `artifact_validation.json`: source hashes, numeric mapping, exact hold targets, keys, timing alignment and all1,604 decoded MP4 frames passed.","",
        "## Reproduce","", "```powershell",
        ".\\.venv\\Scripts\\python.exe experiments\\stress_rollouts\\generate.py",
        ".\\.venv\\Scripts\\python.exe experiments\\stress_rollouts\\evaluate.py",
        ".\\.venv\\Scripts\\python.exe experiments\\stress_rollouts\\write_report.py",
        "```","",
        "Generation verifies and skips completed datasets without rewriting raw artifacts or the completed manifest; incomplete runs are preserved. Evaluation/reporting use CPU. Official code, checkpoints and human recordings are unchanged."]
    (BASE/"README.md").write_text("\n".join(lines)+"\n",encoding="utf-8")
    print("REPORT_COMPLETE",len(summary["runs"]),flush=True)


if __name__=="__main__":
    main()
