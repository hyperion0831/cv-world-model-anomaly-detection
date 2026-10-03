"""Resumable CPU analysis of explicitly scripted recordings with one fixed template."""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from contextlib import redirect_stdout
from datetime import datetime, timezone
import hashlib
import html
import json
from pathlib import Path
import re

from .analyze import analyze

ROOT = Path(__file__).resolve().parents[1]


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def display_number(value, precision=4):
    return "不可用" if value is None else f"{value:.{precision}f}"


def _worker(source, template, output, log_path):
    with Path(log_path).open("w", encoding="utf-8", buffering=1) as log:
        with redirect_stdout(log):
            analyze(Path(source), Path(output), template_path=Path(template))
    return json.loads((Path(output) / "summary.json").read_text(encoding="utf-8"))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--template", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=2, choices=range(1, 5))
    args = parser.parse_args()
    plan = json.loads(args.manifest.read_text(encoding="utf-8"))
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    (output / "logs").mkdir(exist_ok=True)
    config = {"manifest_sha256": digest(args.manifest), "template_sha256": digest(args.template), "source_code_sha256": {name: digest(Path(__file__).parent / name) for name in ("analyze.py", "geometry.py", "segmentation.py", "metrics_v2.py")}}
    config_path = output / "configuration.json"
    if config_path.exists() and json.loads(config_path.read_text()) != config:
        raise ValueError("Analysis inputs/code changed; choose a new output directory.")
    config_path.write_text(json.dumps(config, indent=2), encoding="utf-8")
    results = {}
    futures = {}
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for run in plan["runs"]:
            name = run["id"]
            if not re.fullmatch(r"[A-Za-z0-9_-]+", name):
                raise ValueError("Invalid run identifier")
            if run["status"] != "complete":
                continue
            source = ROOT / run["trajectory"]
            if digest(source) != run["trajectory_sha256"]:
                raise ValueError(f"Trajectory hash mismatch: {name}")
            target = output / name
            if (target / "summary.json").is_file() and (target / "report.html").is_file():
                result = json.loads((target / "summary.json").read_text(encoding="utf-8"))
                if result["source_sha256"] != run["trajectory_sha256"]:
                    raise ValueError("Existing result belongs to a different recording")
                results[name] = result
                print("Reusing verified result:", name, flush=True)
            elif target.exists():
                raise ValueError(f"Partial result exists; preserve it and choose a new output: {target}")
            else:
                future = pool.submit(_worker, str(source), str(args.template.resolve()), str(target), str(output / "logs" / f"{name}.log"))
                futures[future] = name
        for future in as_completed(futures):
            name = futures[future]
            results[name] = future.result()
            (output / "progress.json").write_text(json.dumps({"complete": list(results), "total": len(plan["runs"])}, indent=2), encoding="utf-8")
            print("Completed:", name, "frames:", results[name]["frame_count"], flush=True)
    summary = {"created_utc": datetime.now(timezone.utc).isoformat(), "source_type": "scripted_world_model_rollout", "template": str(args.template.resolve()), "calibration": "one common fixed human-clip reference template for all trajectories", "frame_count": sum(result["frame_count"] for result in results.values()), "run_count": len(results), "results": results, "interpretation": "Descriptive comparison only; no human anomaly labels, no physical deformation classification"}
    (output / "batch_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    rows = []
    for run in plan["runs"]:
        name = run["id"]
        if name not in results:
            continue
        r = results[name]
        rows.append(f"<tr><td><a href='{name}/report.html'>{html.escape(name)}</a></td><td>{run['episode']}</td><td>{run['seed']}</td><td>{r['frame_count']}</td><td>{display_number(r['mean_shape_error'])}</td><td>{display_number(r['max_shape_error'])}</td><td>{display_number(r['mean_tolerant_shape_error'])}</td><td>{display_number(r['max_boundary_p95_px'], 2)}</td><td>{r['review_frame_count']}</td></tr>")
    page = """<!doctype html><html lang='zh-CN'><meta charset='utf-8'><meta name='viewport' content='width=device-width,initial-scale=1'><title>脚本操作轨迹分析</title><style>body{background:#111b29;color:#eaf2fc;font:16px/1.7 system-ui,'Microsoft YaHei',sans-serif;margin:35px}main{max-width:1350px;margin:auto}table{border-collapse:collapse;width:100%;font-size:14px}td,th{padding:10px;border-bottom:1px solid #3b4c60;text-align:left}a{color:#65d9c3}p{color:#bdcada}.notice{padding:15px;border-left:4px solid #d8ad62;background:#28303b}</style><main><h1>脚本操作轨迹：共同固定模板下的逐帧测量</h1><p>RUN_COUNT 条轨迹，FRAME_COUNT 帧。数据由预先写好的按键序列驱动世界模型生成；不是真实机器人实验，也不是人工遥操作记录。</p><p class='notice'>所有轨迹使用同一份模板。高残差可来自遮挡、分割、模糊或形状变化；表格不把任何轨迹自动判为形变。橙色夹爪提示不能识别所有遮挡。“1 像素容差”也会漏掉细小的真实变化。</p><table><thead><tr><th>轨迹 / 逐帧报告</th><th>初始场景</th><th>种子</th><th>帧数</th><th>平均 1−IoU</th><th>最大 1−IoU</th><th>平均容差残差</th><th>最高边界 p95/px</th><th>复核提示帧</th></tr></thead><tbody>TABLE_ROWS</tbody></table><p><a href='batch_summary.json'>完整统计与来源</a> · <a href='configuration.json'>固定模板与代码校验值</a></p></main></html>"""
    page = page.replace("RUN_COUNT", str(len(results))).replace("FRAME_COUNT", str(summary["frame_count"])).replace("TABLE_ROWS", "".join(rows))
    (output / "index.html").write_text(page, encoding="utf-8")
    print(output / "index.html", flush=True)


if __name__ == "__main__":
    main()
