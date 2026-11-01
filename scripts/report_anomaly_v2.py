"""CPU report, independent metric checks and complete test-source videos.

python scripts/report_anomaly_v2.py --dataset DATA --training TRAINING --collections COLLECTION/manifest.json --out NEW
"""
from __future__ import annotations

import argparse
import csv
from datetime import datetime, timezone
import hashlib
import html
import json
import math
import os
from pathlib import Path
import sys
from urllib.parse import quote

import cv2
import h5py
import numpy as np
from PIL import Image, ImageDraw
from scipy.stats import rankdata
import torch

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
from experiments.anomaly_v2.data import FEATURE_NAMES, axis_wrap, describe_mask, window_features
from experiments.anomaly_v2.models import CheckpointScorer
from experiments.anomaly_v2.train import load_dataset
from scripts.report_deformation import (COLORS, LABELS, MODES, REASONS, find_ffmpeg,
                                       find_fonts, load_runs, wrap)

TEST_SOURCES = ("official_val_000", "official_val_001")
MODEL_NAMES = {"motion_gru": "运动 GRU", "shape_motion_gru": "运动＋形状 GRU",
               "motion_jump": "运动突跳规则", "shape_motion_rule": "运动＋形状规则（标签相关诊断）"}
KIND_NAMES = {"real_normal": "真实原顺序", "shuffle": "真实乱序", "generated_normal": "生成低残差", "deformation": "生成形变候选"}


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def sha(path):
    with Path(path).open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def save(path, obj):
    with Path(path).open("x", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=2, allow_nan=False)
        f.write("\n")


def percent(value):
    return "—" if value is None else f"{100*value:.1f}%"


def number(value, digits=3):
    return "—" if value is None else f"{value:.{digits}f}"


def mean_std(values):
    values = [v for v in values if v is not None]
    return dict(mean=float(np.mean(values)) if values else None,
                std=float(np.std(values)) if values else None, n=len(values))


def format_stats(value, is_percent=False):
    if not value["n"]:
        return "—"
    scale = 100 if is_percent else 1
    suffix = "%" if is_percent else ""
    digits = 1 if is_percent else 3
    text = f'{scale*value["mean"]:.{digits}f}'
    if value["n"] > 1:
        text += f' ± {scale*value["std"]:.{digits}f}'
    return text + suffix


def relative_link(path, out):
    path = Path(path).resolve()
    if not path.exists():
        raise FileNotFoundError(path)
    try:
        return quote(Path(os.path.relpath(path, out)).as_posix(), safe="/.:_")
    except ValueError:
        return path.as_uri()


def independent_metrics(labels, scores, threshold):
    """Separate confusion/AP and scipy rank AUC computation, without train.metrics."""
    labels, scores = np.asarray(labels, np.int64), np.asarray(scores, np.float64)
    pred = scores >= threshold
    tp = int(np.count_nonzero((labels == 1) & pred)); fp = int(np.count_nonzero((labels == 0) & pred))
    tn = int(np.count_nonzero((labels == 0) & ~pred)); fn = int(np.count_nonzero((labels == 1) & ~pred))
    positive, negative = tp + fn, tn + fp
    auc = float((rankdata(scores)[labels == 1].sum() - positive * (positive + 1)/2) / (positive*negative)) if positive and negative else None
    ap = None
    if positive:
        previous_recall = 0.; ap = 0.
        for threshold_value in np.unique(scores)[::-1]:
            selected = scores >= threshold_value
            current_tp = int(labels[selected].sum())
            recall = current_tp / positive
            ap += (recall - previous_recall) * current_tp / selected.sum()
            previous_recall = recall
    recall = tp / positive if positive else None
    fpr = fp / negative if negative else None
    return dict(n=len(labels), positives=positive, negatives=negative, auroc=auc, average_precision=ap,
                balanced_accuracy=(recall + 1 - fpr)/2 if positive and negative else None,
                accuracy=(tp + tn)/len(labels) if len(labels) else None, recall=recall,
                false_positive_rate=fpr, precision=tp/(tp+fp) if tp+fp else None,
                confusion=dict(tp=tp, tn=tn, fp=fp, fn=fn))


def check_metric(saved, actual, where):
    for key, expected in actual.items():
        observed = saved[key]
        if isinstance(expected, dict):
            if observed != expected:
                raise ValueError(f"Metric mismatch {where}/{key}")
        elif expected is None:
            if observed is not None:
                raise ValueError(f"Missing class incorrectly reported {where}/{key}")
        elif not np.isclose(observed, expected, rtol=0, atol=1e-12):
            raise ValueError(f"Metric mismatch {where}/{key}: {observed} vs {expected}")


def independent_threshold(labels, scores):
    candidates = np.r_[np.nextafter(max(scores), np.inf), np.unique(scores)[::-1]]
    values = [independent_metrics(labels, scores, t)["balanced_accuracy"] for t in candidates]
    best = max(values)
    tied = [i for i, value in enumerate(values) if abs(value - best) <= 1e-12]
    return float(candidates[min(tied, key=lambda i: (abs(candidates[i]-.5), -candidates[i]))])


def verify_training(dataset_path, training, data):
    checks, numerical = [], []
    for evaluation in sorted(training.glob("*/evaluation.json")):
        directory = evaluation.parent
        result = read(evaluation)
        with (directory/"predictions.csv").open(encoding="utf-8", newline="") as f:
            records = list(csv.DictReader(f))
        keyed = {row["sample_id"]: row for row in records}
        if len(keyed) != len(records) or len(records) != sum(len(p["labels"]) for p in data.values()):
            raise ValueError("Prediction identity/count mismatch")
        all_scores = {}
        threshold = float(result["threshold"])
        for split, part in data.items():
            rows = [keyed[str(i)] for i in part["sample_ids"]]
            for i, row in enumerate(rows):
                expected = (split, str(part["groups"][i]), str(part["kinds"][i]), int(part["labels"][i]))
                if (row["split"], row["source_group"], row["kind"], int(row["label"])) != expected:
                    raise ValueError("Prediction row attached to wrong source/label")
                if float(row["threshold"]) != threshold or int(row["prediction"]) != int(float(row["anomaly_score"]) >= threshold):
                    raise ValueError("Prediction threshold mismatch")
            scores = np.array([float(row["anomaly_score"]) for row in rows])
            all_scores[split] = scores
            targets = [("overall", np.ones(len(scores), bool), result["splits"][split]["overall"])]
            targets += [(kind, part["kinds"] == kind, saved) for kind, saved in result["splits"][split]["by_kind"].items()]
            targets += [(group, part["groups"] == group, saved) for group, saved in result["splits"][split]["by_source"].items()]
            comparison_kinds = dict(shuffle_vs_real_normal=["shuffle", "real_normal"],
                                    deformation_vs_generated_normal=["deformation", "generated_normal"],
                                    deformation_vs_all_normal=["deformation", "generated_normal", "real_normal"])
            targets += [(name, np.isin(part["kinds"], comparison_kinds[name]), saved) for name, saved in result["splits"][split]["comparisons"].items()]
            for name, mask, saved in targets:
                check_metric(saved, independent_metrics(part["labels"][mask], scores[mask], threshold), f"{directory.name}/{split}/{name}")
                checks.append(f"metrics:{directory.name}:{split}:{name}")
        if independent_threshold(data["validation"]["labels"], all_scores["validation"]) != threshold:
            raise ValueError("Validation threshold differs from saved selection")
        checks.append(f"validation_threshold:{directory.name}")
        if (directory/"best.pt").is_file():
            scorer = CheckpointScorer(directory/"best.pt", "cpu")
            if scorer.saved["dataset_sha256"] != sha(dataset_path) or scorer.threshold != threshold:
                raise ValueError("Checkpoint provenance/threshold mismatch")
            for split, part in data.items():
                cpu_scores = scorer(part["features"])
                difference = float(np.max(np.abs(cpu_scores - all_scores[split])))
                flips = np.flatnonzero((cpu_scores >= threshold) != (all_scores[split] >= threshold))
                numerical.append(dict(model=directory.name, split=split, max_score_difference=difference,
                                      threshold_changes=len(flips), changed_sample_ids=part["sample_ids"][flips].tolist()))
                if difference > 2e-5:
                    raise ValueError(f"CPU score mismatch {directory.name}/{split}: {difference}")
            checks.append(f"checkpoint_cpu_scores:{directory.name}")
    return dict(status="passed", checks=len(checks), items=checks, cpu_score_checks=numerical,
                metric_source="saved full-precision prediction CSV, independent confusion/AP/scipy-rank AUROC",
                checkpoint_tolerance=2e-5, cpu_threshold_changes=sum(r["threshold_changes"] for r in numerical),
                created_utc=datetime.now(timezone.utc).isoformat())


def score_timeline(run, reference, scorer, identity_excluded=()):
    identity_excluded=set(identity_excluded)
    timeline = []
    for step, row in enumerate(run["rows"]):
        score, reasons = None, []
        wrong_identity=sorted(identity_excluded.intersection(range(max(0,step-4),step+1)))
        if wrong_identity:
            status="目标身份错误"
            reasons=["wrong_target_identity"]
        elif step < 4:
            status = "不足五帧"
        else:
            window_rows = run["rows"][step-4:step+1]
            bad = [r for r in window_rows if not r["valid"]]
            if bad:
                status = "窗口含无效分割"
                reasons = sorted({reason for r in bad for reason in r["reasons"]})
            else:
                features, _ = window_features(run["masks"][step-4:step+1], reference)
                score = scorer(features)
                status = "已评分"
        label = {"目标身份错误": "目标身份检查未通过", "不足五帧": "不足五帧",
                 "窗口含无效分割": "无效分割窗口", "已评分": "灰区"}[status]
        if step >= 4 and status == "已评分":
            gains = np.array([r["gain"] for r in run["rows"][step-4:step+1]])
            if np.all(gains <= .05):
                label = "低残差窗口"
            elif gains[-1] >= .1 and (gains[-3:] >= .1).sum() >= 2:
                label = "形变规则候选"
        timeline.append(dict(step=step, score=score, threshold=scorer.threshold,
                             prediction=None if score is None else int(score >= scorer.threshold),
                             status=status, reasons=reasons, rule_window=label,
                             current_gain=row["gain"], current_valid=bool(row["valid"]),
                             identity_excluded_window_frames=wrong_identity))
    return timeline


def hold_alarm_summary(timeline):
    full=[row for row in timeline if row['step']>=4]
    scored=[row for row in full if row['score'] is not None]
    gray=[row for row in scored if row['rule_window']=='灰区']
    statuses=sorted({row['status'] for row in full if row['score'] is None})
    return dict(full_windows=len(full),scored_windows=len(scored),alarm_windows=sum(row['prediction'] for row in scored),
                alarm_fraction=sum(row['prediction'] for row in scored)/len(scored) if scored else None,
                unscored_windows=len(full)-len(scored),
                unscored_reasons={status:sum(row['score'] is None and row['status']==status for row in full) for status in statuses},
                scored_gray_windows=len(gray),gray_alarm_windows=sum(row['prediction'] for row in gray),
                name='fixed_action_trajectory_alarm_fraction',training_seed=11,
                interpretation='Alarm fraction on all quality-valid hold windows, including gray windows; not a physical false-positive rate; not used for training or threshold selection')


def render_comparison(source_id, step, by_mode, timelines, fonts):
    canvas = Image.new("RGB", (1248, 920), "#101b2a")
    draw = ImageDraw.Draw(canvas)
    draw.text((16, 12), f"{source_id} · 第 {step} 帧 | 原图与 SAM 分割", font=fonts[24], fill="white")
    for col, mode in enumerate(MODES):
        x = col*416+16
        draw.text((x, 53), LABELS[mode], font=fonts[22], fill=COLORS[mode])
        if mode not in by_mode:
            draw.text((x, 200), "本次未完成", font=fonts[24], fill="white")
            continue
        run, score = by_mode[mode], timelines[mode][step]
        rgb = run["frames"][step]
        canvas.paste(Image.fromarray(rgb).resize((384,384),Image.Resampling.NEAREST),(x,92))
        if score["score"] is None:
            draw.text((x,490), "未评分："+score["status"],font=fonts[22],fill="#f6b66b")
        else:
            draw.text((x,490),f'异常分数 {score["score"]:.3f} / 阈值 {score["threshold"]:.3f}',font=fonts[22],fill="white")
            draw.text((x,524),"模型判异常" if score["prediction"] else "模型判正常",font=fonts[22],
                      fill="#f6b66b" if score["prediction"] else "#8cd5c5")
        draw.text((x,562),"规则："+score["rule_window"],font=fonts[18],fill="#bac7d8")
        draw.text((x,592),"本帧残差增加 "+number(score["current_gain"]),font=fonts[18],fill="#bac7d8")
        if score["reasons"]:
            wrap(draw,"、".join("目标身份错误，未评分" if r=="wrong_target_identity" else REASONS.get(r,r) for r in score["reasons"]),x,623,fonts[16],384,21)
        overlay=rgb.copy()
        contours,_=cv2.findContours(run["masks"][step].astype(np.uint8),cv2.RETR_LIST,cv2.CHAIN_APPROX_NONE)
        cv2.drawContours(overlay,contours,-1,(55,235,156),1)
        canvas.paste(Image.fromarray(overlay).resize((192,192),Image.Resampling.NEAREST),(x,690))
        draw.text((x+203,714),"绿色：SAM轮廓",font=fonts[16],fill="#bac7d8")
    draw.text((16,894),"模型固定为运动＋形状 GRU，训练 seed 11；每个分数对应截至当前帧的五帧窗口。",font=fonts[16],fill="#bac7d8")
    return np.asarray(canvas)


def encode_video(frames, destination, fps, ffmpeg, out):
    import subprocess
    frames = iter(frames)
    first = next(frames)
    h,w = first.shape[:2]
    intermediate=destination.with_name(destination.stem+"_source.mp4") if ffmpeg else destination
    writer=cv2.VideoWriter(str(intermediate),cv2.VideoWriter_fourcc(*"mp4v"),fps,(w,h))
    if not writer.isOpened():
        raise RuntimeError("Video writer failed")
    count=0
    try:
        writer.write(cv2.cvtColor(first,cv2.COLOR_RGB2BGR)); count+=1
        for frame in frames:
            if frame.shape != first.shape:
                raise ValueError("Video frames differ in size")
            writer.write(cv2.cvtColor(frame,cv2.COLOR_RGB2BGR)); count+=1
    finally:
        writer.release()
    if ffmpeg:
        command=[ffmpeg,"-hide_banner","-loglevel","error","-n","-i",str(intermediate),"-c:v","libx264","-crf","19","-pix_fmt","yuv420p","-movflags","+faststart",str(destination)]
        process=subprocess.run(command,capture_output=True,text=True)
        save(out/(destination.stem+"_encode.json"),dict(command=command,exit_status=process.returncode,stderr=process.stderr))
        if process.returncode:
            raise RuntimeError(process.stderr)
    cap=cv2.VideoCapture(str(destination)); decoded=0
    while True:
        ok,frame=cap.read()
        if not ok: break
        if frame.shape[:2] != (h,w): raise ValueError("Encoded dimensions changed")
        decoded+=1
    cap.release()
    if decoded != count: raise ValueError("Encoded frame count changed")
    return dict(file=destination.name,frames=count,fps=fps,duration_seconds=count/fps,sha256=sha(destination),width=w,height=h)


def comparison_videos(collections, scorer, out, fonts, ffmpeg, fps, quality=None):
    videos, skipped=[],[]
    sources={row["source_id"]:row for row in collections["sources"]}
    exclusions={}
    for entry in (quality or {}).get('exclusions',[]):
        path=str(Path(entry['trajectory']).resolve())
        exclusions.setdefault(path,set()).update(entry['frame_indices'])
    for source_id in TEST_SOURCES:
        source=sources.get(source_id)
        if source is None or source["split"] != "test":
            raise ValueError("Missing preselected test source: "+source_id)
        completed=[]
        for path in source.get("generated_runs",[]):
            root=Path(path)
            if (root/"status.json").is_file() and read(root/"status.json")["status"]=="complete":
                completed.append(root)
        if not completed:
            skipped.append(dict(source_id=source_id,reason="没有完成的生成轨迹",attempts=source.get("attempts",[])))
            continue
        # Collection order is fixed by the source manifest, never by model scores.
        root=completed[0]
        config,runs=load_runs(root)
        seed=config["seeds"][0]
        by_mode={run["mode"]:run for run in runs if run["seed"]==seed}
        reference=np.load(root/"reference_mask.npy",allow_pickle=False)
        timelines={mode:score_timeline(run,reference,scorer,exclusions.get(str((run['path']/'trajectory.hdf5').resolve()),set())) for mode,run in by_mode.items()}
        count=config["steps"]+1
        save(out/(source_id+"_frame_scores.json"),dict(source_id=source_id,collection=str(root),sampling_seed=seed,training_seed=11,timelines=timelines))
        pictures=(render_comparison(source_id,step,by_mode,timelines,fonts) for step in range(count))
        preview=render_comparison(source_id,0,by_mode,timelines,fonts)
        Image.fromarray(preview).save(out/(source_id+"_preview.png"))
        video=encode_video(pictures,out/(source_id+"_comparison.mp4"),fps,ffmpeg,out)
        video.update(source_id=source_id,collection=str(root),sampling_seed=seed,training_seed=11,
                     scored_windows={mode:sum(r["score"] is not None for r in rows) for mode,rows in timelines.items()},
                     hold_alarm=hold_alarm_summary(timelines['hold']) if 'hold' in timelines else None,
                     total_full_windows=count-4,raw_frame_indices=list(range(count)))
        videos.append(video)
    return videos,skipped


def select_shuffle_example(samples):
    """Fixed visible-motion selection, before evaluating either window score."""
    options=sorted((s for s in samples if s["split"]=="test" and s["kind"]=="shuffle"),key=lambda s:s["sample_id"])
    if not options:
        return None,dict(status="unavailable",reason="测试来源没有有效乱序窗口")
    cache_by_path={}
    checked=[]
    for sample in options:
        path=sample['storage_path']
        if path not in cache_by_path:
            with np.load(path,allow_pickle=False) as z:
                cache_by_path[path]=(z['masks'],z['frame_indices'])
        masks,frame_ids=cache_by_path[path]
        lookup={int(frame):i for i,frame in enumerate(frame_ids)}
        indices=np.array([lookup[i] for i in sample['original_frame_indices']])
        states=np.stack([describe_mask(mask)[0] for mask in masks[indices]])
        xy=states[:,:2]
        centroid_span=float(np.linalg.norm(xy[:,None]-xy[None,:],axis=-1).max())
        axis_span=float(np.rad2deg(np.abs(axis_wrap(states[:,None,2]-states[None,:,2]))).max())
        record=dict(sample_id=sample['sample_id'],centroid_span_px=centroid_span,axis_span_degrees=axis_span,
                    passes_visible_motion=bool(centroid_span>=2.0 or axis_span>=10.0))
        checked.append(record)
        if record['passes_visible_motion']:
            selected=sample; break
    else:
        selected=options[0]
    chosen=next(row for row in checked if row['sample_id']==selected['sample_id'])
    return selected,dict(selection='sort test shuffle sample_id; first original window with centroid span >=2 pixels or undirected PCA-axis span >=10 degrees; otherwise first sample',
                         criteria=dict(centroid_span_px_gte=2.0,axis_span_degrees_gte=10.0,operator='or'),
                         motion_measurement='maximum pairwise displacement and modulo-pi axis difference within original five masks',
                         fallback_small_motion=not chosen['passes_visible_motion'],selected=chosen,
                         checked_candidates=checked,uses_model_scores=False)


def shuffled_video(samples, scorer, out, fonts, ffmpeg):
    sample,selection=select_shuffle_example(samples)
    if sample is None: return selection
    with np.load(sample["storage_path"],allow_pickle=False) as z:
        rgb=z["rgb"]; masks=z["masks"]; frame_ids=z["frame_indices"]
        reference=z["reference_mask"] if "reference_mask" in z else None
    if "::" not in sample["reference_mask_path"]:
        reference=np.load(sample["reference_mask_path"],allow_pickle=False)
    if reference is None: raise ValueError("No shuffle reference mask")
    lookup={int(frame):i for i,frame in enumerate(frame_ids)}
    original=np.array([lookup[i] for i in sample["original_frame_indices"]])
    shuffled=np.array(sample["storage_indices"])
    if not np.array_equal(original[np.array(sample["permutation"])],shuffled):
        raise ValueError("Shuffle does not match recorded permutation")
    values=[]
    for indices in (original,shuffled):
        features,_=window_features(masks[indices],reference)
        values.append(scorer(features))
    def picture(step,cycle):
        canvas=Image.new("RGB",(864,680),"#101b2a"); draw=ImageDraw.Draw(canvas)
        draw.text((18,12),f'真实录像五帧顺序对照 · 展示 {cycle+1}/2',font=fonts[24],fill="white")
        for col,(indices,label,score) in enumerate(zip((original,shuffled),("原顺序","打乱后"),values)):
            x=18+col*432
            draw.text((x,58),label+f' · 来源帧 {int(frame_ids[indices[step]])}',font=fonts[22],fill="white")
            canvas.paste(Image.fromarray(rgb[indices[step]]).resize((384,384),Image.Resampling.NEAREST),(x,100))
            draw.text((x,502),f'整个五帧窗口分数 {score:.3f}',font=fonts[22],fill="white")
            draw.text((x,538),f'阈值 {scorer.threshold:.3f} · '+("模型判异常" if score>=scorer.threshold else "模型判正常"),font=fonts[22],fill="#f6b66b" if score>=scorer.threshold else "#8cd5c5")
            draw.text((x,575),"顺序："+" → ".join(str(int(frame_ids[i])) for i in indices),font=fonts[16],fill="#bac7d8")
        visibility="所有候选运动较小，使用首个样本" if selection['fallback_small_motion'] else "测试来源中有可见运动的原始窗口"
        wrap(draw,visibility+"；同五张原图只调整顺序。每格停留一秒，分数针对整段五帧。",18,615,fonts[16],828,22)
        return np.asarray(canvas)
    frames=(picture(step,cycle) for cycle in range(2) for step in range(5) for _ in range(5))
    video=encode_video(frames,out/"real_shuffle_comparison.mp4",5,ffmpeg,out)
    Image.fromarray(picture(0,0)).save(out/"real_shuffle_preview.png")
    video.update(sample_id=sample["sample_id"],source_id=sample["source_id"],original_frame_indices=sample["original_frame_indices"],
                 shuffled_frame_indices=sample["frame_indices"],permutation=sample["permutation"],
                 original_score=values[0],shuffled_score=values[1],threshold=scorer.threshold,
                 selection=selection,loops=2,seconds_per_source_frame=1)
    return video


def aggregate_models(summary):
    rows=[]
    for name in ("motion_gru","shape_motion_gru","motion_jump","shape_motion_rule"):
        runs=summary["results"][name]
        if isinstance(runs,dict) and runs.get("status")=="unavailable": continue
        runs=runs if isinstance(runs,list) else [runs]
        stats={}
        for metric_name,path in {
            "shuffle_auroc": ("comparisons","shuffle_vs_real_normal","auroc"),
            "shuffle_balanced_accuracy": ("comparisons","shuffle_vs_real_normal","balanced_accuracy"),
            "deformation_generated_auroc": ("comparisons","deformation_vs_generated_normal","auroc"),
            "deformation_recall": ("by_kind","deformation","recall"),
            "generated_normal_fpr": ("by_kind","generated_normal","false_positive_rate"),
            "overall_balanced_accuracy": ("overall","balanced_accuracy"),
        }.items():
            values=[]
            for run in runs:
                value=run["splits"]["test"]
                for key in path: value=value[key]
                values.append(value)
            stats[metric_name]=mean_std(values)
        rows.append(dict(model=name,seeds=len(runs),metrics=stats))
    return rows


def collection_mode_counts(metadata, samples, quality):
    """Count existing dataset labels and exclusion stages; do not create labels."""
    exclusions={}
    for row in (quality or {}).get('exclusions',[]):
        exclusions.setdefault(str(Path(row['trajectory']).resolve()),set()).update(row['frame_indices'])
    accepted={}
    for sample in samples:
        if sample['kind'] in ('generated_normal','deformation'):
            key=(str(Path(sample['storage_path']).resolve()),tuple(sample['storage_indices']))
            if key in accepted: raise ValueError('Repeated generated window in samples')
            accepted[key]=sample['kind']
    result={mode:dict(mode=mode,trajectories=0,frames=0,total_windows=0,generated_normal=0,deformation=0,
                      invalid=0,identity_excluded=0,gray=0) for mode in MODES}
    seen=set()
    for source in metadata['sources']:
        for trajectory in source['generated']:
            path=str(Path(trajectory['path']).resolve())
            if path in seen: raise ValueError('Repeated generated trajectory in provenance')
            seen.add(path)
            mode=Path(path).parent.name.rsplit('_s',1)[0]
            if mode not in result: raise ValueError('Unknown generated trajectory mode')
            counts=result[mode]
            rows=read(trajectory['scores_path'])
            counts['trajectories']+=1; counts['frames']+=len(rows)
            for end in range(4,len(rows)):
                indices=tuple(range(end-4,end+1)); key=(path,indices)
                counts['total_windows']+=1
                if not all(rows[i]['valid'] for i in indices):
                    category='invalid'
                elif exclusions.get(path,set()).intersection(indices):
                    category='identity_excluded'
                elif key in accepted:
                    category=accepted[key]
                else:
                    category='gray'
                if category in ('invalid','identity_excluded') and key in accepted:
                    raise ValueError('Excluded window still present in dataset')
                counts[category]+=1
    if sum(row['generated_normal']+row['deformation'] for row in result.values())!=len(accepted):
        raise ValueError('Accepted generated samples missing from provenance')
    for row in result.values():
        if row['total_windows']!=sum(row[k] for k in ('generated_normal','deformation','gray','invalid','identity_excluded')):
            raise ValueError('Coverage categories do not partition generated windows')
    return list(result.values())


def table(headers,rows):
    return '<table><thead><tr>'+''.join('<th>'+html.escape(str(x))+'</th>' for x in headers)+'</tr></thead><tbody>'+''.join('<tr>'+''.join('<td>'+str(x)+'</td>' for x in row)+'</tr>' for row in rows)+'</tbody></table>'


def markdown_table(headers,rows):
    return '\n'.join(['| '+' | '.join(headers)+' |','|'+'---|'*len(headers)]+['| '+' | '.join(map(str,row))+' |' for row in rows])


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--dataset',type=Path,required=True); p.add_argument('--training',type=Path,required=True)
    p.add_argument('--collections',type=Path,required=True); p.add_argument('--out',type=Path,required=True)
    p.add_argument('--ffmpeg',type=Path); p.add_argument('--fps',type=float,default=5)
    args=p.parse_args()
    if args.fps<=0 or not math.isfinite(args.fps): raise ValueError("Invalid fps")
    ffmpeg=find_ffmpeg(args.ffmpeg)
    if not ffmpeg: raise FileNotFoundError('Pass --ffmpeg with an existing H264-capable executable for offline browser playback')
    dataset,training,out=args.dataset.resolve(),args.training.resolve(),args.out.resolve()
    metadata=read(dataset/'metadata.json'); samples=read(dataset/'samples.json'); collections=read(args.collections)
    quality=metadata.get('quality_exclusions')
    if quality and sha(quality['path'])!=quality['sha256']:
        raise ValueError('Quality-exclusion list changed after dataset construction')
    if read(training/'completion.json')['status']!='complete': raise ValueError('Training incomplete')
    if sha(dataset/'dataset.npz')!=metadata['dataset_sha256']: raise ValueError('Dataset hash mismatch')
    if metadata['feature_names']!=list(FEATURE_NAMES): raise ValueError('Current feature names differ from dataset')
    if sha(REPO/'experiments/anomaly_v2/data.py')!=metadata['source_code_sha256']: raise ValueError('Feature extraction source changed after data construction')
    collection_sources={s['source_id']:s for s in collections['sources']}
    for source in metadata['sources']:
        original=collection_sources[source['source_id']]
        if original['split']!=source['split'] or sha(original['source_hdf5'])!=source['source_sha256']:
            raise ValueError('Collection and dataset source identities differ')
    out.mkdir(parents=True,exist_ok=False)
    torch.set_num_threads(2)
    data=load_dataset(dataset/'dataset.npz')
    verification=verify_training(dataset/'dataset.npz',training,data)
    save(out/'verification.json',verification)
    summary=read(training/'summary.json')
    scorer=CheckpointScorer(training/'shape_motion_gru_s11/best.pt','cpu')
    fonts,font_source=find_fonts()
    videos,skipped=comparison_videos(collections,scorer,out,fonts,ffmpeg,args.fps,quality)
    shuffle=shuffled_video(samples,scorer,out,fonts,ffmpeg)
    model_rows=aggregate_models(summary)
    mode_counts=collection_mode_counts(metadata,samples,quality)
    source_rows=[]
    coverage={row['source_id']:row for row in metadata['coverage']}
    for source in metadata['sources']:
        c=coverage[source['source_id']]
        attempts=collection_sources[source['source_id']].get('attempts',[])
        source_rows.append(dict(source_id=source['source_id'],split=source['split'],
                               real_normal=c.get('real_normal',0),shuffle=c.get('shuffle',0),
                               generated_normal=c.get('generated_normal',0),deformation=c.get('deformation',0),
                               trajectories=len(source['generated']),
                               invalid_windows=c.get('generated_invalid_windows',0),ambiguous_windows=c.get('generated_ambiguous_windows',0),
                               identity_excluded_windows=c.get('generated_identity_excluded_windows',0),
                               total_generated_windows=c.get('generated_attempted_windows',0),
                               real_invalid_windows=c.get('real_invalid_windows',0),
                               failed_attempts=sum(a.get('exit_status',0)!=0 for a in attempts)))
    per_source=[]
    for source in TEST_SOURCES:
        values=[r['splits']['test']['by_source'].get(source) for r in summary['results']['shape_motion_gru']]
        values=[v for v in values if v is not None]
        per_source.append(dict(source_id=source,metrics={key:mean_std([v[key] for v in values]) for key in ('auroc','balanced_accuracy','recall','false_positive_rate')}))
    result=dict(created_utc=datetime.now(timezone.utc).isoformat(),dataset=str(dataset),training=str(training),
                dataset_sha256=sha(dataset/'dataset.npz'),training_summary_sha256=sha(training/'summary.json'),
                collection_manifest=str(args.collections.resolve()),collection_manifest_sha256=sha(args.collections),
                model_comparisons=model_rows,test_sources=per_source,source_counts=source_rows,
                collection_by_mode=mode_counts,
                coverage=metadata['coverage'],videos=videos,skipped_videos=skipped,shuffle_video=shuffle,
                quality_exclusions=quality,
                display_model='shape_motion_gru_s11',display_model_selection='fixed before examining test predictions',
                verification=verification,font=font_source,device='cpu')
    save(out/'result_summary.json',result)
    count=metadata['counts']; total_deform=sum(row['deformation'] for row in source_rows)
    total_shuffle=sum(row['shuffle'] for row in source_rows); trajectories=sum(row['trajectories'] for row in source_rows)
    intro=f'本轮处理了 {len(source_rows)} 个真实来源，保存 {trajectories} 条生成轨迹，构造 {total_shuffle} 个乱序窗口和 {total_deform} 个形变规则候选。按原始 episode 分成训练、验证和测试组，同源窗口保持同组。'
    method='两个网络都读取连续五帧的 SAM 轮廓：运动 GRU 使用质心和主轴的相对变化；运动＋形状 GRU 再加入面积、周长、凸包占比、偏心率和 Hu 形状描述。两者均为 hidden32，使用相同的数据划分和训练设置，分别运行 seed 11、22、33。'
    baseline_method='运动突跳对照取位置与主轴角一阶、二阶差分的最大幅度，分别按训练正常窗口的95%（一阶）和90%（二阶）分位数归一化，取四项中的最大值 a，再用 a/(1+a) 得分，分数越高越异常。'
    selection='训练损失按类别、类别内样本类型、类型内来源等权。checkpoint 按验证集损失选择，阈值按验证集平衡准确率选择。表中网络数值为三个训练种子的均值±标准差；下方另外列出两个测试来源。'
    interpretation='乱序结果衡量原顺序与自动置换的区分。形变标签来自固定的 SAM 轮廓规则，表中形变结果衡量对这些候选的识别；加入同域的生成低残差窗口，单独观察误报率。运动＋形状规则直接使用了生成标签所依据的残差，因此只列为规则诊断。'
    headers=['方法','乱序 AUROC','乱序平衡准确率','形变/生成正常 AUROC','形变召回率','生成正常误报率']
    metric_keys=['shuffle_auroc','shuffle_balanced_accuracy','deformation_generated_auroc','deformation_recall','generated_normal_fpr']
    rows=[[MODEL_NAMES[r['model']]]+[format_stats(r['metrics'][k],k not in ('shuffle_auroc','deformation_generated_auroc')) for k in metric_keys] for r in model_rows]
    source_headers=['来源','划分','真实原序','乱序','生成低残差','形变候选','轨迹','无效窗口','身份错选剔除','灰区窗口']
    source_values=[[r['source_id'],r['split'],r['real_normal'],r['shuffle'],r['generated_normal'],r['deformation'],r['trajectories'],r['invalid_windows'],r['identity_excluded_windows'],r['ambiguous_windows']] for r in source_rows]
    mode_headers=['采集方法','轨迹','低残差窗口','形变候选','灰区','无效','身份错选剔除']
    mode_values=[[LABELS[r['mode']],r['trajectories'],r['generated_normal'],r['deformation'],r['gray'],r['invalid'],r['identity_excluded']] for r in mode_counts]
    test_headers=['测试来源（运动＋形状 GRU）','AUROC','平衡准确率','召回率','误报率']
    test_values=[[r['source_id']]+[format_stats(r['metrics'][k],k!='auroc') for k in ('auroc','balanced_accuracy','recall','false_positive_rate')] for r in per_source]
    hold_headers=['固定动作轨迹 · seed 11','报警 / 可评分窗口','报警比例','未评分 / 全部五帧窗口','可评分灰区 / 其中报警']
    hold_values=[[v['source_id'],f"{v['hold_alarm']['alarm_windows']}/{v['hold_alarm']['scored_windows']}",percent(v['hold_alarm']['alarm_fraction']),
                  f"{v['hold_alarm']['unscored_windows']}/{v['hold_alarm']['full_windows']}",
                  f"{v['hold_alarm']['scored_gray_windows']}/{v['hold_alarm']['gray_alarm_windows']}"] for v in videos if v.get('hold_alarm')]
    hold_text='固定动作轨迹报警比例以全部可评分五帧窗口为分母，包含灰区；未评分窗口单列。它描述完整生成轨迹中的模型报警情况。'
    coverage_text='先排除五帧内含原有无效分割的窗口，再排除清单中确定选错目标的窗口，最后按原正常/形变门槛分类，其余列为灰区。身份错选一栏只统计新增剔除数，与原无效窗口不重复。完整视频保留全部原图；有效灰区仍可给出模型分数，缺少五帧、分割无效或涉及目标身份错误时明确显示未评分。'
    quality_text=(f'构建前查看连续画面，把 {quality["frame_count"]} 帧选错目标的分割列入清单，并剔除涉及这些帧的窗口。正常/异常类别沿用原规则；原图、SAM 输出和筛选前的数据集均保留。' if quality else '本版采用原有分割质量条件。')
    report_links=[('数据与样本来源',dataset/'metadata.json'),('每个窗口的原帧索引',dataset/'samples.json'),
                  ('全部训练与评测结果',training/'summary.json'),('采集来源及失败记录',args.collections.resolve()),
                  ('CPU复算检查',out/'verification.json'),('实际汇总数据',out/'result_summary.json')]
    if quality:
        report_links.append(('目标身份质量清单',Path(quality['path'])))
        rule_metadata=dataset.parent/'dataset_rule_v1/metadata.json'
        if rule_metadata.is_file(): report_links.append(('质量筛选前的规则数据',rule_metadata))
    rawlinks=[]
    for source in metadata['sources']:
        for index,run in enumerate(collection_sources[source['source_id']].get('generated_runs',[])):
            run=Path(run)
            if (run/'summary.json').is_file(): rawlinks.append((f"{source['source_id']} 采集 {index+1}",run/'summary.json'))
    page='<!doctype html><html lang="zh"><meta charset="utf-8"><title>CV Course Project · 异常数据与检测</title><style>body{font:17px/1.7 "Microsoft YaHei",sans-serif;background:#101b2a;color:#e9eff5;max-width:1250px;margin:28px auto;padding:0 20px}h1{font-size:30px}h2{font-size:23px;margin-top:34px}p{max-width:1100px}table{border-collapse:collapse;width:100%;font-size:15px}th,td{text-align:left;border-bottom:1px solid #3b495a;padding:9px}a{color:#58d9bc}video{width:100%;background:#162536}code{overflow-wrap:anywhere}.small{font-size:14px;color:#bac7d8}</style><h1>CV Course Project · 异常数据与检测</h1>'
    page+=''.join('<p>'+html.escape(x)+'</p>' for x in (intro,method,baseline_method,selection))
    page+=table(headers,rows)+'<p>'+html.escape(interpretation)+'</p>'+table(test_headers,test_values)
    page+=table(hold_headers,hold_values)+'<p>'+html.escape(hold_text)+'</p>'
    page+='<h2>本轮采集</h2>'+table(mode_headers,mode_values)+'<details><summary>展开八个来源、质量筛选和覆盖明细</summary>'+table(source_headers,source_values)+'<p>'+html.escape(coverage_text)+'</p><p>'+html.escape(quality_text)+'</p>'
    if any(r['failed_attempts'] for r in source_rows):
        page+='<p>初始参考或重建不合格的尝试均保留在采集记录中；表中轨迹数只统计完整运行。</p>'
    page+='</details>'
    playback=f'视频按每秒 {args.fps:g} 帧慢放展示；播放帧率不表示模型推理速度。实际耗时保存在各来源运行记录。'
    page+='<h2>两个测试来源的完整生成过程</h2><p>演示固定使用 seed 11 的运动＋形状 GRU。视频保留全部原帧；绿色轮廓另放在小图中，分数针对截至当前帧的五帧窗口。</p><p>'+playback+'</p>'
    for video in videos:
        page+=f'<h3>{html.escape(video["source_id"])} · 全部 {video["frames"]} 帧</h3><video controls preload="metadata" poster="{video["source_id"]}_preview.png" src="{video["file"]}"></video>'
    for skip in skipped: page+='<p>'+html.escape(skip['source_id']+'：'+skip['reason'])+'</p>'
    if shuffle.get('file'):
        motion=shuffle['selection']['selected']
        visibility='没有达到可见运动门槛的候选，退回首个样本。' if shuffle['selection']['fallback_small_motion'] else '按样本 ID 排序，选第一个原窗口质心跨度至少2像素或主轴角跨度至少10度的测试乱序样本。'
        page+='<h2>原顺序与乱序</h2><p>'+visibility+f'该窗口质心跨度 {motion["centroid_span_px"]:.2f} 像素、主轴角跨度 {motion["axis_span_degrees"]:.2f} 度。每个窗口分数固定显示，帧号表示真实来源位置。</p><video controls preload="metadata" poster="real_shuffle_preview.png" src="'+shuffle['file']+'"></video>'
    page+='<h2>数据、模型与原始记录</h2><p>'+' · '.join('<a href="'+relative_link(path,out)+'">'+html.escape(label)+'</a>' for label,path in report_links)+'</p>'
    page+='<details><summary>各来源采集汇总</summary><p>'+' · '.join('<a href="'+relative_link(path,out)+'">'+html.escape(label)+'</a>' for label,path in rawlinks)+'</p></details>'
    numerical_note=f'CPU独立复算通过 {verification["checks"]} 项检查。CPU重载分数与训练输出分数差在 2e-5 以内；沿用原阈值时有 {verification["cpu_threshold_changes"]} 个预测落在数值边界两侧，逐项记录在检查文件。'
    page+='<details><summary>CPU复算检查</summary><p class="small">'+html.escape(numerical_note)+'</p></details></html>'
    (out/'report.html').write_text(page,encoding='utf-8')
    md='\n\n'.join(['# CV Course Project · 异常数据与检测',intro,method,baseline_method,selection,markdown_table(headers,rows),interpretation,
                     markdown_table(test_headers,test_values),markdown_table(hold_headers,hold_values),hold_text,
                     markdown_table(mode_headers,mode_values),'<details><summary>八个来源与质量筛选明细</summary>\n\n'+markdown_table(source_headers,source_values)+'\n\n'+coverage_text+'\n\n'+quality_text+'\n\n</details>',
                     playback,'\n'.join(f'- [{v["source_id"]} 完整生成视频]({v["file"]})' for v in videos),
                     '[原顺序与乱序视频](real_shuffle_comparison.mp4)' if shuffle.get('file') else shuffle['reason'],
                     '\n'.join(f'- [{label}]({relative_link(path,out)})' for label,path in report_links),
                     '<details><summary>CPU复算检查</summary>\n\n'+numerical_note+'\n\n</details>'])
    (out/'RESULTS.md').write_text(md+'\n',encoding='utf-8')
    save(out/'completion.json',dict(status='complete',device='cpu',created_utc=datetime.now(timezone.utc).isoformat(),script_sha256=sha(__file__)))
    print(json.dumps(dict(report=str(out/'report.html'),videos=videos,shuffle=shuffle,verification_checks=verification['checks']),ensure_ascii=False))


if __name__=='__main__': main()
