"""Apply a frozen scorer to existing analyses and report construction-test limits."""
from __future__ import annotations

import argparse
from collections import Counter
import csv
from datetime import datetime, timezone
import html
import json
import os
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import torch

from dataset import ROOT, BASE, corrupt, digest, number, shape_penalty, source_windows, state_quality, write_json
from model import score_windows
from train import baseline_scores, metrics


def read_rows(path):
    with Path(path).open(encoding='utf-8-sig', newline='') as stream:
        return list(csv.DictReader(stream))


def write_rows(path, rows):
    with Path(path).open('w', encoding='utf-8-sig', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def url(source, directory):
    return os.path.relpath(source, directory).replace('\\', '/')


def construction_diagnostics(dataset, checkpoint, output):
    """No fitting or threshold changes; supplementary frozen-model diagnostics."""
    data = np.load(dataset, allow_pickle=False)
    saved = torch.load(checkpoint, map_location='cpu', weights_only=True)
    threshold = saved['validation_threshold']
    base_threshold = saved['baseline_validation_threshold']
    original_predictions = read_rows(Path(checkpoint).parent / 'test_predictions.csv')
    score = np.array([float(row['consistency_score']) for row in original_predictions])
    base = np.array([float(row['baseline_score']) for row in original_predictions])
    labels = data['test_labels']
    if len(score) != len(labels):
        raise ValueError('Test prediction count differs from frozen dataset')
    for i, row in enumerate(original_predictions):
        if int(row['window_index']) != i or row['source_group'] != data['test_groups'][i] or int(row['label']) != int(labels[i]):
            raise ValueError('Test prediction identity mismatch')
    strata = {}
    for field in ['groups', 'severities']:
        strata[field] = {}
        for value in np.unique(data['test_' + field]):
            chosen = data['test_' + field] == value
            if field == 'severities' and value != 'original':
                chosen |= labels == 1
            if len(np.unique(labels[chosen])) < 2:
                continue
            strata[field][str(value)] = {'network': metrics(labels[chosen], score[chosen], threshold),
                                         'baseline': metrics(labels[chosen], base[chosen], base_threshold)}
    positives = data['test_states'][labels == 1]
    rng = np.random.default_rng(20260927 + 9000)
    mild = {}
    for kind in ['single_position', 'single_angle', 'noise']:
        altered = np.stack([corrupt(state, kind, 'mild_sensitivity_only', rng)[0] for state in positives])
        paired = np.concatenate([positives, altered])
        targets = np.concatenate([np.ones(len(positives)), np.zeros(len(positives))])
        mild_score = score_windows(checkpoint, paired)
        mild_baseline = baseline_scores(paired, saved['baseline_config'])
        mild[kind] = {'network': metrics(targets, mild_score, threshold),
                      'baseline': metrics(targets, mild_baseline, base_threshold)}
    result = {'checkpoint_sha256': digest(checkpoint), 'thresholds_frozen_before_diagnostics': True,
              'test_strata': strata, 'mild_sensitivity': mild,
              'interpretation': 'Detection of specified synthetic perturbations, not physical anomaly ground truth. No retuning performed.'}
    write_json(output / 'stratified_evaluation.json', result)
    example_index = int(np.flatnonzero(labels == 1)[0])
    original = data['test_states'][example_index]
    modified, description = corrupt(original, 'single_position', 'large', np.random.default_rng(937))
    example_scores = score_windows(checkpoint, np.stack([original, modified]))
    write_json(output / 'example.json', {'source_group': str(data['test_groups'][example_index]),
               'start_frame': int(data['test_starts'][example_index]), 'original_states': original.tolist(),
               'modified_states': modified.tolist(), 'original_score': float(example_scores[0]),
               'modified_score': float(example_scores[1]), 'modification': description,
               'selection': 'First accepted heldout source window, fixed corruption seed; not selected by model score'})
    return result


def apply_clip(csv_path, checkpoint, threshold, output):
    rows = read_rows(csv_path)
    # Inference runtime timestamps are wall-clock compute time, not model time.
    windows, rejected = source_windows(rows, require_timestamps=False)
    scores = score_windows(checkpoint, np.stack([w['states'] for w in windows])) if windows else []
    lookup = {w['end']: float(value) for w, value in zip(windows, scores)}
    output.mkdir(parents=True)
    result = []
    for i, row in enumerate(rows):
        frame = int(row['frame'])
        valid, reasons = state_quality(row)
        score = lookup.get(frame)
        status = 'available' if score is not None else ('need_five_observations' if i < 4 else 'unreliable_or_nonconsecutive_pose_window')
        residual = number(row.get('shape_error'))
        result.append({'frame': frame, 'shape_residual': residual if np.isfinite(residual) else None,
                       'shape_penalty': shape_penalty(residual), 'pose_usable': valid, 'pose_flags': ';'.join(reasons),
                       'motion_score': score, 'motion_penalty': 1 - score if score is not None else None,
                       'motion_flag': int(score < threshold) if score is not None else None,
                       'motion_status': status})
    write_rows(output / 'frame_scores.csv', result)
    flags = [r for r in result if r['motion_flag'] == 1]
    measured_shapes = [r for r in result if r['shape_penalty'] is not None]
    summary = {'source_metrics': str(csv_path.relative_to(ROOT)), 'source_metrics_sha256': digest(csv_path),
               'frame_count': len(rows), 'shape_measured_frames': len(measured_shapes),
               'shape_penalized_frames': sum(r['shape_penalty'] for r in measured_shapes),
               'motion_scored_windows': len(windows), 'motion_flagged_windows': len(flags),
               'motion_coverage': len(windows) / max(1, len(rows) - 4),
               'rejected_window_reasons': rejected, 'flagged_frame_indices': [r['frame'] for r in flags],
               'unavailable_is_not_normal': True, 'human_labels_available': False}
    write_json(output / 'summary.json', summary)
    x = [r['frame'] for r in result]
    fig, axes = plt.subplots(3, 1, figsize=(10, 7), sharex=True, constrained_layout=True)
    axes[0].plot(x, [r['shape_residual'] for r in result], color='#b75d20')
    axes[0].axhline(.1, color='#a63232', linestyle='--', label='Shape penalty threshold 0.1')
    axes[0].set_ylabel('Shape residual'); axes[0].legend(fontsize=8)
    axes[1].plot(x, [np.nan if r['motion_score'] is None else r['motion_score'] for r in result], color='#167b88')
    axes[1].axhline(threshold, color='#a63232', linestyle='--', label='Validation-selected motion threshold')
    axes[1].set_ylim(-.04, 1.04); axes[1].set_ylabel('Motion consistency'); axes[1].legend(fontsize=8)
    axes[2].step(x, [int(r['motion_score'] is not None) for r in result], where='mid', color='#6a5994')
    axes[2].set_yticks([0, 1], ['Unavailable', 'Scored']); axes[2].set_xlabel('Saved frame index (five observations per motion window)')
    for axis in axes:
        axis.grid(alpha=.2)
    fig.suptitle(csv_path.parent.name)
    fig.savefig(output / 'scores.png', dpi=125)
    plt.close(fig)
    return summary


def make_report(checkpoint, dataset, output, clips, strata):
    evaluation = json.loads((checkpoint.parent / 'evaluation.json').read_text(encoding='utf-8'))
    inventory = json.loads((dataset.parent / 'dataset_manifest.json').read_text(encoding='utf-8'))
    example = json.loads((output / 'example.json').read_text(encoding='utf-8'))
    network, baseline = evaluation['network']['test'], evaluation['baseline']['test']
    comparison = evaluation['network_minus_baseline_test']
    verdict = '这次小实验中，网络的 AUROC 高于简单跳变规则。' if comparison['auroc'] > 0 else '这次小实验中，网络的 AUROC 没有超过简单跳变规则，暂时不能说网络更好。'
    def metric_rows(values):
        return ''.join(f'<tr><td>{html.escape(name)}</td><td>{v["auroc_consistency_positive"]:.3f}</td><td>{v["balanced_accuracy"]:.3f}</td></tr>' for name, v in values)
    tables = metric_rows([('五步 GRU', network), ('简单跳变规则', baseline)])
    mild_rows = metric_rows([(name, v['network']) for name, v in strata['mild_sensitivity'].items()])
    episode_rows = metric_rows([(name, v['network']) for name, v in strata['test_strata']['groups'].items()])
    coverage_rows = ''.join(f'<tr><td>{html.escape(split)}</td><td>{len(items)}</td><td>{sum(i["accepted_windows"] for i in items)}</td><td>{sum(i["candidate_windows"] for i in items)}</td></tr>' for split, items in inventory['coverage'].items())
    sample_rows = ''.join(f'<tr><td>{i}</td><td>{a[0]:.2f}, {a[1]:.2f}, {a[2]:.2f}°</td><td>{b[0]:.2f}, {b[1]:.2f}, {b[2]:.2f}°</td></tr>' for i, (a, b) in enumerate(zip(example['original_states'], example['modified_states'])))
    details = []
    for name, item in clips.items():
        csv_path = ROOT / item['source_metrics']
        analysis_page = csv_path.parent / 'report.html'
        href = url(analysis_page, output)
        chart = f'applications/{name}/scores.png'
        details.append(f'<details><summary>{html.escape(name)}：形状扣分 {item["shape_penalized_frames"]}/{item["shape_measured_frames"]} 帧，运动可评分 {item["motion_scored_windows"]} 个窗口</summary><p><a href="{href}">查看原图和原分析</a> · <a href="applications/{name}/frame_scores.csv">逐帧评分 CSV</a></p><img src="{chart}" alt="形状、运动评分和可用性曲线"><p>空白处表示位置或角度不可靠，不能算作正常。运动提示 {item["motion_flagged_windows"]} 个窗口；尚无实际异常真值。</p></details>')
    page = f'''<!doctype html><html lang="zh-CN"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>CV Course Project · 五步运动评分</title><style>
body{{font:16px/1.8 system-ui,'Microsoft YaHei',sans-serif;color:#243343;background:#f4f7fa;margin:0}}main{{max-width:1000px;margin:auto;padding:32px 24px 70px}}h1{{font-size:30px}}h2{{margin-top:32px}}a{{color:#146b79}}table{{border-collapse:collapse;width:100%;background:white}}th,td{{border-bottom:1px solid #dce4ea;padding:9px;text-align:left}}.note{{background:#fff5dd;padding:15px 20px;border-left:4px solid #c79524}}details{{background:white;padding:15px;margin:14px 0;border-radius:6px}}summary{{cursor:pointer}}img{{max-width:100%}}code{{word-break:break-all}}.small{{color:#647386;font-size:14px}}</style></head><body><main>
<p><a href="{url(ROOT / 'START_HERE.md', output)}">项目导航</a> · <a href="{url(BASE / 'README.md', output)}">运行方法</a></p>
<h1>连续五步，给 T 的运动打分</h1><p>现有 CV 提取每帧位置和角度，小网络读连续五个观测，输出运动一致性分数。同时按约定，形状残差严格大于 0.1 时记一次形状扣分。两个分支分别显示。</p>
<p class="note">这一版已经跑通自动造样本、训练和录像评分。下面的数值衡量“原序列与人为修改序列能否分开”，不是实际物理异常的识别准确率。五段检查录像以前用于过形状实验，属于开发留出集。</p>
<h2>这次得到什么结果</h2><p>{verdict}小扰动单独列在下方，没有用这些结果回头调整模型或阈值。</p><table><tr><th>方法</th><th>AUROC</th><th>平衡准确率</th></tr>{tables}</table>
<p class="small">AUROC 衡量原序列是否排在修改序列前面，0.5 为随机排序；平衡准确率分别计算两类的识别率再平均。模型与规则各自只在 validation 上选阈值。</p>
<h2>模型看到的数据</h2><table><tr><th>分组</th><th>整段录像数</th><th>可用五步窗口</th><th>候选窗口</th></tr>{coverage_rows}</table><p>先按整段录像分组，再生成窗口。每个原窗口配一个随机改值或加噪声的负样本。相邻窗口会重叠，不能把窗口数量当成独立录像数量。姿态来自 CV 估计，未做人工标注。</p>
<h2>一个固定例子</h2><p>来源 {html.escape(example['source_group'])}，从第 {example['start_frame']} 帧开始。这里固定选第一个可用窗口，没有按分数挑例子。</p><table><tr><th>时刻</th><th>原始 x, y, 角度</th><th>人为修改后</th></tr>{sample_rows}</table><p>原窗口分数 {example['original_score']:.3f}，修改后 {example['modified_score']:.3f}。分数高表示更像本次训练的原序列。</p>
<h2>变化很小时会怎样</h2><table><tr><th>小扰动类型</th><th>AUROC</th><th>平衡准确率</th></tr>{mild_rows}</table><p>只移动 0.5–2 像素、转动 2–8 度，或添加较小噪声。它们是敏感性检查，不预设这些变化一定违反物理。</p>
<h2>分别看每段留出录像</h2><table><tr><th>录像</th><th>AUROC</th><th>平衡准确率</th></tr>{episode_rows}</table>
<h2>用在已有模型生成录像上</h2><p>这里没有给录像添加人工异常标签。若 T 已经难以可靠定位，仍保留形状扣分，但运动分支显示不可用。</p>{''.join(details)}
<h2>下一步看什么</h2><p>先检查分数低的地方对应什么画面，并比较简单跳变规则。扩大实验前，需要确认小变化漏检、遮挡导致的不可用，以及换到其他真实录像后是否仍能区分原序列和修改序列。</p>
<p><a href="{url(checkpoint.parent / 'evaluation.json', output)}">训练评价</a> · <a href="stratified_evaluation.json">分层和小扰动结果</a> · <a href="application_manifest.json">录像评分索引</a></p>
<p class="small">评分器不读机器人动作，因此检查的是本次数据中的运动模式；不能据此判定某个动作在物理上应产生什么运动。世界模型没有被重训。五个观测包含四次相邻变化。</p></main></body></html>'''
    (output / 'index.html').write_text(page, encoding='utf-8')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--checkpoint', type=Path, required=True)
    parser.add_argument('--dataset', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--metrics', type=Path, nargs='+', help='Optional analysis metrics.csv files; default: the existing 13 analyzed clips')
    args = parser.parse_args()
    checkpoint, dataset, output = args.checkpoint.resolve(), args.dataset.resolve(), args.output.resolve()
    output.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(2)
    saved = torch.load(checkpoint, map_location='cpu', weights_only=True)
    if saved['dataset_sha256'] != digest(dataset):
        raise ValueError('Dataset does not match checkpoint')
    strata = construction_diagnostics(dataset, checkpoint, output)
    paths = [ROOT / 'analyses/human_clip_v2_20260922/metrics.csv']
    if args.metrics:
        paths = [path.resolve() for path in args.metrics]
    else:
        for batch in ['scripted_batch_v2_20260922', 'stress_batch_v2_20260922']:
            paths.extend(sorted((ROOT / 'analyses' / batch).glob('*/metrics.csv')))
    clips = {}
    for source in paths:
        name = source.parent.relative_to(ROOT / 'analyses').as_posix().replace('/', '__')
        clips[name] = apply_clip(source, checkpoint, saved['validation_threshold'], output / 'applications' / name)
        print('SCORED', name, clips[name]['motion_scored_windows'], 'windows', flush=True)
    write_json(output / 'application_manifest.json', {'created_utc': datetime.now(timezone.utc).isoformat(),
                'checkpoint_sha256': digest(checkpoint), 'shape_threshold': .1, 'motion_threshold': saved['validation_threshold'],
                'source_analysis_files_unchanged': True, 'clips': clips})
    make_report(checkpoint, dataset, output, clips, strata)
    print('REPORT', output / 'index.html', flush=True)


if __name__ == '__main__':
    main()
