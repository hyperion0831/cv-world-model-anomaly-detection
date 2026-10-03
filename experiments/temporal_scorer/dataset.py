"""Build episode-disjoint five-observation windows and automatic corruptions."""
from __future__ import annotations

import argparse
from collections import Counter
import csv
import hashlib
import json
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
BASE = Path(__file__).resolve().parent
PROTOCOL = json.loads((BASE / 'protocol.json').read_text(encoding='utf-8'))
STATE_COLUMNS = ('cx_px', 'cy_px', 'angle_deg')
KINDS = ('single_position', 'single_angle', 'noise')


def digest(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def write_json(path, value):
    Path(path).write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + '\n', encoding='utf-8')


def truth(value):
    return str(value).strip().lower() in {'true', '1', 'yes'}


def number(value):
    try:
        return float(value)
    except (ValueError, TypeError):
        return float('nan')


def shape_penalty(residual):
    residual = number(residual)
    return int(residual > 0.1) if np.isfinite(residual) else None


def state_quality(row):
    """Identical policy for extracted sources and already analyzed rollouts."""
    values = np.array([number(row.get(k)) for k in STATE_COLUMNS])
    residual = number(row.get('shape_error'))
    area = number(row.get('area', row.get('segmented_area_px')))
    fraction = number(row.get('component_fraction'))
    flags = str(row.get('review_flags', row.get('invalid_reason', '')))
    reasons = []
    if not np.isfinite(values).all():
        reasons.append('missing_pose')
    if not np.isfinite(residual) or residual > 0.2:
        reasons.append('poor_template_fit')
    if not np.isfinite(area) or area < 40:
        reasons.append('too_few_pixels')
    if not np.isfinite(fraction) or fraction < 0.9:
        reasons.append('fragmented_segmentation')
    if truth(row.get('touches_border', False)) or 'touches_image_border' in flags:
        reasons.append('image_border')
    if truth(row.get('possible_occlusion', False)):
        reasons.append('occlusion_cue')
    if 'segmentation_valid' in row and not truth(row['segmentation_valid']):
        reasons.append('invalid_segmentation')
    return not reasons, reasons


def source_windows(rows, require_timestamps=True):
    """Never close gaps or bridge rejected frames. Return windows plus coverage."""
    windows, excluded = [], Counter()
    for end in range(4, len(rows)):
        selected = rows[end - 4:end + 1]
        frames = np.array([int(row['frame']) for row in selected])
        if not np.array_equal(np.diff(frames), [1, 1, 1, 1]):
            excluded['nonconsecutive_frames'] += 1
            continue
        if not all(state_quality(row)[0] for row in selected):
            excluded['unreliable_pose'] += 1
            continue
        states = np.array([[number(row.get(k)) for k in STATE_COLUMNS] for row in selected], dtype=np.float32)
        times = np.array([number(row.get('timestamp_unix')) for row in selected])
        if require_timestamps and (not np.isfinite(times).all() or np.any(np.diff(times) <= 0)):
            excluded['nonincreasing_or_missing_timestamp'] += 1
            continue
        windows.append({'states': states, 'start': int(frames[0]), 'end': int(frames[-1]), 'dt': np.diff(times)})
    return windows, dict(excluded)


def reflected_xy(values):
    folded = np.mod(values, 254.0)
    return np.where(folded <= 127.0, folded, 254.0 - folded)


def corrupt(states, kind, severity, rng):
    levels = PROTOCOL['negative_severities'][severity]
    changed = np.array(states, dtype=np.float32, copy=True)
    if kind == 'single_position':
        frame, axis = int(rng.integers(0, 5)), int(rng.integers(0, 2))
        amount = float(rng.uniform(*levels['single_position_px']) * rng.choice([-1, 1]))
        changed[frame, axis] = reflected_xy(changed[frame, axis] + amount)
    elif kind == 'single_angle':
        frame, axis = int(rng.integers(0, 5)), 2
        amount = float(rng.uniform(*levels['single_angle_deg']) * rng.choice([-1, 1]))
        changed[frame, axis] += amount
    elif kind == 'noise':
        frame, axis, amount = -1, -1, None
        changed[:, :2] = reflected_xy(changed[:, :2] + rng.normal(0, levels['noise_xy_sigma_px'], (5, 2)))
        changed[:, 2] += rng.normal(0, levels['noise_angle_sigma_deg'], 5)
    else:
        raise ValueError(kind)
    changed[:, 2] = (changed[:, 2] + 180) % 360 - 180
    if not np.isfinite(changed).all() or np.array_equal(changed, states):
        raise ValueError('Corruption must produce a finite changed sequence')
    effective_xy = changed[:, :2].astype(float) - np.asarray(states[:, :2], dtype=float)
    effective_angle = (changed[:, 2].astype(float) - np.asarray(states[:, 2], dtype=float) + 180) % 360 - 180
    return changed, {'edited_frame': frame, 'edited_axis': axis, 'signed_amount': amount,
                     'effective_max_xy_delta_px': float(np.linalg.norm(effective_xy, axis=1).max()),
                     'effective_max_wrapped_angle_delta_deg': float(np.abs(effective_angle).max())}


def split_sources(sequences):
    original = sorted([s for s in sequences if s['source_split'] == 'train'], key=lambda s: int(s['episode']))
    heldout = sorted([s for s in sequences if s['source_split'] == 'val'], key=lambda s: int(s['episode']))
    if len(original) != 10 or len(heldout) != 5:
        raise ValueError(f'Protocol expects 10 train-source and 5 val-source episodes, got {len(original)}, {len(heldout)}')
    split = {'train': original[:8], 'validation': original[8:], 'test': heldout}
    identities = [s['source_sha256'] for group in split.values() for s in group]
    if len(set(identities)) != len(identities):
        raise ValueError('Duplicate source content across episode identities')
    return split


def build(manifest_path, output):
    manifest_path, output = Path(manifest_path).resolve(), Path(output).resolve()
    if output.exists():
        raise FileExistsError(f'Preserving existing output: {output}')
    manifest = json.loads(manifest_path.read_text(encoding='utf-8'))
    split = split_sources(manifest['sequences'])
    arrays, metadata, coverage = {}, [], {}
    episode_splits = {}
    for split_index, (split_name, sources) in enumerate(split.items()):
        rng = np.random.default_rng(PROTOCOL['training']['seed'] + split_index * 1000)
        states, labels, groups, kinds, severities, starts = [], [], [], [], [], []
        coverage[split_name] = []
        for source in sources:
            csv_path = ROOT / source['csv']
            if source.get('csv_sha256') and digest(csv_path) != source['csv_sha256']:
                raise ValueError(f'Changed extraction CSV: {csv_path}')
            with csv_path.open(encoding='utf-8-sig', newline='') as stream:
                rows = list(csv.DictReader(stream))
            windows, rejected = source_windows(rows)
            episode_splits[source['sequence_id']] = split_name
            count = len(windows)
            coverage[split_name].append({'sequence_id': source['sequence_id'], 'source_sha256': source['source_sha256'],
                                        'csv_sha256': digest(csv_path), 'frame_count': len(rows),
                                        'valid_frames': sum(state_quality(row)[0] for row in rows),
                                        'candidate_windows': max(0, len(rows) - 4), 'accepted_windows': count,
                                        'excluded_windows': rejected, 'shape_penalty_frames': sum(shape_penalty(r.get('shape_error')) == 1 for r in rows)})
            for i, window in enumerate(windows):
                kind = KINDS[int(rng.integers(0, len(KINDS)))]
                severity = ('moderate', 'large')[int(rng.integers(0, 2))]
                negative, description = corrupt(window['states'], kind, severity, rng)
                for value, label, sample_kind, sample_severity in [(window['states'], 1, 'positive', 'original'), (negative, 0, kind, severity)]:
                    states.append(value); labels.append(label); groups.append(source['sequence_id']); kinds.append(sample_kind)
                    severities.append(sample_severity); starts.append(window['start'])
                    metadata.append({'split': split_name, 'sample_index': len(states) - 1, 'sequence_id': source['sequence_id'],
                                     'source_sha256': source['source_sha256'], 'start_frame': window['start'], 'end_frame': window['end'],
                                     'label': label, 'kind': sample_kind, 'severity': sample_severity,
                                     'dt': window['dt'].tolist(), **(description if not label else {})})
        if not states or sum(labels) < 20:
            raise ValueError(f'Insufficient usable windows for {split_name}: {len(states)} samples')
        arrays.update({split_name + '_states': np.stack(states).astype(np.float32), split_name + '_labels': np.array(labels, dtype=np.float32),
                       split_name + '_groups': np.array(groups), split_name + '_kinds': np.array(kinds),
                       split_name + '_severities': np.array(severities), split_name + '_starts': np.array(starts, dtype=np.int32)})
    output.mkdir(parents=True)
    np.savez_compressed(output / 'dataset.npz', **arrays)
    write_json(output / 'samples.json', metadata)
    summary = {'protocol': PROTOCOL, 'protocol_sha256': digest(BASE / 'protocol.json'),
               'state_manifest': str(manifest_path.relative_to(ROOT)), 'state_manifest_sha256': digest(manifest_path),
               'dataset_sha256': digest(output / 'dataset.npz'), 'builder_sha256': digest(Path(__file__)),
               'split_episodes': episode_splits, 'coverage': coverage,
               'sample_counts': {name: {'original': int(arrays[name + '_labels'].sum()), 'perturbed': int((arrays[name + '_labels'] == 0).sum())} for name in split},
               'human_labels_used': False, 'world_model_run': False}
    write_json(output / 'dataset_manifest.json', summary)
    print(json.dumps(summary['sample_counts'], indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--manifest', type=Path, default=BASE / 'states/manifest.json')
    parser.add_argument('--output', type=Path, default=BASE / 'dataset_v1')
    args = parser.parse_args()
    build(args.manifest, args.output)


if __name__ == '__main__':
    main()
