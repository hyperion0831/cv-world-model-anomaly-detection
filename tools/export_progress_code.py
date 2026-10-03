"""Export runnable scoring code without copying private records or changing runs."""
from __future__ import annotations

import argparse
import ast
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import shutil

ROOT = Path(__file__).resolve().parents[1]
SCORER = ROOT / 'experiments/temporal_scorer'
SOURCE_FILES = [f'experiments/temporal_scorer/{name}' for name in (
    'dataset.py', 'model.py', 'train.py', 'score.py', 'extract_states.py',
    'fetch_sources.py', 'test_dataset.py', 'test_model.py',
)] + [f'shape_analysis/{name}' for name in (
    '__init__.py', 'geometry.py', 'segmentation.py', 'metrics_v2.py', 'analyze.py',
)]
EXAMPLE = ROOT / 'experiments/scripted_rollouts/runs/ep0_s42_left_horizontal/capture/20260922T055729_1589c3/trajectory.hdf5'


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8-sig'))


def write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')


def export_code(output: Path, validation: Path):
    output, validation = output.resolve(), validation.resolve()
    if output.exists() or validation.exists():
        raise FileExistsError('Choose a new code export and receipt location')
    if validation.is_relative_to(output):
        raise ValueError('Keep internal receipts outside the public code folder')
    output.mkdir(parents=True)
    records = []

    def copy(source, target):
        destination = output / target
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(source, destination)
        records.append({'path': target, 'source': source.relative_to(ROOT).as_posix(),
                        'source_sha256': sha(source), 'sha256': sha(destination), 'adaptations': []})

    for name in SOURCE_FILES:
        copy(ROOT / name, name)
    for name in ('run.py', 'README.md', 'requirements.txt'):
        copy(ROOT / 'tools/progress_code' / name, name)

    # The old HTML's next-step paragraph predates the current no-label plan.
    # Change this presentation text only; the CV computations stay identical.
    analyzed = output / 'shape_analysis/analyze.py'
    original = analyzed.read_text(encoding='utf-8')
    old = '下一步：检查接触遮挡导致的位姿缺失，再检查运动评分的负样本设置。当前没有人工标注。'
    new = '下一步：检查接触遮挡导致的位置和角度缺失，再检查运动评分的负样本设置。当前没有人工标注。'
    assert original.count(old) == 1
    assert original.count('CV COURSE PROJECT / FIRST VISUAL BASELINE') == 1
    updated = original.replace(old, new).replace('CV COURSE PROJECT / FIRST VISUAL BASELINE', 'CV COURSE PROJECT / SHAPE ANALYSIS')
    analyzed.write_text(updated, encoding='utf-8', newline='\n')
    row = next(r for r in records if r['path'] == 'shape_analysis/analyze.py')
    row.update(sha256=sha(analyzed), adaptations=['Updated HTML project title and next-step paragraph; no algorithm changes'])

    protocol = read(SCORER / 'protocol.json')
    protocol['shape_penalty']['meaning'] = 'Project heuristic, not a validated physical-deformation label'
    write(output / 'experiments/temporal_scorer/protocol.json', protocol)
    template = read(ROOT / 'analyses/first_baseline_20260922/template.json')
    template['reference_recording'] = 'separate_generated_reference_recording_not_included'
    write(output / 'config/template.json', template)

    original_states = read(SCORER / 'states/manifest.json')
    sequences = []
    for item in original_states['sequences']:
        source = ROOT / item['csv']
        row = {key: item[key] for key in ('sequence_id', 'source_split', 'episode', 'source_sha256',
                                         'source_repository', 'source_revision', 'csv_sha256')}
        assert sha(source) == item['csv_sha256']
        row['csv'] = '../04_实验数据/poses/' + source.name
        sequences.append(row)
    write(output / 'config/state_sources.json', {'sequences': sequences})

    sources = read(SCORER / 'data/source_manifest.json')
    keys = ('sequence_id', 'source_split', 'episode', 'source_sha256', 'size_bytes',
            'source_repository', 'source_revision', 'source_path', 'source_url')
    write(output / 'config/official_sources.json', {
        'repository': sources['repository'], 'revision': sources['revision'],
        'included_in_package': False,
        'sequences': [{key: item[key] for key in keys} for item in sources['sequences']],
    })
    copy(EXAMPLE, 'examples/left_push.hdf5')
    for file in output.rglob('*.py'):
        ast.parse(file.read_text(encoding='utf-8-sig'), filename=str(file))
    for file in output.rglob('*'):
        if file.suffix in ('.py', '.json', '.md', '.txt'):
            text = file.read_text(encoding='utf-8-sig').lower()
            assert not any(word in text for word in ('队友', '艺如', 'yiru', 'teammate')), file
            assert 'd:\\life in nyu' not in text, file
    assert all(sha(ROOT / r['source']) == r['source_sha256'] for r in records)
    report = {'status': 'passed', 'created_utc': datetime.now(timezone.utc).isoformat(),
              'output': str(output), 'files': sorted(p.relative_to(output).as_posix() for p in output.rglob('*') if p.is_file()),
              'source_copies': records,
              'configuration_adaptations': ['Relative CSV paths', 'Removed a local template-reference path',
                                           'Removed personal attribution from protocol text; all parameter values unchanged'],
              'original_sources_unchanged': True, 'training_or_inference': False}
    write(validation, report)
    print(json.dumps({'status': report['status'], 'files': len(report['files']), 'output': str(output)}, ensure_ascii=False))
    return report


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--validation', type=Path, required=True)
    args = parser.parse_args()
    export_code(args.output, args.validation)
