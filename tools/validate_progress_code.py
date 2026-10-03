"""Check an unpacked progress package; keep every command and output outside it."""
from __future__ import annotations

import argparse
import csv
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys

import numpy as np


def rows(path):
    with Path(path).open(encoding='utf-8-sig', newline='') as stream:
        return list(csv.DictReader(stream))


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def json_read(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def compare_csv(expected, actual, float_columns, tolerance=2e-6):
    left, right = rows(expected), rows(actual)
    assert len(left) == len(right), (expected, len(left), len(right))
    differences = {key: 0.0 for key in float_columns}
    for old, new in zip(left, right):
        assert old.keys() == new.keys(), (expected, old.keys(), new.keys())
        for key in old:
            if key in float_columns and old[key] and new[key]:
                a, b = float(old[key]), float(new[key])
                assert np.isclose(a, b, atol=tolerance, rtol=0, equal_nan=True), (expected, key, a, b)
                if np.isfinite(a) and np.isfinite(b):
                    differences[key] = max(differences[key], abs(a - b))
            else:
                assert old[key] == new[key], (expected, key, old[key], new[key])
    return {'rows': len(left), 'max_abs_differences': differences}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--package', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--real-source', type=Path, help='Optional pinned real episode to check the official-camera extraction path')
    args = parser.parse_args()
    package, output = args.package.resolve(), args.output.resolve()
    assert not output.is_relative_to(package), 'Validation outputs must stay outside the package'
    output.mkdir(parents=True, exist_ok=False)
    code, data = package / '05_代码', package / '04_实验数据'
    before = {p.relative_to(package).as_posix(): digest(p) for p in package.rglob('*') if p.is_file()}
    results = {'started_utc': datetime.now(timezone.utc).isoformat(), 'status': 'running',
               'package': str(package), 'device': 'cpu', 'commands': [], 'checks': {}}
    env = os.environ.copy()
    env.update(CUDA_VISIBLE_DEVICES='', PYTHONDONTWRITEBYTECODE='1', PYTHONUTF8='1',
               OMP_NUM_THREADS='2', OPENBLAS_NUM_THREADS='2', MKL_NUM_THREADS='2', NUMEXPR_NUM_THREADS='2')
    env.pop('PYTHONPATH', None)

    def run(name, arguments, expected_exit=0):
        command = [sys.executable, '-X', 'utf8', '-B', *map(str, arguments)]
        entry = {'name': name, 'command': command, 'cwd': str(output),
                 'started_utc': datetime.now(timezone.utc).isoformat(),
                 'stdout': name + '.stdout.log', 'stderr': name + '.stderr.log'}
        results['commands'].append(entry)
        print('CHECK', name, flush=True)
        try:
            with (output / entry['stdout']).open('w', encoding='utf-8') as stdout, (output / entry['stderr']).open('w', encoding='utf-8') as stderr:
                process = subprocess.run(command, cwd=output, env=env, stdout=stdout, stderr=stderr, timeout=900)
            entry['exit_status'] = process.returncode
        except Exception as error:
            entry.update(exit_status=None, error=repr(error))
            raise
        finally:
            entry['finished_utc'] = datetime.now(timezone.utc).isoformat()
        assert process.returncode == expected_exit, (name, process.returncode, entry['stderr'])

    try:
        for name in ('test_dataset.py', 'test_model.py'):
            run(name.removesuffix('.py'), [code / 'experiments/temporal_scorer' / name])
        run('training_help', [code / 'run.py', 'train', '--help'])
        run('rebuild', [code / 'run.py', 'rebuild-data', '--output', output / 'rebuilt'])
        with np.load(data / 'samples/dataset.npz', allow_pickle=False) as old, np.load(output / 'rebuilt/dataset.npz', allow_pickle=False) as new:
            assert set(old.files) == set(new.files)
            for key in old.files:
                np.testing.assert_array_equal(old[key], new[key], err_msg=key)
            results['checks']['dataset_arrays_exact'] = len(old.files)
        assert json_read(data / 'samples/samples.json') == json_read(output / 'rebuilt/samples.json')
        results['checks']['sample_metadata_exact'] = True
        run('evaluate', [code / 'run.py', 'evaluate', '--output', output / 'evaluation'])
        # Cross-device comparison only: the original predictions used CUDA.
        # Keep class decisions exact and record the observed maximum deviation.
        results['checks']['test_predictions'] = compare_csv(data / 'results/test_predictions.csv', output / 'evaluation/test_predictions.csv', ['consistency_score', 'baseline_score'], tolerance=2e-5)
        current = json_read(output / 'evaluation/evaluation.json')
        saved = json_read(data / 'results/evaluation.json')
        for method in ('network', 'baseline'):
            assert current[method]['test']['balanced_accuracy'] == saved[method]['test']['balanced_accuracy']
            assert current[method]['test']['threshold'] == saved[method]['test']['threshold']
        results['checks']['test_balanced_accuracy_and_thresholds_exact'] = True
        results['checks']['validation_balanced_accuracy'] = {
            m: {'original': saved[m]['validation']['balanced_accuracy'], 'cpu_recheck': current[m]['validation']['balanced_accuracy']}
            for m in ('network', 'baseline')}
        run('score_all', [code / 'run.py', 'score', '--all-clips', '--output', output / 'scores'])
        checks = {}
        for folder in sorted((data / 'generated_scores').iterdir()):
            if not folder.is_dir():
                continue
            checks[folder.name] = compare_csv(folder / 'frame_scores.csv', output / 'scores' / folder.name / 'frame_scores.csv', ['shape_residual', 'motion_score', 'motion_penalty'])
        assert len(checks) == 13
        results['checks']['generated_clips'] = checks
        run('extract_demo', [code / 'run.py', 'extract-demo', '--output', output / 'extracted'])
        demo = data / 'generated_scores/scripted_batch_v2_20260922__ep0_s42_left_horizontal'
        old, new = rows(demo / 'metrics.csv'), rows(output / 'extracted/metrics.csv')
        assert len(old) == len(new) == 91
        columns = ('cx_px', 'cy_px', 'angle_deg', 'shape_error', 'segmented_area_px', 'component_fraction')
        maxima = {}
        for key in columns:
            a, b = np.array([float(row[key]) for row in old]), np.array([float(row[key]) for row in new])
            np.testing.assert_allclose(a, b, atol=1e-7, rtol=0, err_msg=key)
            maxima[key] = float(np.max(np.abs(a-b)))
        assert [r['possible_occlusion'] for r in old] == [r['possible_occlusion'] for r in new]
        results['checks']['cv_demo'] = {'frames': len(new), 'max_abs_differences': maxima, 'occlusion_flags_exact': True}
        run('score_extracted', [code / 'run.py', 'score', '--metrics', output / 'extracted/metrics.csv', '--output', output / 'extracted_scores'])
        actual = list((output / 'extracted_scores').glob('*/frame_scores.csv'))
        assert len(actual) == 1
        results['checks']['cv_to_score'] = compare_csv(demo / 'frame_scores.csv', actual[0], ['shape_residual', 'motion_score', 'motion_penalty'])
        if args.real_source:
            source = args.real_source.resolve()
            specs = json_read(code / 'config/official_sources.json')['sequences']
            identity = next(item for item in specs if item['source_sha256'] == digest(source))
            run('extract_real', [code / 'run.py', 'extract-real', '--input', source, '--output', output / 'real_extracted'])
            results['checks']['cv_real'] = compare_csv(
                data / 'poses' / (identity['sequence_id'] + '.csv'), output / 'real_extracted/states.csv',
                ['timestamp_unix', 'cx_px', 'cy_px', 'angle_deg', 'shape_error', 'area', 'component_fraction'])
        run('protect_existing_output', [code / 'run.py', 'evaluate', '--output', output / 'evaluation'], expected_exit=1)
        run('protect_original_data', [code / 'run.py', 'evaluate', '--output', data / 'should_not_exist'], expected_exit=1)
        assert not (data / 'should_not_exist').exists()
        assert before == {p.relative_to(package).as_posix(): digest(p) for p in package.rglob('*') if p.is_file()}
        results['checks']['input_package_unchanged'] = True
        results['checks']['original_weights_and_data_protected'] = True
        results['training_executed'] = False
        results['status'] = 'passed'
    except Exception as error:
        results['status'] = 'failed'
        results['error'] = repr(error)
        raise
    finally:
        results['finished_utc'] = datetime.now(timezone.utc).isoformat()
        (output / 'validation.json').write_text(json.dumps(results, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
        print(json.dumps({'status': results['status'], 'validation': str(output / 'validation.json'), 'error': results.get('error')}, ensure_ascii=False), flush=True)


if __name__ == '__main__':
    main()
