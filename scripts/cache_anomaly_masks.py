"""Cache real RGB and SAM masks, selecting initial references by fixed order.

Each request, rejected reference and quality measurement is preserved. The
reference selection does not use detector predictions or generated outcomes.
"""
from __future__ import annotations
import argparse
from dataclasses import asdict
import hashlib
import json
from pathlib import Path
import sys
import time
import h5py
import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
from mppi.pose import crop_resize
from mppi.sam_feedback import SamFeedback
from mppi.shape_feedback import ShapeFeedback, ShapeFeedbackConfig


def save(path, obj):
    with Path(path).open('x', encoding='utf-8') as f:
        json.dump(obj, f, ensure_ascii=False, indent=2, allow_nan=False)


def digest(path):
    with Path(path).open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--sources', type=Path, required=True)
    p.add_argument('--sam-config', type=Path, required=True)
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--frames', type=int, default=200)
    args = p.parse_args()
    sources = json.loads(args.sources.read_text(encoding='utf-8'))['sources']
    config = json.loads(args.sam_config.read_text(encoding='utf-8-sig'))
    out = args.out.resolve(); out.mkdir(parents=True, exist_ok=False)
    save(out/'protocol.json', dict(sources=sources, source_manifest_sha256=digest(args.sources),
         frames=args.frames, reference_candidates=[9,29,49,79], inference_mode='single',
         script_sha256=digest(__file__), shape_config=asdict(ShapeFeedbackConfig())))
    results = []
    with SamFeedback(config['sam_python'], config['sam_source'], config['sam_checkpoint'], out/'sam') as sam:
        save(out/'sam_provenance.json', sam.ready)
        assert sam.ready['source_commit'] == config['expected_sam_commit']
        assert sam.ready['checkpoint_sha256'] == config['expected_sam_sha256']
        assert not sam.ready['source_dirty']
        for source in sources:
            started = time.perf_counter()
            sid = source['source_id']; folder = out/sid; folder.mkdir()
            with h5py.File(source['source_hdf5'], 'r') as f:
                ds = f['obs/images/camera_1_color']
                rgb = np.stack([crop_resize(np.asarray(ds[i])) for i in range(min(args.frames, len(ds)))])
                timestamps = np.asarray(f['timestamp'][:len(rgb)])
            np.save(folder/'rgb.npy', rgb)
            attempts = []; selected = None
            for frame in (9,29,49,79):
                if frame >= len(rgb): continue
                response = sam.predict(rgb[frame:frame+1], 'single', f'{sid}_ref{frame}')
                mask = response['masks'][0]
                if mask.sum() < 40:
                    attempts.append(dict(frame=frame, accepted=False, reason='missing_or_small_mask'))
                    continue
                scorer = ShapeFeedback(mask, reference_rgb=rgb[frame])
                row, _ = scorer.measure(rgb[frame], mask, float(response['scores'][0]),
                                        cross_tile=bool(response['cross_tile'][0]))
                attempts.append(dict(frame=frame, accepted=bool(row['valid']), metrics=row))
                if row['valid']:
                    selected = frame
                    break
            save(folder/'reference_attempts.json', attempts)
            if selected is None:
                results.append(dict(**source, status='reference_failed'))
                print(json.dumps(results[-1]), flush=True)
                continue
            np.save(folder/'reference_mask.npy', mask)
            masks = []; rows = []
            for first in range(0, len(rgb), 16):
                chunk = rgb[first:first+16]
                response = sam.predict(chunk, 'single', f'{sid}_real{first:04d}')
                masks.extend(response['masks'])
                for j, image in enumerate(chunk):
                    row, _ = scorer.measure(image, response['masks'][j], float(response['scores'][j]),
                                            cross_tile=bool(response['cross_tile'][j]))
                    rows.append(dict(frame=first+j, **row))
                print(json.dumps(dict(source=sid, processed=min(first+16,len(rgb)), total=len(rgb))), flush=True)
            np.savez_compressed(folder/'frames.npz', rgb=rgb, masks=np.stack(masks),
                valid=np.array([r['valid'] for r in rows]),
                residuals=np.array([np.nan if r['residual'] is None else r['residual'] for r in rows]),
                gains=np.array([np.nan if r['gain'] is None else r['gain'] for r in rows]),
                frame_indices=np.arange(len(rgb)), timestamps=timestamps, reference_mask=mask)
            save(folder/'frame_scores.json', rows)
            result = dict(**source, status='complete', real_cache=str(folder/'frames.npz'),
                          reference_mask=str(folder/'reference_mask.npy'), source_end_frame=selected,
                          valid_frames=sum(r['valid'] for r in rows), frames=len(rgb),
                          cache_sha256=digest(folder/'frames.npz'), elapsed_s=time.perf_counter()-started)
            save(folder/'summary.json', result); results.append(result)
            print(json.dumps(result), flush=True)
    save(out/'manifest.json', dict(sources=results))


if __name__ == '__main__':
    main()
