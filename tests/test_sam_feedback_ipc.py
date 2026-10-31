"""CPU checks for feedback provenance, selected-candidate mapping and IPC cleanup."""
from contextlib import nullcontext
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from mppi.sam_feedback import SamFeedback, _archive_block, _frames, _selected_identity, _worker_request
from experiments.sam3_batch_mosaic.inference import split_mosaic_candidates


def prediction(count):
    # Raw id 0 crosses tile0->tile1 but loses to raw id1 in tile0. Raw id2 is
    # selected in tile1 and crosses tile1->tile2. Test selected identities only.
    masks = np.zeros((3, 384, 384), dtype=bool)
    masks[0, 10:20, 120:136] = True
    masks[1, 20:30, 20:30] = True
    masks[2, 10:20, 250:260] = True
    return split_mosaic_candidates(dict(masks=masks, scores=np.array([.6, .9, .8], np.float32),
                                        boxes_xyxy=np.array([[110, 10, 130, 20], [20, 20, 30, 30],
                                                             [240, 10, 258, 20]], np.float32)), count)


class FakeTorch:
    bfloat16 = "bf16"
    class cuda:
        @staticmethod
        def synchronize():
            pass
    @staticmethod
    def inference_mode():
        return nullcontext()
    @staticmethod
    def autocast(*args, **kwargs):
        return nullcontext()


class FeedbackTests(unittest.TestCase):
    def test_selected_cross_tile_mapping(self):
        local, raw, cross = _selected_identity(prediction(3))
        np.testing.assert_array_equal(local, [1, 0, -1])
        np.testing.assert_array_equal(raw, [1, 2, -1])
        np.testing.assert_array_equal(cross, [False, True, False])

    def test_archive_keeps_every_raw_and_local_candidate(self):
        with tempfile.TemporaryDirectory() as root:
            path = Path(root) / "candidates.npz"
            pred = prediction(3)
            _archive_block(path, pred)
            with np.load(path, allow_pickle=False) as data:
                for group in ("candidates", "raw_candidates"):
                    for index, item in enumerate(pred[group]):
                        for key, value in item.items():
                            np.testing.assert_array_equal(data[f"{group}_{index:03d}_{key}"], value)
            with self.assertRaises(FileExistsError):
                _archive_block(path, pred)

    def test_grouping_and_request_archive(self):
        with tempfile.TemporaryDirectory() as root:
            root = Path(root).resolve()
            out = root / "ten_frames"
            out.mkdir()
            frames = np.zeros((10, 128, 128, 3), np.uint8)
            np.savez_compressed(out / "input.npz", frames=frames)
            calls = []
            def fake_predict(processor, batch, prompt, mode):
                calls.append((len(batch), prompt, mode))
                return prediction(len(batch))
            request = dict(output=str(out), input=str(out / "input.npz"), mode="mosaic", tag=out.name)
            result = _worker_request(request, root, None, FakeTorch, fake_predict)
            self.assertEqual(calls, [(9, "pink object", "mosaic"), (1, "pink object", "mosaic")])
            self.assertEqual(len(result["archive_paths"]), 3)
            with np.load(out / "result.npz", allow_pickle=False) as data:
                self.assertEqual(data["masks"].shape, (10, 128, 128))
                np.testing.assert_array_equal(data["block_ids"], [0] * 9 + [1])
                self.assertTrue(np.isnan(data["scores"][2]))
                self.assertFalse(data["cross_tile"][-1])
            metadata = json.loads((out / "diagnostics.json").read_text())
            self.assertEqual(metadata["blocks"][1]["start_frame"], 9)

    def test_input_contract(self):
        for invalid in (np.zeros((0, 128, 128, 3), np.uint8), np.zeros((1, 128, 128, 3)),
                        np.zeros((1, 64, 64, 3), np.uint8)):
            with self.assertRaises(ValueError):
                _frames(invalid)

    def test_real_pipe_roundtrip_and_shutdown_without_gpu(self):
        # Substitute only the child program: real OS pipes, reader thread,
        # request archives and process shutdown still exercise the client.
        script = '''import json,sys,numpy as np
from pathlib import Path
print(json.dumps({'status':'ready','test_stub':True}),flush=True)
for line in sys.stdin:
 r=json.loads(line)
 if r['command']=='close': break
 out=Path(r['output']); n=len(np.load(r['input'])['frames'])
 np.savez_compressed(out/'result.npz',masks=np.zeros((n,128,128),bool),scores=np.ones(n,np.float32),cross_tile=np.zeros(n,bool))
 (out/'diagnostics.json').write_text('{}')
 print(json.dumps(dict(status='ok',tag=r['tag'],elapsed_s=0.0,diagnostics_json=str(out/'diagnostics.json'),archive_paths=[str(out/'result.npz')])),flush=True)
'''
        original_popen = subprocess.Popen
        def spawn(command, **kwargs):
            return original_popen([sys.executable, "-u", "-c", script], **kwargs)
        with tempfile.TemporaryDirectory() as root:
            root = Path(root)
            (root / "sam3").mkdir()
            (root / "sam3/model_builder.py").write_text("")
            (root / "weights.pt").write_bytes(b"stub")
            with patch("mppi.sam_feedback.subprocess.Popen", side_effect=spawn):
                with SamFeedback(sys.executable, root, root / "weights.pt", root / "feedback", timeout_s=10) as client:
                    result = client.predict(np.zeros((2, 128, 128, 3), np.uint8), tag="roundtrip")
                    self.assertEqual(result["masks"].shape, (2, 128, 128))
                    with self.assertRaises(FileExistsError):
                        client.predict(np.zeros((1, 128, 128, 3), np.uint8), tag="roundtrip")
                    process = client._process
                self.assertEqual(process.returncode, 0)
                self.assertFalse(client._reader.is_alive())
                client.close()


if __name__ == "__main__":
    unittest.main()
