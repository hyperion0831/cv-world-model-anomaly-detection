"""SAM 3 single-image, true batch, and 3x3 mosaic adapters.

The caller owns inference_mode/autocast, CUDA synchronization, and timing.
All returned arrays are on CPU. This module never loads a model or starts a run.
The batch path follows SAM3Image.forward's image/text/FindStage grounding route,
using Sam3Processor's transforms and postprocessing so batch size is the change.
"""

from __future__ import annotations

import numpy as np
from PIL import Image


def _validate_frames(frames):
    frames = np.asarray(frames)
    if frames.dtype != np.uint8 or frames.ndim != 4 or frames.shape[1:] != (128, 128, 3):
        raise ValueError("Expected uint8 RGB frames shaped (N,128,128,3)")
    if len(frames) == 0:
        raise ValueError("At least one frame is required")
    return frames


def pack_mosaic(frames):
    """Row-major 3x3 tiles. Unused tiles are zero RGB; no interpolation here."""
    frames = _validate_frames(frames)
    if len(frames) > 9:
        raise ValueError("A 3x3 mosaic accepts at most nine frames")
    canvas = np.zeros((384, 384, 3), dtype=np.uint8)
    for index, frame in enumerate(frames):
        row, col = divmod(index, 3)
        canvas[row * 128:(row + 1) * 128, col * 128:(col + 1) * 128] = frame
    return canvas


def _numpy(tensor, dtype):
    # Float conversion is needed because NumPy has no native bfloat16 dtype.
    value = tensor.detach()
    if np.issubdtype(np.dtype(dtype), np.floating):
        value = value.float()
    return value.cpu().numpy().astype(dtype, copy=False)


def _from_processor_state(state):
    return {
        "masks": _numpy(state["masks"][:, 0], bool),
        "scores": _numpy(state["scores"], np.float32),
        "boxes_xyxy": _numpy(state["boxes"], np.float32),
    }


def _select(candidates):
    masks = np.zeros((len(candidates), 128, 128), dtype=bool)
    scores = np.full(len(candidates), np.nan, dtype=np.float32)
    selected = []
    for index, item in enumerate(candidates):
        if len(item["scores"]):
            choice = int(np.argmax(item["scores"]))
            masks[index] = item["masks"][choice]
            scores[index] = item["scores"][choice]
            selected.append(choice)
        else:
            selected.append(-1)
    return masks, scores, selected


def split_mosaic_candidates(raw, valid_count):
    """Assign each instance once by predicted-box center, then crop its tile.

    All threshold-surviving full-canvas masks are preserved in raw_candidates.
    Instances assigned to padding or outside the canvas are recorded, not moved
    to another tile. Cross-tile masks are not silently repaired or unioned.
    """
    if not 1 <= valid_count <= 9:
        raise ValueError("valid_count must be in [1,9]")
    masks = np.asarray(raw["masks"], dtype=bool)
    scores = np.asarray(raw["scores"], dtype=np.float32)
    boxes = np.asarray(raw["boxes_xyxy"], dtype=np.float32)
    if masks.shape != (len(scores), 384, 384) or boxes.shape != (len(scores), 4):
        raise ValueError("Mosaic candidates must have 384x384 masks and K boxes/scores")
    centers = (boxes[:, :2] + boxes[:, 2:]) * 0.5
    valid_centers = np.isfinite(centers).all(axis=1)
    valid_centers &= ((centers >= 0) & (centers < 384)).all(axis=1)
    tiles = np.full(len(scores), -1, dtype=np.int64)
    coords = np.floor(centers[valid_centers] / 128).astype(np.int64)
    tiles[valid_centers] = coords[:, 1] * 3 + coords[:, 0]
    pixel_counts = masks.reshape(-1, 3, 128, 3, 128).sum(axis=(2, 4)).reshape(-1, 9)
    mapping = []
    for index, tile in enumerate(tiles):
        occupied = np.flatnonzero(pixel_counts[index]).tolist()
        outside = int(pixel_counts[index].sum())
        if tile >= 0:
            outside -= int(pixel_counts[index, tile])
        mapping.append({
            "candidate_id": index,
            "assigned_tile": int(tile),
            "assigned_frame": int(tile) if 0 <= tile < valid_count else None,
            "assigned_to_padding": bool(tile >= valid_count),
            "box_center_xy": [float(value) if np.isfinite(value) else None for value in centers[index]],
            "occupied_tiles": occupied,
            "tile_foreground_pixels": pixel_counts[index].tolist(),
            "cross_tile": len(occupied) > 1,
            "pixels_outside_assigned_tile": outside,
        })
    candidates = []
    for tile in range(valid_count):
        row, col = divmod(tile, 3)
        ids = np.flatnonzero(tiles == tile)
        offset = np.array([col * 128, row * 128, col * 128, row * 128], dtype=np.float32)
        candidates.append({
            "masks": masks[ids, row * 128:(row + 1) * 128, col * 128:(col + 1) * 128].copy(),
            "scores": scores[ids].copy(),
            # Local boxes remain unclipped so boundary crossing is observable.
            "boxes_xyxy": boxes[ids] - offset,
            "raw_candidate_ids": ids,
        })
    selected_masks, selected_scores, selected = _select(candidates)
    return {
        "masks": selected_masks,
        "scores": selected_scores,
        "candidates": candidates,
        "raw_candidates": [raw],
        "global_candidates": {**raw, "tile_id": tiles},
        "metadata": {
            "mode": "mosaic",
            "valid_frames": valid_count,
            "grid_shape": [3, 3],
            "tile_shape": [128, 128],
            "canvas_shape": [384, 384],
            "padding_tile_count": 9 - valid_count,
            "candidate_mapping": mapping,
            "cross_tile_candidate_count": sum(item["cross_tile"] for item in mapping),
            "outside_assigned_tile_candidate_count": sum(item["pixels_outside_assigned_tile"] > 0 for item in mapping),
            "padding_candidate_count": int(np.count_nonzero(tiles >= valid_count)),
            "outside_canvas_center_candidate_count": int(np.count_nonzero(tiles < 0)),
            "selected_candidate_indices": selected,
            "selected_raw_candidate_ids": [int(candidates[i]["raw_candidate_ids"][j]) if j >= 0 else -1
                                           for i, j in enumerate(selected)],
        },
    }


def _batch_candidates(processor, frames, prompt):
    # Lazy imports keep layout validation independent of torch/CUDA/SAM3.
    import torch
    from sam3.model import box_ops
    from sam3.model.data_misc import FindStage, interpolate

    count = len(frames)
    state = processor.set_image_batch([Image.fromarray(frame) for frame in frames])
    # Re-encode each request. No text-feature cache or cross-call image cache.
    state["backbone_out"].update(
        processor.model.backbone.forward_text([prompt] * count, device=processor.device)
    )
    ids = torch.arange(count, device=processor.device, dtype=torch.long)
    find_stage = FindStage(
        img_ids=ids,
        text_ids=ids,
        input_boxes=None,
        input_boxes_mask=None,
        input_boxes_label=None,
        input_points=None,
        input_points_mask=None,
    )
    output = processor.model.forward_grounding(
        backbone_out=state["backbone_out"],
        find_input=find_stage,
        geometric_prompt=processor.model._get_dummy_prompt(num_prompts=count),
        find_target=None,
    )
    probabilities = (
        output["pred_logits"].sigmoid()
        * output["presence_logit_dec"].sigmoid().unsqueeze(1)
    ).squeeze(-1)
    if probabilities.shape[0] != count or probabilities.ndim != 2:
        raise RuntimeError(f"Unexpected batched score shape: {probabilities.shape}")
    keep = probabilities > processor.confidence_threshold
    kept_scores = probabilities[keep]
    kept_logits = output["pred_masks"][keep]
    kept_boxes = box_ops.box_cxcywh_to_xyxy(output["pred_boxes"][keep]) * 128
    if kept_logits.shape[0]:
        kept_masks = interpolate(kept_logits.unsqueeze(1), (128, 128), mode="bilinear",
                                 align_corners=False).sigmoid() > 0.5
        masks = _numpy(kept_masks[:, 0], bool)
    else:
        masks = np.empty((0, 128, 128), dtype=bool)
    scores = _numpy(kept_scores, np.float32)
    boxes = _numpy(kept_boxes, np.float32)
    keep_cpu = _numpy(keep, bool)
    candidates, offset = [], 0
    for index in range(count):
        number = int(keep_cpu[index].sum())
        candidates.append({
            "masks": masks[offset:offset + number],
            "scores": scores[offset:offset + number],
            "boxes_xyxy": boxes[offset:offset + number],
            "raw_query_ids": np.flatnonzero(keep_cpu[index]),
        })
        offset += number
    return candidates


def predict(processor, frames, prompt, mode):
    """Return selected masks and every candidate above the fixed 0.5 threshold.

    Modes: single accepts exactly one frame; batch accepts one or more frames;
    mosaic accepts up to nine frames. The batch path makes one image-encoder
    call, one text-encoder call, and one batched grounding call.
    """
    frames = _validate_frames(frames)
    if float(processor.confidence_threshold) != 0.5:
        raise ValueError("This comparison fixes confidence_threshold=0.5")
    if mode == "single":
        if len(frames) != 1:
            raise ValueError("single mode requires one frame")
        state = processor.set_image(Image.fromarray(frames[0]))
        state = processor.set_text_prompt(prompt=prompt, state=state)
        candidates = [_from_processor_state(state)]
    elif mode == "batch":
        candidates = _batch_candidates(processor, frames, prompt)
    elif mode == "mosaic":
        state = processor.set_image(Image.fromarray(pack_mosaic(frames)))
        state = processor.set_text_prompt(prompt=prompt, state=state)
        result = split_mosaic_candidates(_from_processor_state(state), len(frames))
        result["metadata"].update(_common_metadata(processor, prompt))
        return result
    else:
        raise ValueError(f"Unknown mode: {mode}")
    masks, scores, selected = _select(candidates)
    return {
        "masks": masks,
        "scores": scores,
        "candidates": candidates,
        "raw_candidates": candidates,
        "global_candidates": {
            "masks": np.concatenate([item["masks"] for item in candidates], axis=0),
            "scores": np.concatenate([item["scores"] for item in candidates]),
            "boxes_xyxy": np.concatenate([item["boxes_xyxy"] for item in candidates], axis=0),
            "tile_id": np.repeat(np.arange(len(frames), dtype=np.int64),
                                 [len(item["scores"]) for item in candidates]),
        },
        "metadata": {
            **_common_metadata(processor, prompt),
            "mode": mode,
            "valid_frames": len(frames),
            "selected_candidate_indices": selected,
            "cross_tile_candidate_count": 0,
            "image_encoder_calls": 1,
            "text_encoder_calls": 1,
            "grounding_calls": 1,
            "text_batch_size": len(frames) if mode == "batch" else 1,
        },
    }


def _common_metadata(processor, prompt):
    return {
        "prompt": prompt,
        "confidence_threshold": float(processor.confidence_threshold),
        "mask_probability_threshold": 0.5,
        "internal_resolution": int(processor.resolution),
        "candidate_scope": "all instances with class_probability * presence_probability > 0.5",
        "selection": "highest confidence per frame; no largest-component cleanup",
        "image_encoder_calls": 1,
        "text_encoder_calls": 1,
        "grounding_calls": 1,
        "text_batch_size": 1,
    }
