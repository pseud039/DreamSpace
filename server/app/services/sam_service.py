"""
SAM 2 segmentation service.

Takes YOLO bounding boxes as prompts → returns pixel masks per object.
This gives us exact object boundaries, true floor area coverage,
and pixel-accurate gap measurements between furniture.

Local mode:  requires SAM 2 installed + checkpoint downloaded
             pip install git+https://github.com/facebookresearch/segment-anything-2.git
             Download: https://dl.fbaipublicfiles.com/segment_anything_2/sam2_hiera_large.pt

Replicate:   uses meta/sam-2 on Replicate — no GPU, no install
             ~$0.003 per image
"""

import io
import base64
import numpy as np
from PIL import Image
from app.config.settings import settings


def segment_objects(image_bytes: bytes, detections: list) -> list:
    """
    For each YOLO detection, run SAM 2 to get a precise pixel mask.

    Returns enriched detections list — each item gains:
    {
      "mask_area_px": int,       # actual object pixel area (not bbox area)
      "mask_coverage": float,    # fraction of image covered by this object
      "precise_bbox": [x1,y1,x2,y2],  # tight bbox from mask (more accurate)
      "floor_contact": bool,     # whether object touches bottom 30% of image
    }
    """
    if not detections:
        return detections

    if settings.use_replicate:
        return _segment_via_replicate(image_bytes, detections)
    else:
        return _segment_local(image_bytes, detections)


def _segment_local(image_bytes: bytes, detections: list) -> list:
    """Run SAM 2 locally."""
    import torch
    from sam2.build_sam import build_sam2
    from sam2.sam2_image_predictor import SAM2ImagePredictor

    img = Image.open(io.BytesIO(image_bytes)).convert("RGB")
    img_np = np.array(img)
    H, W = img_np.shape[:2]

    device = "cuda" if torch.cuda.is_available() else "cpu"
    sam2 = build_sam2("sam2_hiera_large.yaml", "sam2_hiera_large.pt", device=device)
    predictor = SAM2ImagePredictor(sam2)
    predictor.set_image(img_np)

    enriched = []
    for det in detections:
        x1, y1, x2, y2 = det["bbox"]
        bbox_prompt = np.array([[x1, y1, x2, y2]])

        masks, scores, _ = predictor.predict(
            box=bbox_prompt,
            multimask_output=False,
        )

        best_mask = masks[0]  # shape: (H, W) bool
        enriched.append(_enrich_detection(det, best_mask, W, H))

    return enriched


def _segment_via_replicate(image_bytes: bytes, detections: list) -> list:
    """
    Run SAM 2 on Replicate.
    Sends one API call per object — batches of >10 objects may be slow.
    For large rooms, filter to top-8 highest-confidence detections first.
    """
    import replicate

    img = Image.open(io.BytesIO(image_bytes)).convert("RGB")
    W, H = img.size
    b64 = base64.b64encode(image_bytes).decode("utf-8")
    data_uri = f"data:image/jpeg;base64,{b64}"

    enriched = []
    for det in detections:
        x1, y1, x2, y2 = det["bbox"]

        try:
            output = replicate.run(
                "meta/sam-2",
                input={
                    "image": data_uri,
                    "box_prompt": f"{x1},{y1},{x2},{y2}",
                    "multimask_output": False,
                }
            )
            # Replicate SAM 2 returns mask as PNG data URI
            mask_np = _decode_mask_png(output, W, H)
            enriched.append(_enrich_detection(det, mask_np, W, H))
        except Exception:
            # If SAM fails for one object, fall back to bbox-based approximation
            enriched.append(_bbox_fallback(det, W, H))

    return enriched


def _decode_mask_png(output, W: int, H: int) -> np.ndarray:
    """Decode SAM 2 Replicate mask output (PNG data URI or URL) to bool array."""
    import urllib.request

    if isinstance(output, str) and output.startswith("data:image"):
        b64_data = output.split(",")[1]
        mask_bytes = base64.b64decode(b64_data)
    elif isinstance(output, str) and output.startswith("http"):
        with urllib.request.urlopen(output) as resp:
            mask_bytes = resp.read()
    else:
        # Fallback: return empty mask
        return np.zeros((H, W), dtype=bool)

    mask_img = Image.open(io.BytesIO(mask_bytes)).convert("L").resize((W, H))
    return np.array(mask_img) > 128


def _enrich_detection(det: dict, mask: np.ndarray, W: int, H: int) -> dict:
    """Compute spatial metrics from a boolean pixel mask."""
    mask_area_px = int(np.sum(mask))

    # Tight bounding box from mask
    rows = np.any(mask, axis=1)
    cols = np.any(mask, axis=0)
    if rows.any() and cols.any():
        rmin, rmax = np.where(rows)[0][[0, -1]]
        cmin, cmax = np.where(cols)[0][[0, -1]]
        precise_bbox = [int(cmin), int(rmin), int(cmax), int(rmax)]
    else:
        precise_bbox = det["bbox"]

    # Floor contact: does the object extend into the bottom 30% of the image?
    floor_threshold = int(H * 0.70)
    floor_contact = bool(np.any(mask[floor_threshold:, :]))

    enriched = det.copy()
    enriched.update({
        "mask_area_px": mask_area_px,
        "mask_coverage": round(mask_area_px / (W * H), 4),
        "precise_bbox": precise_bbox,
        "floor_contact": floor_contact,
        "normalized": {
            **det["normalized"],
            "mask_area": round(mask_area_px / (W * H), 4),
        }
    })
    return enriched


def _bbox_fallback(det: dict, W: int, H: int) -> dict:
    """When SAM fails, estimate mask from bounding box (80% fill assumption)."""
    x1, y1, x2, y2 = det["bbox"]
    bbox_area = (x2 - x1) * (y2 - y1)
    estimated_mask_area = int(bbox_area * 0.80)
    floor_threshold = H * 0.70

    enriched = det.copy()
    enriched.update({
        "mask_area_px": estimated_mask_area,
        "mask_coverage": round(estimated_mask_area / (W * H), 4),
        "precise_bbox": det["bbox"],
        "floor_contact": y2 > floor_threshold,
        "normalized": {
            **det["normalized"],
            "mask_area": round(estimated_mask_area / (W * H), 4),
        }
    })
    return enriched

