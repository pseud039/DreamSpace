import io
import numpy as np
from PIL import Image
from app.config.settings import settings


def segment_objects(image_bytes: bytes, detections: list) -> list:
    if not detections:
        return detections
    if settings.use_replicate:
        # replicate path unchanged — add back later if needed
        return [_bbox_fallback(det, *Image.open(io.BytesIO(image_bytes)).size) for det in detections]
    else:
        return _segment_local(image_bytes, detections)


def _segment_local(image_bytes: bytes, detections: list) -> list:
    """Bbox fallback — no SAM 2 required."""
    img = Image.open(io.BytesIO(image_bytes)).convert("RGB")
    W, H = img.size
    return [_bbox_fallback(det, W, H) for det in detections]


def _bbox_fallback(det: dict, W: int, H: int) -> dict:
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