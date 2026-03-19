"""
YOLO-World object detection service.

Runs zero-shot open-vocabulary detection — no fine-tuning needed.
YOLO-World can detect any furniture class you name without retraining.

Local mode:  uses ultralytics YOLO-World (GPU or CPU, slower on CPU)
Replicate:   calls hosted YOLO-World API (no GPU required, ~$0.001/call)
"""

import io
import json
import base64
from PIL import Image
from app.config.settings import settings

FURNITURE_CLASSES = [
    "bed", "sofa", "couch", "desk", "chair", "dining table", "coffee table",
    "wardrobe", "cabinet", "bookshelf", "dresser", "shelf", "nightstand",
    "tv", "television", "monitor", "lamp", "window", "door", "mirror",
    "bathtub", "toilet", "sink", "refrigerator", "oven", "washing machine",
    "plant", "curtain", "rug", "fireplace", "staircase", "fan", "radiator",
]

CONFIDENCE_THRESHOLD = 0.25


def detect_objects(image_bytes: bytes) -> dict:
    """
    Detect all furniture/objects in the room image.

    Returns:
    {
      "image_width": int,
      "image_height": int,
      "detections": [
        {
          "label": str,
          "confidence": float,
          "bbox": [x1, y1, x2, y2],   # pixel coords
          "center": [cx, cy],
          "area_px": int,              # bounding box area in pixels
          "normalized": {              # 0.0–1.0 relative to image size
            "x1","y1","x2","y2","cx","cy","width","height","area"
          }
        }
      ]
    }
    """
    if settings.use_replicate:
        return _detect_via_replicate(image_bytes)
    else:
        return _detect_local(image_bytes)


def _detect_local(image_bytes: bytes) -> dict:
    """Run YOLO-World locally via ultralytics."""
    from ultralytics import YOLO

    model = YOLO(settings.yolo_model)
    model.set_classes(FURNITURE_CLASSES)

    img = Image.open(io.BytesIO(image_bytes)).convert("RGB")
    W, H = img.size

    results = model.predict(img, conf=CONFIDENCE_THRESHOLD, verbose=False)
    return _parse_ultralytics_results(results, W, H)


def _detect_via_replicate(image_bytes: bytes) -> dict:
    """
    Run YOLO-World via Replicate hosted API.
    Uses: lucataco/yolov8-world model on Replicate.
    No GPU required — pay per call.
    """
    import replicate

    img = Image.open(io.BytesIO(image_bytes)).convert("RGB")
    W, H = img.size

    b64 = base64.b64encode(image_bytes).decode("utf-8")
    data_uri = f"data:image/jpeg;base64,{b64}"

    output = replicate.run(
        "lucataco/yolov8x-worldv2:latest",
        input={
            "image": data_uri,
            "classes": ", ".join(FURNITURE_CLASSES),
            "confidence": CONFIDENCE_THRESHOLD,
        }
    )

    # Replicate returns JSON string or dict depending on model version
    if isinstance(output, str):
        raw = json.loads(output)
    else:
        raw = output

    return _parse_replicate_results(raw, W, H)


def _parse_ultralytics_results(results, W: int, H: int) -> dict:
    detections = []
    for result in results:
        boxes = result.boxes
        if boxes is None:
            continue
        for i, box in enumerate(boxes):
            x1, y1, x2, y2 = [float(v) for v in box.xyxy[0]]
            conf = float(box.conf[0])
            cls_id = int(box.cls[0])
            label = result.names[cls_id]

            detections.append(_build_detection(label, conf, x1, y1, x2, y2, W, H))

    return {"image_width": W, "image_height": H, "detections": detections}


def _parse_replicate_results(raw: dict, W: int, H: int) -> dict:
    """Parse Replicate YOLO output format into our standard schema."""
    detections = []
    predictions = raw.get("predictions", raw.get("detections", []))

    for pred in predictions:
        label = pred.get("class", pred.get("label", "unknown"))
        conf = float(pred.get("confidence", pred.get("score", 0)))
        bbox = pred.get("bbox", pred.get("box", []))

        if len(bbox) == 4:
            x1, y1, x2, y2 = float(bbox[0]), float(bbox[1]), float(bbox[2]), float(bbox[3])
            detections.append(_build_detection(label, conf, x1, y1, x2, y2, W, H))

    return {"image_width": W, "image_height": H, "detections": detections}


def _build_detection(label, conf, x1, y1, x2, y2, W, H) -> dict:
    cx = (x1 + x2) / 2
    cy = (y1 + y2) / 2
    area_px = int((x2 - x1) * (y2 - y1))

    return {
        "label": label,
        "confidence": round(conf, 3),
        "bbox": [round(x1), round(y1), round(x2), round(y2)],
        "center": [round(cx), round(cy)],
        "area_px": area_px,
        "normalized": {
            "x1":     round(x1 / W, 4),
            "y1":     round(y1 / H, 4),
            "x2":     round(x2 / W, 4),
            "y2":     round(y2 / H, 4),
            "cx":     round(cx / W, 4),
            "cy":     round(cy / H, 4),
            "width":  round((x2 - x1) / W, 4),
            "height": round((y2 - y1) / H, 4),
            "area":   round(area_px / (W * H), 4),
        }
    }

