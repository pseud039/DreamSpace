"""
Spatial model builder — upgraded to use real pixel coordinates from YOLO+SAM.

Old version: guessed "left/center/right" from LLM text description.
New version: computes actual normalized positions, gaps between objects,
             floor coverage, crowding metrics — all from pixel measurements.
"""

from app.config.settings import settings


def build_spatial_model(detections: list, room_type: str, image_width: int, image_height: int) -> dict:
    """
    Convert enriched YOLO+SAM detections into a rich spatial model.

    Returns:
    {
      "room_type": str,
      "image_size": {"width": int, "height": int},
      "objects": [ enriched object list with zone + spatial metrics ],
      "spatial_grid": { zone: [labels] },
      "floor_coverage": float,       # fraction of floor area occupied
      "gap_map": { "obj_a|obj_b": gap_px },   # gaps between nearby objects
      "crowding_score": float,       # 0.0 (empty) to 1.0 (packed)
      "zones": { zone_name: [objects in that zone] }
    }
    """
    W, H = image_width, image_height

    # Assign zone to each object based on normalized center position
    objects_with_zones = [_assign_zones(det, W, H) for det in detections]

    # Build spatial grid (zone → list of labels)
    spatial_grid = _build_grid(objects_with_zones)

    # Compute gaps between all object pairs
    gap_map = _compute_gaps(objects_with_zones, W, H)

    # Floor coverage: sum of mask areas for floor-contact objects
    floor_objects = [o for o in objects_with_zones if o.get("floor_contact", False)]
    floor_coverage = min(sum(o.get("mask_coverage", o["normalized"]["area"]) for o in floor_objects), 1.0)

    # Crowding score: total coverage of all detected objects
    total_coverage = min(sum(o.get("mask_coverage", o["normalized"]["area"]) for o in objects_with_zones), 1.0)
    crowding_score = round(total_coverage, 3)

    return {
        "room_type": room_type,
        "image_size": {"width": W, "height": H},
        "objects": objects_with_zones,
        "spatial_grid": spatial_grid,
        "floor_coverage": round(floor_coverage, 3),
        "gap_map": gap_map,
        "crowding_score": crowding_score,
        "zones": _build_zone_detail(objects_with_zones),
    }


def _assign_zones(det: dict, W: int, H: int) -> dict:
    """
    Map normalized center position to a named zone.

    Horizontal zones: left (0–0.33) | center (0.33–0.66) | right (0.66–1.0)
    Vertical zones:   front (0.6–1.0 = near camera) | middle (0.3–0.6) | back (0–0.3)
    """
    cx = det["normalized"]["cx"]
    cy = det["normalized"]["cy"]

    h_zone = "left" if cx < 0.33 else ("right" if cx > 0.66 else "center")
    v_zone = "back" if cy < 0.30 else ("front" if cy > 0.60 else "middle")

    zone = f"{h_zone}-{v_zone}"

    enriched = det.copy()
    enriched["zone"] = zone
    enriched["h_zone"] = h_zone
    enriched["v_zone"] = v_zone

    # Convert to cm if room width hint is provided
    if settings.room_width_cm > 0:
        px_per_cm = W / settings.room_width_cm
        enriched["width_cm"] = round((det["precise_bbox"][2] - det["precise_bbox"][0]) / px_per_cm, 1) if "precise_bbox" in det else None
        enriched["height_cm"] = round((det["precise_bbox"][3] - det["precise_bbox"][1]) / px_per_cm, 1) if "precise_bbox" in det else None

    return enriched


def _build_grid(objects: list) -> dict:
    """Simple zone → [labels] mapping."""
    grid = {}
    for obj in objects:
        zone = obj["zone"]
        if zone not in grid:
            grid[zone] = []
        grid[zone].append(obj["label"])
    return grid


def _compute_gaps(objects: list, W: int, H: int) -> dict:
    """
    Compute pixel gaps between every pair of objects.
    Gap = distance between nearest edges of their bounding boxes.
    Negative gap = overlap.
    Returns normalized gaps (0.0–1.0 relative to image width).
    """
    gap_map = {}
    for i, a in enumerate(objects):
        for j, b in enumerate(objects):
            if j <= i:
                continue
            key = f"{a['label']}|{b['label']}"

            ax1, ay1, ax2, ay2 = _get_bbox(a)
            bx1, by1, bx2, by2 = _get_bbox(b)

            # Horizontal gap
            h_gap = max(0, max(ax1, bx1) - min(ax2, bx2))
            # Vertical gap
            v_gap = max(0, max(ay1, by1) - min(ay2, by2))

            # If boxes overlap in one axis, gap in that axis is 0
            pixel_gap = int((h_gap ** 2 + v_gap ** 2) ** 0.5)
            normalized_gap = round(pixel_gap / W, 4)

            gap_map[key] = {
                "px": pixel_gap,
                "normalized": normalized_gap,
                # Rough cm estimate if room width known
                "cm": round(pixel_gap / (W / settings.room_width_cm), 1) if settings.room_width_cm > 0 else None,
            }

    return gap_map


def _get_bbox(obj: dict):
    """Return precise_bbox if available, else fall back to yolo bbox."""
    if "precise_bbox" in obj:
        return obj["precise_bbox"]
    return obj["bbox"]


def _build_zone_detail(objects: list) -> dict:
    """Group objects by zone with full detail for constraint engine."""
    zones = {}
    for obj in objects:
        zone = obj["zone"]
        if zone not in zones:
            zones[zone] = []
        zones[zone].append({
            "label": obj["label"],
            "confidence": obj["confidence"],
            "floor_contact": obj.get("floor_contact", False),
            "coverage": obj.get("mask_coverage", obj["normalized"]["area"]),
            "normalized_pos": {
                "cx": obj["normalized"]["cx"],
                "cy": obj["normalized"]["cy"],
            }
        })
    return zones

