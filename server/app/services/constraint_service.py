"""
Constraint engine — now uses real pixel measurements from YOLO+SAM.

Old version: guessed issues from vague zone names ("bed in center").
New version: measures actual gaps, coverage percentages, and positions.
All thresholds are normalized (0.0–1.0) so they work regardless of image size.
"""

from typing import List


# --- Thresholds (all normalized 0.0–1.0 relative to image width/height) ---

# Minimum clearance gap around furniture (normalized)
# 0.08 ≈ ~80px in a 1000px wide image ≈ roughly 40–60cm in a typical room photo
MIN_CLEARANCE_NORMALIZED = 0.08

# Bed should not occupy center zone (more than 15% from each wall)
BED_CENTER_X_MIN = 0.20
BED_CENTER_X_MAX = 0.80

# Window proximity — desk should be within this horizontal distance of a window
DESK_WINDOW_PROXIMITY = 0.35

# Overcrowded zone: if a single zone has objects covering >40% of image area
ZONE_CROWDING_THRESHOLD = 0.40

# Total room crowding: if all furniture covers >60% of image area
TOTAL_CROWDING_THRESHOLD = 0.60

# Large furniture should not be right against a window (within 5% of image width)
WINDOW_BLOCK_PROXIMITY = 0.05


def detect_issues(spatial_model: dict, constraints: List[str] = []) -> List[dict]:
    """
    Apply all constraint rules to the spatial model.
    Returns list of structured issues with real measurements attached.
    """
    issues = []
    objects = spatial_model.get("objects", [])
    gap_map = spatial_model.get("gap_map", {})
    zones = spatial_model.get("zones", {})
    room_type = spatial_model.get("room_type", "unknown")
    crowding = spatial_model.get("crowding_score", 0)
    floor_coverage = spatial_model.get("floor_coverage", 0)

    obj_by_label = _index_by_label(objects)

    # Rule 1: Bed not against wall
    if "bed_fixed" not in constraints:
        issues += _check_bed_placement(obj_by_label)

    # Rule 2: Desk near window
    issues += _check_desk_window(obj_by_label, gap_map)

    # Rule 3: Objects blocking window
    issues += _check_window_blocking(obj_by_label, gap_map)

    # Rule 4: Clearance gaps between furniture
    issues += _check_clearance_gaps(objects, gap_map)

    # Rule 5: Zone overcrowding
    issues += _check_zone_crowding(zones)

    # Rule 6: Total room overcrowding
    if crowding > TOTAL_CROWDING_THRESHOLD:
        issues.append({
            "type": "space",
            "description": (
                f"Furniture covers approximately {round(crowding * 100)}% of the visible room area. "
                f"Aim for under {round(TOTAL_CROWDING_THRESHOLD * 100)}% to maintain comfortable movement."
            ),
            "severity": "high" if crowding > 0.75 else "medium",
            "metric": {"crowding_score": crowding},
        })

    # Rule 7: Room-specific missing essentials
    issues += _check_room_essentials(room_type, obj_by_label)

    # Rule 8: Furniture overlap (negative gap)
    issues += _check_overlaps(objects, gap_map)

    return issues


def _index_by_label(objects: list) -> dict:
    """Build {label: [list of detections with that label]}."""
    index = {}
    for obj in objects:
        label = obj["label"].lower()
        if label not in index:
            index[label] = []
        index[label].append(obj)
    return index


def _find(index: dict, *keywords) -> list:
    """Find objects whose label contains any of the given keywords."""
    results = []
    for label, objs in index.items():
        if any(kw in label for kw in keywords):
            results.extend(objs)
    return results


def _check_bed_placement(obj_index: dict) -> list:
    issues = []
    beds = _find(obj_index, "bed")
    for bed in beds:
        cx = bed["normalized"]["cx"]
        if BED_CENTER_X_MIN < cx < BED_CENTER_X_MAX:
            offset_pct = round(cx * 100)
            issues.append({
                "type": "layout",
                "description": (
                    f"Bed is positioned at {offset_pct}% from the left wall — "
                    "it should be placed against a wall to free up circulation space."
                ),
                "severity": "high",
                "metric": {"bed_cx_normalized": cx},
            })
    return issues


def _check_desk_window(obj_index: dict, gap_map: dict) -> list:
    issues = []
    desks = _find(obj_index, "desk")
    windows = _find(obj_index, "window")

    if not desks or not windows:
        return issues

    for desk in desks:
        min_gap = _min_gap_to(desk, windows, gap_map)
        if min_gap is not None and min_gap > DESK_WINDOW_PROXIMITY:
            issues.append({
                "type": "functional",
                "description": (
                    f"Desk is {round(min_gap * 100)}% of the room width away from the nearest window. "
                    "Moving the desk near natural light improves focus and reduces eye strain."
                ),
                "severity": "medium",
                "metric": {"desk_window_gap_normalized": min_gap},
            })
    return issues


def _check_window_blocking(obj_index: dict, gap_map: dict) -> list:
    issues = []
    windows = _find(obj_index, "window")
    blockers = _find(obj_index, "wardrobe", "cabinet", "bookshelf", "dresser", "shelf", "refrigerator")

    for blocker in blockers:
        min_gap = _min_gap_to(blocker, windows, gap_map)
        if min_gap is not None and min_gap < WINDOW_BLOCK_PROXIMITY:
            issues.append({
                "type": "blocking",
                "description": (
                    f"{blocker['label'].title()} is within {round(min_gap * 100)}% of image width "
                    "from a window, likely blocking natural light."
                ),
                "severity": "medium",
                "metric": {"blocker_window_gap_normalized": min_gap},
            })
    return issues


def _check_clearance_gaps(objects: list, gap_map: dict) -> list:
    issues = []
    large_furniture = ["bed", "sofa", "couch", "wardrobe", "dresser", "dining table"]

    for i, a in enumerate(objects):
        for j, b in enumerate(objects):
            if j <= i:
                continue
            if not any(lf in a["label"].lower() for lf in large_furniture):
                continue

            key = f"{a['label']}|{b['label']}"
            alt_key = f"{b['label']}|{a['label']}"
            gap_data = gap_map.get(key) or gap_map.get(alt_key)

            if gap_data and 0 < gap_data["normalized"] < MIN_CLEARANCE_NORMALIZED:
                gap_pct = round(gap_data["normalized"] * 100, 1)
                issues.append({
                    "type": "movement",
                    "description": (
                        f"Gap between {a['label']} and {b['label']} is only {gap_pct}% of room width "
                        f"(~{gap_data.get('cm', '?')}cm) — below the recommended 90cm clearance."
                    ),
                    "severity": "medium",
                    "metric": gap_data,
                })
    return issues


def _check_zone_crowding(zones: dict) -> list:
    issues = []
    for zone_name, zone_objects in zones.items():
        total_coverage = sum(o.get("coverage", 0) for o in zone_objects)
        if total_coverage > ZONE_CROWDING_THRESHOLD:
            labels = [o["label"] for o in zone_objects]
            issues.append({
                "type": "space",
                "description": (
                    f"The {zone_name.replace('-', ' ')} zone is overcrowded: "
                    f"{', '.join(labels)} together cover {round(total_coverage * 100)}% of image area."
                ),
                "severity": "medium",
                "metric": {"zone": zone_name, "coverage": total_coverage},
            })
    return issues


def _check_room_essentials(room_type: str, obj_index: dict) -> list:
    issues = []
    if room_type == "living_room":
        if not _find(obj_index, "sofa", "couch", "chair", "armchair"):
            issues.append({
                "type": "functional",
                "description": "No seating detected in the living room. A sofa or chairs are essential for the space to function.",
                "severity": "high",
                "metric": {},
            })
    if room_type == "bedroom":
        if not _find(obj_index, "bed"):
            issues.append({
                "type": "functional",
                "description": "No bed detected in what appears to be a bedroom.",
                "severity": "high",
                "metric": {},
            })
    if room_type == "office":
        if not _find(obj_index, "desk"):
            issues.append({
                "type": "functional",
                "description": "No desk detected in the office. A work surface is essential.",
                "severity": "high",
                "metric": {},
            })
    return issues


def _check_overlaps(objects: list, gap_map: dict) -> list:
    issues = []
    checked = set()
    for key, gap_data in gap_map.items():
        if gap_data["px"] == 0 and key not in checked:
            parts = key.split("|")
            if len(parts) == 2:
                issues.append({
                    "type": "layout",
                    "description": f"{parts[0].title()} and {parts[1].title()} appear to overlap. Check if detection is correct or if furniture is stacked.",
                    "severity": "low",
                    "metric": gap_data,
                })
            checked.add(key)
    return issues


def _min_gap_to(obj: dict, targets: list, gap_map: dict) -> float | None:
    """Find the minimum normalized gap from obj to any object in targets list."""
    min_gap = None
    for target in targets:
        key = f"{obj['label']}|{target['label']}"
        alt = f"{target['label']}|{obj['label']}"
        gap_data = gap_map.get(key) or gap_map.get(alt)
        if gap_data is not None:
            g = gap_data["normalized"]
            if min_gap is None or g < min_gap:
                min_gap = g
    return min_gap
