# Update helpers - add objects summary formatter
import json
import re
from typing import Any


def extract_json(text: str) -> Any:
    """Extract JSON from LLM response, handling markdown code blocks."""
    text = text.strip()
    text = re.sub(r"```(?:json)?\s*", "", text)
    text = text.replace("```", "").strip()
    return json.loads(text)


def calculate_overall_score(space: int, lighting: int, aesthetics: int) -> int:
    return round((space + lighting + aesthetics) / 3)


def top_detections(detections: list, n: int = 12) -> list:
    """Return top-n detections by confidence score."""
    return sorted(detections, key=lambda d: d["confidence"], reverse=True)[:n]


def pixels_to_cm(pixels: float, image_width_px: int, room_width_cm: int) -> float | None:
    """Convert pixel distance to cm if room width hint is available."""
    if room_width_cm <= 0 or image_width_px <= 0:
        return None
    return round(pixels / (image_width_px / room_width_cm), 1)

