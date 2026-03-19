"""
Room type classifier.

Previously GPT-4o Vision did this. Now we do it cheaply with two approaches:

1. Signature-based: look at which objects YOLO detected and infer room type
   from their combination. Zero API cost, instant.

2. Fallback LLM: send a tiny text prompt (object list only) to GPT-4o text
   if signature matching is ambiguous. ~50 tokens — vs ~1500 for vision.
"""

from openai import OpenAI
from app.config.settings import settings
from app.utils.helpers import extract_json

client = OpenAI(api_key=settings.openai_api_key)

ROOM_SIGNATURES = {
    "bedroom": {"bed", "nightstand", "wardrobe", "dresser", "pillow"},
    "living_room": {"sofa", "couch", "coffee table", "tv", "television", "armchair"},
    "kitchen": {"refrigerator", "oven", "sink", "microwave", "kitchen counter"},
    "bathroom": {"toilet", "bathtub", "sink", "shower", "towel rack"},
    "office": {"desk", "monitor", "office chair", "bookshelf", "printer"},
    "dining_room": {"dining table", "dining chair", "cabinet"},
}


def classify_room(detections: list) -> str:
    """
    Classify room type from detected objects.
    Returns one of: bedroom, living_room, kitchen, bathroom, office, dining_room, other
    """
    detected_labels = {d["label"].lower() for d in detections}

    # Score each room type by how many signature objects match
    scores = {}
    for room_type, signature in ROOM_SIGNATURES.items():
        matches = len(signature & detected_labels)
        if matches > 0:
            scores[room_type] = matches

    if scores:
        best = max(scores, key=scores.get)
        # Only trust signature match if we have 2+ matches
        if scores[best] >= 2:
            return best

    # Fallback: ask GPT-4o text with just the object list (~50 tokens)
    return _classify_via_llm(detected_labels)


def _classify_via_llm(detected_labels: set) -> str:
    """Tiny LLM call — just the object list, no image."""
    objects_str = ", ".join(sorted(detected_labels)) if detected_labels else "unknown objects"

    response = client.chat.completions.create(
        model=settings.openai_chat_model,
        messages=[{
            "role": "user",
            "content": (
                f"A room contains these objects: {objects_str}\n"
                "What type of room is this? Reply with exactly one of: "
                "bedroom, living_room, kitchen, bathroom, office, dining_room, other\n"
                "Reply with just the room type, nothing else."
            )
        }],
        max_tokens=10,
        temperature=0,
    )
    result = response.choices[0].message.content.strip().lower()

    valid = {"bedroom", "living_room", "kitchen", "bathroom", "office", "dining_room", "other"}
    return result if result in valid else "other"
