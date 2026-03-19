"""
/api/analyze — full pipeline endpoint.

New pipeline:
  Image → YOLO-World → SAM 2 → Room Classifier → Spatial Model → Constraint Engine → LLM (text only)

The LLM never receives the image. Token cost cut ~80%.
"""

from fastapi import APIRouter, UploadFile, File, Form
from typing import Optional

from app.services.yolo_service import detect_objects
from app.services.sam_service import segment_objects
from app.services.room_classifier_service import classify_room
from app.services.spatial_service import build_spatial_model
from app.services.constraint_service import detect_issues
from app.services.llm_service import generate_design_suggestions
from app.models.response_models import (
    AnalyzeResponse, RoomLayout, DetectedObject, DesignScore, Issue, Suggestion
)

router = APIRouter()


@router.post("/analyze", response_model=AnalyzeResponse)
async def analyze_room(
    image: UploadFile = File(...),
    preferences: Optional[str] = Form("modern"),
    budget: Optional[str] = Form("medium"),
):
    image_bytes = await image.read()

    # Step 1: YOLO-World — detect objects with bounding boxes
    yolo_output = detect_objects(image_bytes)
    detections = yolo_output["detections"]
    W = yolo_output["image_width"]
    H = yolo_output["image_height"]

    # Step 2: SAM 2 — get precise pixel masks for each detection
    # Filter to top 12 highest-confidence detections to limit SAM API calls
    top_detections = sorted(detections, key=lambda d: d["confidence"], reverse=True)[:12]
    enriched_detections = segment_objects(image_bytes, top_detections)

    # Step 3: Classify room type from detected objects (no LLM image call)
    room_type = classify_room(enriched_detections)

    # Step 4: Build spatial model with real coordinates and gap measurements
    spatial_model = build_spatial_model(enriched_detections, room_type, W, H)

    # Step 5: Constraint engine — rule-based issue detection with real metrics
    raw_issues = detect_issues(spatial_model, constraints=[])

    # Step 6: LLM reasoning — text only, structured JSON in, suggestions out
    llm_output = generate_design_suggestions(
        spatial_model=spatial_model,
        issues=raw_issues,
        preferences=preferences,
        budget=budget,
        constraints=[],
    )

    # Step 7: Build typed response
    layout = RoomLayout(
        room_type=spatial_model["room_type"],
        objects=[
            DetectedObject(
                name=obj["label"],
                position=obj.get("zone", "unknown"),
            )
            for obj in spatial_model["objects"]
        ],
        spatial_grid=spatial_model["spatial_grid"],
    )

    score_data = llm_output.get("score", {})
    score = DesignScore(
        space_usage=score_data.get("space_usage", 5),
        lighting=score_data.get("lighting", 5),
        aesthetics=score_data.get("aesthetics", 5),
        overall=score_data.get("overall", 5),
    )

    issues = [Issue(**i) for i in raw_issues]
    suggestions = [Suggestion(**s) for s in llm_output.get("suggestions", [])]

    return AnalyzeResponse(
        layout=layout,
        issues=issues,
        suggestions=suggestions,
        score=score,
        redesign_plan=llm_output.get("redesign_plan", ""),
    )
