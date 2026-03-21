"""
/api/analyze — complete 7-step pipeline.

Image → YOLO → SAM 2 → Room Classifier → Spatial Model
      → Constraint Engine → GPT-4o (text) → DeepFloyd IF (Colab)
"""

from fastapi import APIRouter, UploadFile, File, Form
from typing import Optional

from app.services.yolo_service            import detect_objects
from app.services.sam_service             import segment_objects
from app.services.room_classifier_service import classify_room
from app.services.spatial_service         import build_spatial_model
from app.services.constraint_service      import detect_issues
from app.services.llm_service             import generate_design_suggestions
from app.services.sd_service              import generate_room_preview
from app.utils.prompts                    import SD_NEGATIVE_PROMPT
from app.models.response_models import (
    AnalyzeResponse, RoomLayout, DetectedObject,
    DesignScore, Issue, Suggestion,
)

router = APIRouter()


@router.post("/analyze", response_model=AnalyzeResponse)
async def analyze_room(
    image:       UploadFile       = File(...),
    preferences: Optional[str]    = Form("modern"),
    budget:      Optional[str]    = Form("medium"),
):
    image_bytes = await image.read()

    # ── Step 1: YOLO-World — bounding boxes + labels ───────────────────────────
    yolo_output  = detect_objects(image_bytes)
    detections   = yolo_output["detections"]
    W            = yolo_output["image_width"]
    H            = yolo_output["image_height"]

    # ── Step 2: SAM 2 — pixel masks, exact boundaries ─────────────────────────
    # Cap at 12 objects to limit Colab/Replicate API calls
    top_dets     = sorted(detections, key=lambda d: d["confidence"], reverse=True)[:12]
    enriched     = segment_objects(image_bytes, top_dets)

    # ── Step 3: Room classifier — signature match or tiny LLM call ────────────
    room_type    = classify_room(enriched)

    # ── Step 4: Spatial model — real coords, gaps, crowding ───────────────────
    spatial      = build_spatial_model(enriched, room_type, W, H)

    # ── Step 5: Constraint engine — rule-based issues with measurements ────────
    raw_issues   = detect_issues(spatial, constraints=[])

    # ── Step 6: GPT-4o text — suggestions + redesign plan + score + sd_prompt ─
    llm_out      = generate_design_suggestions(
        spatial_model = spatial,
        issues        = raw_issues,
        preferences   = preferences,
        budget        = budget,
        constraints   = [],
    )

    # ── Step 7: DeepFloyd IF on Colab — generate room preview image ───────────
    sd_prompt    = llm_out.get("sd_prompt", "")
    generated_b64 = generate_room_preview(
        image_bytes   = image_bytes,
        sd_prompt     = sd_prompt,
        negative_prompt = SD_NEGATIVE_PROMPT,
    )

    # ── Build typed response ───────────────────────────────────────────────────
    layout = RoomLayout(
        room_type    = spatial["room_type"],
        objects      = [DetectedObject(name=o["label"], position=o.get("zone", "unknown"))
                        for o in spatial["objects"]],
        spatial_grid = spatial["spatial_grid"],
    )

    score_data = llm_out.get("score", {})
    score = DesignScore(
        space_usage = score_data.get("space_usage", 5),
        lighting    = score_data.get("lighting",    5),
        aesthetics  = score_data.get("aesthetics",  5),
        overall     = score_data.get("overall",     5),
    )

    return AnalyzeResponse(
        layout               = layout,
        issues               = [Issue(**i) for i in raw_issues],
        suggestions          = [Suggestion(**s) for s in llm_out.get("suggestions", [])],
        score                = score,
        redesign_plan        = llm_out.get("redesign_plan", ""),
        generated_image_b64  = generated_b64,
        sd_prompt            = sd_prompt,
    )