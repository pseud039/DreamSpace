"""
LLM service — text only, no image ever sent to GPT-4o.

Single call to GPT-4o returns:
  - suggestions[]    → shown in analysis panel
  - redesign_plan    → summary card
  - score            → space/lighting/aesthetics rings
  - sd_prompt        → sent to DeepFloyd IF on Colab for room visualisation
"""

import json
from openai import OpenAI
from app.config.settings import settings
from app.utils.prompts import (
    DESIGN_REASONING_PROMPT,
    CHAT_SYSTEM_PROMPT,
    CHAT_PROMPT_TEMPLATE,
)
from app.utils.helpers import extract_json, calculate_overall_score

client = OpenAI(
    api_key=settings.openai_api_key,
    base_url="https://generativelanguage.googleapis.com/v1beta/openai/"
)

def generate_design_suggestions(
    spatial_model: dict,
    issues: list,
    preferences: str,
    budget: str,
    constraints: list,
) -> dict:
    """
    One GPT-4o call — returns suggestions, plan, score, AND an sd_prompt
    for DeepFloyd IF image generation. ~600-800 tokens total.
    """
    objects_summary = _format_objects(spatial_model.get("objects", []))
    issues_text     = _format_issues(issues)

    prompt = DESIGN_REASONING_PROMPT.format(
        room_type      = spatial_model.get("room_type", "unknown"),
        crowding_score = spatial_model.get("crowding_score", 0),
        floor_coverage = spatial_model.get("floor_coverage", 0),
        objects_summary= objects_summary,
        issues_text    = issues_text,
        preferences    = preferences,
        budget         = budget,
        constraints    = ", ".join(constraints) if constraints else "none",
    )

    response = client.chat.completions.create(
        model       = settings.openai_chat_model,
        messages    = [{"role": "user", "content": prompt}],
        max_tokens  = 1200,
        temperature = 0.7,
    )

    result = extract_json(response.choices[0].message.content)

    # Attach overall score
    score = result.get("score", {})
    score["overall"] = calculate_overall_score(
        score.get("space_usage", 5),
        score.get("lighting",    5),
        score.get("aesthetics",  5),
    )
    result["score"] = score
    return result


def chat_refine(message: str, context: dict, constraints: list) -> dict:
    """
    Conversational refinement. Returns reply, suggestions, constraint updates,
    and optionally a new sd_prompt if user asks for a visual re-generation.
    """
    prompt = CHAT_PROMPT_TEMPLATE.format(
        context     = json.dumps(context, indent=2),
        constraints = ", ".join(constraints) if constraints else "none",
        message     = message,
    )

    response = client.chat.completions.create(
        model       = settings.openai_chat_model,
        messages    = [
            {"role": "system", "content": CHAT_SYSTEM_PROMPT},
            {"role": "user",   "content": prompt},
        ],
        max_tokens  = 900,
        temperature = 0.7,
    )

    return extract_json(response.choices[0].message.content)


# ── formatting helpers ──────────────────────────────────────────────────────────

def _format_objects(objects: list) -> str:
    if not objects:
        return "No objects detected."
    lines = []
    for obj in objects:
        n        = obj.get("normalized", {})
        coverage = obj.get("mask_coverage", n.get("area", 0))
        zone     = obj.get("zone", "unknown")
        lines.append(
            f"- {obj['label']} | zone: {zone} | "
            f"position: ({round(n.get('cx',0)*100)}%, {round(n.get('cy',0)*100)}%) | "
            f"coverage: {round(coverage*100, 1)}% | "
            f"floor contact: {obj.get('floor_contact', '?')}"
        )
    return "\n".join(lines)


def _format_issues(issues: list) -> str:
    if not issues:
        return "No major issues detected."
    lines = []
    for issue in issues:
        metric     = issue.get("metric", {})
        metric_str = ""
        if metric:
            metric_str = " | " + ", ".join(
                f"{k}={v}" for k, v in metric.items() if v is not None
            )
        lines.append(
            f"- [{issue['severity'].upper()}] ({issue['type']}) "
            f"{issue['description']}{metric_str}"
        )
    return "\n".join(lines)