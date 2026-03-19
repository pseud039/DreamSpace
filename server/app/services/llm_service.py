"""
LLM service — text only. No image is ever sent to the LLM.

The LLM receives structured JSON from the spatial analysis pipeline
and outputs design suggestions + score. Token cost: ~300-500 per call
vs ~2000+ for vision calls in the old pipeline.
"""

import json
from openai import OpenAI
from app.config.settings import settings
from app.utils.prompts import DESIGN_REASONING_PROMPT, CHAT_SYSTEM_PROMPT, CHAT_PROMPT_TEMPLATE
from app.utils.helpers import extract_json, calculate_overall_score

client = OpenAI(api_key=settings.openai_api_key)


def generate_design_suggestions(
    spatial_model: dict,
    issues: list,
    preferences: str,
    budget: str,
    constraints: list,
) -> dict:
    """
    Feed spatial analysis (text only) to GPT-4o and get design suggestions.
    No image token cost. Returns: { suggestions, redesign_plan, score }
    """
    objects_summary = _format_objects(spatial_model.get("objects", []))
    issues_text = _format_issues(issues)

    prompt = DESIGN_REASONING_PROMPT.format(
        room_type=spatial_model.get("room_type", "unknown"),
        crowding_score=spatial_model.get("crowding_score", 0),
        floor_coverage=spatial_model.get("floor_coverage", 0),
        objects_summary=objects_summary,
        issues_text=issues_text,
        preferences=preferences,
        budget=budget,
        constraints=", ".join(constraints) if constraints else "none",
    )

    response = client.chat.completions.create(
        model=settings.openai_chat_model,
        messages=[{"role": "user", "content": prompt}],
        max_tokens=1000,
        temperature=0.7,
    )

    raw = response.choices[0].message.content
    result = extract_json(raw)

    score = result.get("score", {})
    score["overall"] = calculate_overall_score(
        score.get("space_usage", 5),
        score.get("lighting", 5),
        score.get("aesthetics", 5),
    )
    result["score"] = score
    return result


def chat_refine(message: str, context: dict, constraints: list) -> dict:
    """Conversational refinement — text only, maintains spatial context."""
    prompt = CHAT_PROMPT_TEMPLATE.format(
        context=json.dumps(context, indent=2),
        constraints=", ".join(constraints) if constraints else "none",
        message=message,
    )

    response = client.chat.completions.create(
        model=settings.openai_chat_model,
        messages=[
            {"role": "system", "content": CHAT_SYSTEM_PROMPT},
            {"role": "user", "content": prompt},
        ],
        max_tokens=800,
        temperature=0.7,
    )

    raw = response.choices[0].message.content
    return extract_json(raw)


def _format_objects(objects: list) -> str:
    """Format object list as readable text for the LLM prompt."""
    if not objects:
        return "No objects detected."
    lines = []
    for obj in objects:
        n = obj.get("normalized", {})
        coverage = obj.get("mask_coverage", n.get("area", 0))
        zone = obj.get("zone", "unknown")
        lines.append(
            f"- {obj['label']} | zone: {zone} | "
            f"position: ({round(n.get('cx',0)*100)}%, {round(n.get('cy',0)*100)}%) | "
            f"coverage: {round(coverage*100, 1)}% of image | "
            f"floor contact: {obj.get('floor_contact', '?')}"
        )
    return "\n".join(lines)


def _format_issues(issues: list) -> str:
    """Format issues list for the LLM prompt."""
    if not issues:
        return "No major issues detected."
    lines = []
    for issue in issues:
        metric = issue.get("metric", {})
        metric_str = ""
        if metric:
            metric_str = " | " + ", ".join(f"{k}={v}" for k, v in metric.items() if v is not None)
        lines.append(f"- [{issue['severity'].upper()}] ({issue['type']}) {issue['description']}{metric_str}")
    return "\n".join(lines)
