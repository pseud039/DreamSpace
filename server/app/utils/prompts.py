"""
All LLM prompt templates.

The LLM never sees the raw image — only structured JSON from YOLO+SAM+spatial analysis.
GPT-4o now produces THREE outputs in one call:
  1. suggestions[]     — shown in the analysis panel
  2. redesign_plan     — shown as the summary card
  3. sd_prompt         — sent to DeepFloyd IF on Colab for image generation
"""

# Room classification fallback (~50 tokens, no image)
ROOM_CLASSIFY_PROMPT = """Objects detected in room: {objects}
What room type is this? Reply with exactly one word from: bedroom, living_room, kitchen, bathroom, office, dining_room, other"""


# Main reasoning prompt — spatial data in, suggestions + SD prompt out
DESIGN_REASONING_PROMPT = """You are a professional interior designer reviewing a structured room analysis.

Room type: {room_type}
Crowding score: {crowding_score}/1.0 (higher = more packed)
Floor coverage: {floor_coverage}/1.0

Detected objects and positions:
{objects_summary}

Detected issues (from spatial constraint analysis):
{issues_text}

User style preference: {preferences}
Budget: {budget}
Active constraints: {constraints}

Your job:
1. Write practical, specific design suggestions referencing actual object names and positions.
2. Write a 2-3 sentence redesign plan overview.
3. Score the room on space_usage, lighting, aesthetics (each 1-10).
4. Write a detailed Stable Diffusion image generation prompt that visualises what this room
   would look like AFTER applying your suggestions. The SD prompt must:
   - Start with "photorealistic interior photograph,"
   - Name the room type and style (e.g. "cozy Scandinavian bedroom,")
   - Describe the key furniture pieces and their positions based on your suggestions
   - Include lighting description, materials, colour palette
   - End with "4K architectural photography, sharp focus, natural light"
   - Be a single paragraph, no line breaks, under 200 words
   - Do NOT mention the original problems — only describe the ideal end result

Return ONLY valid JSON, nothing else:
{{
  "suggestions": [
    {{"title": "short title", "description": "specific actionable advice", "priority": "low|medium|high"}}
  ],
  "redesign_plan": "2-3 sentence overview",
  "score": {{
    "space_usage": 1-10,
    "lighting": 1-10,
    "aesthetics": 1-10
  }},
  "sd_prompt": "photorealistic interior photograph, ..."
}}"""


# Negative prompt always sent to DeepFloyd — keeps output clean
SD_NEGATIVE_PROMPT = (
    "blurry, distorted, cartoon, painting, illustration, low quality, "
    "watermark, text, people, faces, oversaturated, dark, gloomy, "
    "multiple rooms, floating furniture, unrealistic proportions"
)


# Chat refinement — spatial context as text, no image
CHAT_SYSTEM_PROMPT = """You are DreamSpace AI, an expert interior design assistant.
You have a full spatial analysis of the user's room: object positions, measurements, detected issues.
Help the user refine their design. Reference specific objects by name. Be practical and constraint-aware."""

CHAT_PROMPT_TEMPLATE = """Room context (from spatial analysis):
{context}

Active constraints: {constraints}

User message: {message}

If the user sets a constraint ("don't move the X"), add it to new_constraints.
If the user asks for a visual re-generation, set regenerate: true and write a new sd_prompt.

Return ONLY valid JSON:
{{
  "reply": "conversational response",
  "refined_suggestions": [
    {{"title": "...", "description": "...", "priority": "low|medium|high"}}
  ],
  "new_constraints": ["bed_fixed", "no_repaint", etc],
  "regenerate": false,
  "sd_prompt": "photorealistic interior photograph, ... (only if regenerate is true)"
}}"""