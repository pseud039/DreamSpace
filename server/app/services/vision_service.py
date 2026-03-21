import base64
from openai import OpenAI
from app.config.settings import settings
from app.utils.prompts import VISION_SYSTEM_PROMPT
from app.utils.helpers import extract_json


client = OpenAI(
    api_key=settings.openai_api_key,
    base_url="https://generativelanguage.googleapis.com/v1beta/openai/"
)

def analyze_room_image(image_bytes: bytes) -> dict:
    """
    Send image to GPT-4o Vision and extract structured room layout.
    Returns: { room_type, objects: [{name, position}] }
    """
    b64_image = base64.b64encode(image_bytes).decode("utf-8")

    response = client.chat.completions.create(
        model=settings.openai_vision_model,
        messages=[
            {
                "role": "system",
                "content": VISION_SYSTEM_PROMPT
            },
            {
                "role": "user",
                "content": [
                    {
                        "type": "image_url",
                        "image_url": {
                            "url": f"data:image/jpeg;base64,{b64_image}",
                            "detail": "high"
                        }
                    },
                    {
                        "type": "text",
                        "text": "Analyze this room image and return the structured JSON."
                    }
                ]
            }
        ],
        max_tokens=800,
    )

    raw = response.choices[0].message.content
    return extract_json(raw)

