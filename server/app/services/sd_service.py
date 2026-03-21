"""
sd_service.py — Stable Diffusion integration via Colab + ngrok.

Colab runs runwayml/stable-diffusion-v1-5.
Endpoint: POST /generate
  Request:  { prompt, negative_prompt, image_b64, strength, guidance_scale, num_inference_steps }
  Response: { image_b64: str }  ← base64 PNG

If COLAB_SD_URL is not set or SD_ENABLED=false, returns None silently.
The rest of the analysis pipeline still works — image generation is optional.
"""

import base64
import httpx
from app.config.settings import settings


DEFAULT_NEGATIVE = (
    "blurry, distorted, cartoon, painting, illustration, "
    "low quality, watermark, text, people, faces, "
    "oversaturated, dark, gloomy, floating furniture, unrealistic proportions"
)


def generate_room_preview(
    image_bytes:     bytes,
    sd_prompt:       str,
    negative_prompt: str = "",
) -> str | None:
    """
    Send original room image + GPT-4o generated prompt to SD on Colab.
    Uses img2img mode — SD restyling of the actual room.

    Returns base64 PNG string, or None if disabled / Colab not reachable.
    """
    if not settings.sd_enabled:
        return None

    if not settings.colab_sd_url:
        print("  SD_SERVICE: COLAB_SD_URL not set — skipping image generation.")
        return None

    url = settings.colab_sd_url.rstrip("/") + "/generate"

    payload = {
        "prompt":               sd_prompt,
        "negative_prompt":      negative_prompt or DEFAULT_NEGATIVE,
        "image_b64":            base64.b64encode(image_bytes).decode("utf-8"),
        "strength":             settings.sd_strength,
        "guidance_scale":       settings.sd_guidance_scale,
        "num_inference_steps":  settings.sd_inference_steps,
    }

    try:
        # SD on free T4 takes ~30-60s — generous timeout
        with httpx.Client(timeout=120.0) as client:
            response = client.post(url, json=payload)
            response.raise_for_status()
            data = response.json()
            return data.get("image_b64")

    except httpx.ConnectError:
        print(
            f"  SD_SERVICE: Cannot reach Colab at {url}\n"
            "  Is the notebook running? Skipping generation."
        )
        return None

    except httpx.TimeoutException:
        print("  SD_SERVICE: Timed out after 120s. Try increasing SD_INFERENCE_STEPS or check Colab.")
        return None

    except httpx.HTTPStatusError as e:
        print(f"  SD_SERVICE: HTTP {e.response.status_code} — {e.response.text}")
        return None

    except Exception as e:
        print(f"  SD_SERVICE: Unexpected error — {e}")
        return None


def generate_txt2img_preview(
    sd_prompt:       str,
    negative_prompt: str = "",
) -> str | None:
    """
    Text-only generation (no source image).
    Used as fallback if original image bytes are unavailable.
    """
    if not settings.sd_enabled or not settings.colab_sd_url:
        return None

    url = settings.colab_sd_url.rstrip("/") + "/generate"

    payload = {
        "prompt":              sd_prompt,
        "negative_prompt":     negative_prompt or DEFAULT_NEGATIVE,
        "image_b64":           "",        # empty = txt2img mode on Colab
        "guidance_scale":      settings.sd_guidance_scale,
        "num_inference_steps": settings.sd_inference_steps,
    }

    try:
        with httpx.Client(timeout=120.0) as client:
            response = client.post(url, json=payload)
            response.raise_for_status()
            return response.json().get("image_b64")
    except Exception as e:
        print(f"  SD_SERVICE txt2img: {e}")
        return None