# cat > /mnt/user-data/outputs/dreamspace/backend/app/config/settings.py << 'EOF'
import sys
from pydantic_settings import BaseSettings
from pydantic import validator


class Settings(BaseSettings):
    # OpenAI — text only, no vision
    openai_api_key: str
    openai_chat_model: str = "gemini-2.0-flash"
    openai_vision_model: str = "gemini-2.0-flash" 

    # CV backend
    use_replicate: bool = False
    replicate_api_token: str = ""
    yolo_model: str = "yolov8x-worldv2.pt"
    room_width_cm: int = 0

    # DeepFloyd IF on Colab
    colab_sd_url: str = ""
    sd_strength: float = 0.55
    sd_guidance_scale: float = 10.0
    sd_inference_steps: int = 30
    sd_enabled: bool = True

    @validator("openai_api_key")
    def key_must_not_be_placeholder(cls, v):
        if not v or v == "sk-your-key-here":
            print("\n  ERROR: OPENAI_API_KEY is not set in your .env file.")
            print("  Copy backend/.env.example to backend/.env and fill in your key.\n")
            sys.exit(1)
        return v

    @validator("replicate_api_token")
    def replicate_token_check(cls, v, values):
        if values.get("use_replicate") and not v:
            print("\n  ERROR: USE_REPLICATE=true but REPLICATE_API_TOKEN is not set.\n")
            sys.exit(1)
        return v

    class Config:
        env_file = ".env"
        extra = "ignore"

settings = Settings()

