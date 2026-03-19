# Update response models to include metric field on Issue
# cat > /mnt/user-data/outputs/dreamspace/backend/app/models/response_models.py << 'EOF'
from pydantic import BaseModel
from typing import List, Optional, Any


class DetectedObject(BaseModel):
    name: str
    position: str


class RoomLayout(BaseModel):
    room_type: str
    objects: List[DetectedObject]
    spatial_grid: dict


class DesignScore(BaseModel):
    space_usage: int
    lighting: int
    aesthetics: int
    overall: int


class Issue(BaseModel):
    type: str
    description: str
    severity: str          # low | medium | high
    metric: Optional[dict] = {}


class Suggestion(BaseModel):
    title: str
    description: str
    priority: str          # low | medium | high


class AnalyzeResponse(BaseModel):
    layout: RoomLayout
    issues: List[Issue]
    suggestions: List[Suggestion]
    score: DesignScore
    redesign_plan: str


class ChatResponse(BaseModel):
    reply: str
    refined_suggestions: Optional[List[Suggestion]] = []
    updated_constraints: Optional[List[str]] = []

