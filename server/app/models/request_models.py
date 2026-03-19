from pydantic import BaseModel
from typing import Optional, List


class AnalyzeRequest(BaseModel):
    preferences: Optional[str] = "modern"
    budget: Optional[str] = "medium"


class ChatRequest(BaseModel):
    message: str
    context: Optional[dict] = {}
    constraints: Optional[List[str]] = []