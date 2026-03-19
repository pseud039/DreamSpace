# cat > /home/claude/dreamspace/backend/app/routes/chat.py << 'PYEOF'
from fastapi import APIRouter
from app.models.request_models import ChatRequest
from app.models.response_models import ChatResponse, Suggestion
from app.services.llm_service import chat_refine

router = APIRouter()


@router.post("/chat", response_model=ChatResponse)
async def chat_with_designer(request: ChatRequest):
    """
    Conversational refinement endpoint.
    Maintains context from previous /analyze call.
    Detects and applies constraint flags (e.g. bed_fixed, no_repaint).
    """
    llm_output = chat_refine(
        message=request.message,
        context=request.context,
        constraints=request.constraints,
    )

    # Merge any new constraints detected from the conversation
    new_constraints = llm_output.get("new_constraints", [])
    updated_constraints = list(set(request.constraints + new_constraints))

    suggestions = [
        Suggestion(**s) for s in llm_output.get("refined_suggestions", [])
    ]

    return ChatResponse(
        reply=llm_output.get("reply", ""),
        refined_suggestions=suggestions,
        updated_constraints=updated_constraints,
    )
