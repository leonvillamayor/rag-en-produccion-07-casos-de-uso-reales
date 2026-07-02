from pydantic import BaseModel
from pydantic_ai import Agent

class VerifiedAnswer(BaseModel):
    claims: list[str]
    supporting_chunk_ids: list[str]
    confidence: float
    requires_human_review: bool

verifier = Agent(
    "openai:gpt-4o-mini",
    result_type=VerifiedAnswer,
    system_prompt=(
        "Verify each claim against its cited chunks. "
        "If a claim is not supported, mark requires_human_review=true."
    ),
    retries=2,
)