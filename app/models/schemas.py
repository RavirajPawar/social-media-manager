"""
Pydantic models for data validation and type safety.
"""

from typing import Dict, List, Literal, Optional
from pydantic import BaseModel, Field

Platform = Literal["instagram", "twitter"]


class UserInput(BaseModel):
    """Model for user input data."""

    raw_content: str = Field(..., description="The raw content or topic from the user")
    platform: str = Field(..., description="Target social media platform")
    feedback: Optional[str] = Field(None, description="User feedback for refinement")


class GeneratedContent(BaseModel):
    """Model for generated social media content."""

    platform: str = Field(..., description="Target platform")
    caption: str = Field(..., description="Generated caption/content")
    hashtags: List[str] = Field(..., description="SEO-optimized hashtags")
    is_satisfied: bool = Field(
        False, description="Whether user is satisfied with the content"
    )


class ConversationState(BaseModel):
    """Model for tracking conversation state."""

    current_platform: str = Field(..., description="Currently selected platform")
    user_content: str = Field(..., description="User's original content")
    generated_content: Optional[GeneratedContent] = Field(
        None, description="Latest generated content"
    )
    refinement_count: int = Field(0, description="Number of refinement iterations")


class WorkflowStartRequest(BaseModel):
    """Request payload to start a content generation workflow."""

    topic: str = Field(..., min_length=1, description="Content topic or raw idea")
    platforms: List[Platform] = Field(
        default_factory=lambda: ["instagram", "twitter"],
        min_length=1,
        description="Target social media platforms",
    )


class WorkflowFeedbackRequest(BaseModel):
    """Request payload to approve, skip, or refine generated content."""

    feedback: str = Field(
        ...,
        description="Type 'yes' to approve, 'next'/'skip' to advance, or refinement instructions",
    )


class WorkflowResponse(BaseModel):
    """API response representing the current state of a workflow thread."""

    thread_id: str = Field(..., description="Workflow thread identifier")
    status: Literal["awaiting_feedback", "completed", "failed"] = Field(
        ..., description="Current workflow status"
    )
    current_platform: Optional[str] = Field(
        None, description="Platform currently awaiting feedback"
    )
    generated_content: Optional[GeneratedContent] = Field(
        None, description="Latest generated content for current platform"
    )
    processed_platforms: List[str] = Field(
        default_factory=list, description="Platforms already processed"
    )
    approved_content: Dict[str, GeneratedContent] = Field(
        default_factory=dict, description="Approved content keyed by platform"
    )
    prompt: Optional[str] = Field(
        None, description="Prompt shown when awaiting user feedback"
    )
