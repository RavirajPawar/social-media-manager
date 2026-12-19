"""
Social Media Content Generation Graph using LangGraph.
Handles multi-platform content creation with state management and user refinement.
"""

import operator
import uuid
from typing import Annotated, Dict, List, Literal, Optional
from typing_extensions import TypedDict
from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import END, StateGraph
from langgraph.types import Command, interrupt
from app.core.llm_client import LLMClient
from app.platforms.instagram_generator import InstagramGenerator
from app.platforms.twitter_generator import TwitterGenerator


class GraphState(TypedDict):
    """
    State management for social media content generation workflow.

    Attributes:
        user_topic: Original content topic from user
        current_platform: Platform currently being processed
        target_platforms: List of platforms user wants to target
        generated_content: Content for current platform
        hashtags: SEO-optimized hashtags
        user_feedback: User's refinement feedback
        is_satisfied: Whether user is satisfied with current content
        processed_platforms: List of completed platforms
        approved_content: Approved content keyed by platform
        conversation_history: Track all interactions
        next_step: Determines workflow progression
    """

    user_topic: str
    current_platform: Optional[Literal["instagram", "twitter"]]
    target_platforms: List[Literal["instagram", "twitter"]]
    generated_content: str
    hashtags: List[str]
    user_feedback: Optional[str]
    is_satisfied: bool
    processed_platforms: List[str]
    approved_content: Dict[str, dict]
    conversation_history: Annotated[List[str], operator.add]
    next_step: Literal[
        "generate_content", "get_feedback", "refine", "next_platform", "end"
    ]


class SocialMediaGraph:
    """
    LangGraph-based social media content generator with state management.

    Features:
    - Multi-platform content generation
    - Iterative refinement with user feedback
    - Checkpointed state persistence across interrupts and platform transitions
    - Conditional workflow routing
    """

    def __init__(self, llm=None, checkpointer=None):
        self.llm = llm or LLMClient.create_llm()
        self.instagram_gen = InstagramGenerator(llm=self.llm)
        self.twitter_gen = TwitterGenerator(llm=self.llm)
        self.checkpointer = checkpointer or MemorySaver()
        self.graph = self._create_graph()

    def _create_graph(self):
        """Create and compile the social media content generation graph."""
        workflow = StateGraph(GraphState)

        workflow.add_node("platform_selector", self._select_platform)
        workflow.add_node("content_generator", self._generate_content)
        workflow.add_node("user_feedback", self._get_user_feedback)
        workflow.add_node("content_refiner", self._refine_content)
        workflow.add_node("platform_advancer", self._advance_to_next_platform)

        workflow.set_entry_point("platform_selector")

        workflow.add_edge("platform_selector", "content_generator")
        workflow.add_edge("content_generator", "user_feedback")

        workflow.add_conditional_edges(
            "user_feedback",
            self._should_refine_content,
            {
                "refine": "content_refiner",
                "next_platform": "platform_advancer",
                "end": END,
            },
        )

        # Route refinements back through content_generator so feedback regenerates copy
        workflow.add_edge("content_refiner", "content_generator")

        workflow.add_conditional_edges(
            "platform_advancer",
            self._has_more_platforms,
            {"continue": "content_generator", "end": END},
        )

        return workflow.compile(checkpointer=self.checkpointer)

    def _select_platform(self, state: GraphState) -> dict:
        """Select the first platform to process from target platforms."""
        if not state["target_platforms"]:
            raise ValueError("No target platforms specified")

        available_platforms = [
            p
            for p in state["target_platforms"]
            if p not in state["processed_platforms"]
        ]

        if not available_platforms:
            return {"next_step": "end"}

        current_platform = available_platforms[0]

        return {
            "current_platform": current_platform,
            "next_step": "generate_content",
            "conversation_history": [
                f"Starting content generation for {current_platform}"
            ],
        }

    def _generate_content(self, state: GraphState) -> dict:
        """Generate platform-specific content based on user topic and optional feedback."""
        platform = state["current_platform"]
        topic = state["user_topic"]
        feedback = state.get("user_feedback")
        previous_content = state.get("generated_content") if feedback else None

        if platform == "instagram":
            content_result = self.instagram_gen.generate_caption(
                topic, feedback, previous_content=previous_content
            )
        elif platform == "twitter":
            content_result = self.twitter_gen.generate_post(
                topic, feedback, previous_content=previous_content
            )
        else:
            raise ValueError(f"Unsupported platform: {platform}")

        conversation_entry = (
            f"Generated {platform} content: {content_result.caption}\n"
            f"Hashtags: {content_result.hashtags}"
        )

        return {
            "generated_content": content_result.caption,
            "hashtags": content_result.hashtags,
            "is_satisfied": False,
            "user_feedback": None,
            "next_step": "get_feedback",
            "conversation_history": [conversation_entry],
        }

    def _get_user_feedback(self, state: GraphState) -> dict:
        """Pause for human-in-the-loop feedback via LangGraph interrupt."""
        platform = state["current_platform"]
        content = state["generated_content"]
        hashtags = state["hashtags"]

        raw_feedback = interrupt(
            "Are you satisfied with this content? "
            "(Type 'yes' to approve, 'next'/'skip' for another platform, or feedback to refine): "
        )
        feedback = str(raw_feedback).strip()

        if feedback.lower() in ["yes", "y", ""]:
            approved = dict(state.get("approved_content", {}))
            approved[platform] = {
                "platform": platform,
                "caption": content,
                "hashtags": hashtags,
                "is_satisfied": True,
            }
            return {
                "is_satisfied": True,
                "user_feedback": None,
                "approved_content": approved,
                "next_step": "next_platform",
            }
        elif feedback.lower() in ["next", "skip"]:
            return {
                "is_satisfied": False,
                "user_feedback": None,
                "next_step": "next_platform",
            }
        else:
            return {
                "is_satisfied": False,
                "user_feedback": feedback,
                "next_step": "refine",
            }

    def _refine_content(self, state: GraphState) -> dict:
        """Record refinement request before routing back to content generation."""
        return {
            "next_step": "generate_content",
            "conversation_history": [
                f"Refining content based on: {state['user_feedback']}"
            ],
        }

    def _advance_to_next_platform(self, state: GraphState) -> dict:
        """Move to the next platform or end workflow."""
        current_platform = state["current_platform"]
        processed_platforms = state["processed_platforms"] + [current_platform]

        remaining_platforms = [
            p for p in state["target_platforms"] if p not in processed_platforms
        ]

        if remaining_platforms:
            next_platform = remaining_platforms[0]
            return {
                "current_platform": next_platform,
                "processed_platforms": processed_platforms,
                "next_step": "generate_content",
                "conversation_history": [f"Moving to {next_platform}"],
            }

        return {
            "current_platform": None,
            "processed_platforms": processed_platforms,
            "next_step": "end",
        }

    def _should_refine_content(
        self, state: GraphState
    ) -> Literal["refine", "next_platform", "end"]:
        """Determine next step based on user feedback."""
        if state["next_step"] == "refine":
            return "refine"
        elif state["next_step"] == "next_platform":
            return "next_platform"
        return "end"

    def _has_more_platforms(self, state: GraphState) -> Literal["continue", "end"]:
        """Check if more platforms need processing."""
        remaining = [
            p
            for p in state["target_platforms"]
            if p not in state["processed_platforms"]
        ]
        return "continue" if remaining else "end"

    def _format_snapshot(self, thread_id: str) -> Optional[dict]:
        """Convert LangGraph state snapshot into a consistent response dictionary."""
        config = {"configurable": {"thread_id": thread_id}}
        snapshot = self.graph.get_state(config)
        if not snapshot or not snapshot.values:
            return None

        values = snapshot.values
        interrupt_prompt = None
        if snapshot.tasks:
            for task in snapshot.tasks:
                if task.interrupts:
                    interrupt_prompt = str(task.interrupts[0].value)
                    break

        is_waiting = interrupt_prompt is not None
        has_pending = bool(snapshot.next)
        if is_waiting:
            status = "awaiting_feedback"
        elif has_pending:
            status = "failed"
        else:
            status = "completed"

        current_platform = values.get("current_platform")
        generated_content = None
        if current_platform and values.get("generated_content"):
            generated_content = {
                "platform": current_platform,
                "caption": values["generated_content"],
                "hashtags": values.get("hashtags", []),
                "is_satisfied": values.get("is_satisfied", False),
            }

        return {
            "thread_id": thread_id,
            "status": status,
            "current_platform": current_platform if is_waiting or has_pending else None,
            "generated_content": generated_content if is_waiting else None,
            "processed_platforms": values.get("processed_platforms", []),
            "approved_content": values.get("approved_content", {}),
            "conversation_history": values.get("conversation_history", []),
            "prompt": interrupt_prompt,
        }

    def start_workflow(
        self,
        user_topic: str,
        platforms: List[str],
        thread_id: Optional[str] = None,
    ) -> dict:
        """Start a checkpointed workflow until the first feedback interrupt."""
        tid = thread_id or str(uuid.uuid4())
        config = {"configurable": {"thread_id": tid}}
        initial_state = GraphState(
            user_topic=user_topic,
            current_platform=None,
            target_platforms=platforms,
            generated_content="",
            hashtags=[],
            user_feedback=None,
            is_satisfied=False,
            processed_platforms=[],
            approved_content={},
            conversation_history=[f"Starting workflow for: {user_topic}"],
            next_step="generate_content",
        )
        self.graph.invoke(initial_state, config=config)
        return self._format_snapshot(tid)

    def resume_workflow(self, thread_id: str, feedback: str) -> Optional[dict]:
        """Resume a paused workflow with user feedback, or retry a failed pending step."""
        existing = self.get_workflow_state(thread_id)
        if existing is None:
            return None
        if existing["status"] == "completed":
            return existing

        config = {"configurable": {"thread_id": thread_id}}
        if existing["status"] == "failed":
            self.graph.invoke(None, config=config)
        else:
            self.graph.invoke(Command(resume=feedback), config=config)
        return self._format_snapshot(thread_id)

    def get_workflow_state(self, thread_id: str) -> Optional[dict]:
        """Retrieve the current state for a workflow thread."""
        return self._format_snapshot(thread_id)

    def generate_content_workflow(
        self,
        user_topic: str,
        platforms: List[str],
        feedback_provider=None,
    ) -> dict:
        """
        Execute the complete content generation workflow interactively or with a callback.

        Args:
            user_topic: The main content topic
            platforms: List of platforms to generate content for
            feedback_provider: Optional callable(snapshot) -> str; defaults to auto-approve
        """
        result = self.start_workflow(user_topic, platforms)
        while result["status"] == "awaiting_feedback":
            if feedback_provider is not None:
                feedback = feedback_provider(result)
            else:
                feedback = "yes"
            result = self.resume_workflow(result["thread_id"], feedback)
        return result
