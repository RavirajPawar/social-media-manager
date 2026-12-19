"""
FastAPI application and CLI entrypoint using LangGraph for stateful social media content generation.
"""

from functools import lru_cache
from fastapi import Depends, FastAPI, HTTPException
from app.graph.social_media_graph import SocialMediaGraph
from app.models.schemas import (
    WorkflowFeedbackRequest,
    WorkflowResponse,
    WorkflowStartRequest,
)

app = FastAPI(
    title="Social Media Content Manager",
    description="Stateful multi-platform social media content generator powered by FastAPI and LangGraph.",
    version="0.1.0",
)


@lru_cache(maxsize=1)
def get_graph() -> SocialMediaGraph:
    """Lazily initialize a shared SocialMediaGraph instance."""
    return SocialMediaGraph()


@app.get("/health")
def health_check() -> dict:
    """Health check endpoint."""
    return {"status": "ok"}


@app.post("/workflows", response_model=WorkflowResponse)
def start_workflow(
    request: WorkflowStartRequest,
    graph: SocialMediaGraph = Depends(get_graph),
) -> WorkflowResponse:
    """Start a new content generation workflow for one or more platforms."""
    try:
        result = graph.start_workflow(request.topic, list(request.platforms))
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    return WorkflowResponse(**result)


@app.post("/workflows/{thread_id}/feedback", response_model=WorkflowResponse)
def submit_feedback(
    thread_id: str,
    request: WorkflowFeedbackRequest,
    graph: SocialMediaGraph = Depends(get_graph),
) -> WorkflowResponse:
    """Submit approval ('yes'), skip ('next'), or refinement feedback for a paused workflow."""
    result = graph.resume_workflow(thread_id, request.feedback)
    if result is None:
        raise HTTPException(status_code=404, detail=f"Workflow '{thread_id}' not found")
    return WorkflowResponse(**result)


@app.get("/workflows/{thread_id}", response_model=WorkflowResponse)
def get_workflow(
    thread_id: str,
    graph: SocialMediaGraph = Depends(get_graph),
) -> WorkflowResponse:
    """Retrieve the current state and approved content of a workflow."""
    result = graph.get_workflow_state(thread_id)
    if result is None:
        raise HTTPException(status_code=404, detail=f"Workflow '{thread_id}' not found")
    return WorkflowResponse(**result)


def _cli_feedback_provider(snapshot: dict) -> str:
    """Prompt the user on stdin for feedback during CLI execution."""
    content = snapshot["generated_content"]
    platform = snapshot["current_platform"]
    hashtags = ", ".join(f"#{tag}" for tag in content["hashtags"])
    print(f"\n[{platform.upper()}]\n{content['caption']}\nHashtags: {hashtags}")
    return input(f"\n{snapshot['prompt']}")


def main():
    """Run the LangGraph-powered social media content generator from the CLI."""
    print("\n" + "=" * 60)
    print("LANGGRAPH SOCIAL MEDIA CONTENT GENERATOR")
    print("=" * 60)

    try:
        user_topic = input("\nWhat would you like to create content about?\n> ").strip()
        if not user_topic:
            print("Please provide a topic to continue.")
            return

        print("\nAvailable platforms: Instagram, Twitter")
        platform_input = (
            input("Which platforms? (e.g., 'instagram twitter' or 'all'): ")
            .strip()
            .lower()
        )

        if platform_input == "all":
            target_platforms = ["instagram", "twitter"]
        else:
            target_platforms = [
                p for p in platform_input.split() if p in ["instagram", "twitter"]
            ]

        if not target_platforms:
            print("No valid platforms selected. Using Instagram & Twitter.")
            target_platforms = ["instagram", "twitter"]

        graph_processor = SocialMediaGraph()
        final_state = graph_processor.generate_content_workflow(
            user_topic, target_platforms, feedback_provider=_cli_feedback_provider
        )

        print("\nCONTENT GENERATION COMPLETE!")
        print("=" * 50)
        for platform in final_state["processed_platforms"]:
            print(f"  - {platform.capitalize()}")
        print(
            f"\nConversation history: {len(final_state['conversation_history'])} entries"
        )

    except KeyboardInterrupt:
        print("\n\nSession interrupted.")
    except Exception as e:
        print(f"\nAn error occurred: {e}")
        print("Please try again or check your configuration.")


if __name__ == "__main__":
    main()
