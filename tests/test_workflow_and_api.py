"""Tests for platform generators, LangGraph workflow, and FastAPI endpoints."""

import pytest
from fastapi.testclient import TestClient
from langchain_core.messages import AIMessage
from langchain_core.runnables import RunnableLambda

from app.core.llm_client import LLMClient
from app.graph.social_media_graph import SocialMediaGraph
from app.main import app, get_graph
from app.platforms.instagram_generator import InstagramGenerator
from app.platforms.twitter_generator import TwitterGenerator


def make_fake_llm(responses):
    """Create a LangChain-compatible fake LLM that records prompts and returns canned responses."""
    calls = []
    iterator = iter(responses)

    def _invoke(prompt_value):
        text = prompt_value.to_string() if hasattr(prompt_value, "to_string") else str(prompt_value)
        calls.append(text)
        return AIMessage(content=next(iterator))

    return RunnableLambda(_invoke), calls


def test_llm_client_requires_configuration(monkeypatch):
    monkeypatch.delenv("OPENAI_API_BASE", raising=False)
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    monkeypatch.delenv("OPENAI_MODEL_NAME", raising=False)
    with pytest.raises(ValueError, match="Missing required LLM configuration"):
        LLMClient.create_llm()


def test_instagram_generator_parses_caption_hashtags_and_feedback_braces():
    llm, calls = make_fake_llm(
        [
            "Morning coffee ritual for builders!\n\n"
            "#coffee #coding #devlife #morning #focus #productivity #tech #builders #extra"
        ]
    )
    gen = InstagramGenerator(llm=llm)
    result = gen.generate_caption("Morning coffee", feedback="mention {20% off}")

    assert result.platform == "instagram"
    assert result.caption == "Morning coffee ritual for builders!"
    assert len(result.hashtags) == 8
    assert "extra" not in result.hashtags
    assert "{20% off}" in calls[0]


def test_twitter_generator_enforces_character_limit_and_hashtag_cap():
    long_tweet = "A" * 300
    llm, _ = make_fake_llm([f"{long_tweet}\n\n#ai #dev #python #extra"])
    gen = TwitterGenerator(llm=llm)
    result = gen.generate_post("AI tools")

    assert result.platform == "twitter"
    assert len(result.caption) == 280
    assert result.caption.endswith("...")
    assert result.hashtags == ["ai", "dev", "python"]


def test_graph_refinement_loop_and_multi_platform_completion():
    llm, calls = make_fake_llm(
        [
            "Initial IG draft\n\n#ig1 #ig2",
            "Refined IG draft with energy!\n\n#ig1 #ig2 #refined",
            "Punchy tweet hook!\n\n#tweet #launch",
        ]
    )
    graph = SocialMediaGraph(llm=llm)

    step1 = graph.start_workflow("Product launch", ["instagram", "twitter"])
    assert step1["status"] == "awaiting_feedback"
    assert step1["current_platform"] == "instagram"
    assert step1["generated_content"]["caption"] == "Initial IG draft"
    assert len(calls) == 1

    # Submitting feedback must regenerate Instagram content (not skip regeneration)
    step2 = graph.resume_workflow(step1["thread_id"], "Make it more energetic")
    assert step2["status"] == "awaiting_feedback"
    assert step2["current_platform"] == "instagram"
    assert step2["generated_content"]["caption"] == "Refined IG draft with energy!"
    assert len(calls) == 2
    assert "Make it more energetic" in calls[1]
    assert "Initial IG draft" in calls[1]

    # Approve Instagram -> advances to Twitter
    step3 = graph.resume_workflow(step1["thread_id"], "yes")
    assert step3["status"] == "awaiting_feedback"
    assert step3["current_platform"] == "twitter"
    assert "instagram" in step3["processed_platforms"]
    assert step3["approved_content"]["instagram"]["caption"] == "Refined IG draft with energy!"
    assert len(calls) == 3

    # Approve Twitter -> completes workflow
    step4 = graph.resume_workflow(step1["thread_id"], "yes")
    assert step4["status"] == "completed"
    assert step4["processed_platforms"] == ["instagram", "twitter"]
    assert set(step4["approved_content"].keys()) == {"instagram", "twitter"}
    # Verify conversation_history has no duplicated entries from reducer misuse
    assert len(step4["conversation_history"]) == len(set(step4["conversation_history"]))


def test_graph_skip_platform_does_not_mark_approved():
    llm, _ = make_fake_llm(["Draft IG\n\n#ig"])
    graph = SocialMediaGraph(llm=llm)

    step1 = graph.start_workflow("Topic", ["instagram"])
    step2 = graph.resume_workflow(step1["thread_id"], "skip")

    assert step2["status"] == "completed"
    assert step2["processed_platforms"] == ["instagram"]
    assert step2["approved_content"] == {}


def test_graph_recovers_after_transient_generation_error():
    responses = iter(
        [
            "Initial IG draft\n\n#ig",
            RuntimeError("temporary LLM outage"),
            "Recovered IG draft\n\n#ig #recovered",
        ]
    )

    def _invoke(_prompt_value):
        item = next(responses)
        if isinstance(item, Exception):
            raise item
        return AIMessage(content=item)

    graph = SocialMediaGraph(llm=RunnableLambda(_invoke))
    step1 = graph.start_workflow("Topic", ["instagram"])

    with pytest.raises(RuntimeError, match="temporary LLM outage"):
        graph.resume_workflow(step1["thread_id"], "Make it shorter")

    # Failed step must not be reported as completed
    failed_state = graph.get_workflow_state(step1["thread_id"])
    assert failed_state["status"] == "failed"
    assert failed_state["current_platform"] == "instagram"

    # Retrying via resume_workflow advances the pending generation node
    recovered = graph.resume_workflow(step1["thread_id"], "")
    assert recovered["status"] == "awaiting_feedback"
    assert recovered["generated_content"]["caption"] == "Recovered IG draft"


def test_graph_preserves_hashtag_only_draft_for_feedback():
    llm, _ = make_fake_llm(["#coffee #morning #builders"])
    graph = SocialMediaGraph(llm=llm)

    step1 = graph.start_workflow("Coffee", ["instagram"])
    assert step1["status"] == "awaiting_feedback"
    assert step1["generated_content"] is not None
    assert step1["generated_content"]["caption"] == ""
    assert step1["generated_content"]["hashtags"] == ["coffee", "morning", "builders"]


def test_fastapi_endpoints_end_to_end():
    llm, _ = make_fake_llm(
        [
            "IG post v1\n\n#ig #launch",
            "IG post v2 shorter\n\n#ig #launch",
            "Tweet post v1\n\n#twitter #launch",
        ]
    )
    test_graph = SocialMediaGraph(llm=llm)
    app.dependency_overrides[get_graph] = lambda: test_graph

    try:
        client = TestClient(app)

        health = client.get("/health")
        assert health.status_code == 200
        assert health.json() == {"status": "ok"}

        start = client.post(
            "/workflows",
            json={"topic": "New release", "platforms": ["instagram", "twitter"]},
        )
        assert start.status_code == 200
        body = start.json()
        thread_id = body["thread_id"]
        assert body["status"] == "awaiting_feedback"
        assert body["current_platform"] == "instagram"
        assert body["generated_content"]["caption"] == "IG post v1"

        refined = client.post(
            f"/workflows/{thread_id}/feedback",
            json={"feedback": "Make it shorter"},
        )
        assert refined.status_code == 200
        assert refined.json()["generated_content"]["caption"] == "IG post v2 shorter"

        approved_ig = client.post(
            f"/workflows/{thread_id}/feedback",
            json={"feedback": "yes"},
        )
        assert approved_ig.status_code == 200
        assert approved_ig.json()["current_platform"] == "twitter"

        completed = client.post(
            f"/workflows/{thread_id}/feedback",
            json={"feedback": "yes"},
        )
        assert completed.status_code == 200
        assert completed.json()["status"] == "completed"
        assert set(completed.json()["approved_content"].keys()) == {
            "instagram",
            "twitter",
        }

        fetched = client.get(f"/workflows/{thread_id}")
        assert fetched.status_code == 200
        assert fetched.json()["status"] == "completed"

        missing = client.get("/workflows/does-not-exist")
        assert missing.status_code == 404

        invalid = client.post(
            "/workflows",
            json={"topic": "New release", "platforms": ["myspace"]},
        )
        assert invalid.status_code == 422
    finally:
        app.dependency_overrides.clear()
