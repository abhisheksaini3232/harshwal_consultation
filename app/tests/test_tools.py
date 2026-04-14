from __future__ import annotations

from io import BytesIO
from pathlib import Path

from fastapi.testclient import TestClient

from agent import ToolServerAgent
from tool_server.app import app
from tool_server.tools.semantic_search import SemanticSearch

client = TestClient(app)


def assert_structured_error(response, status_code: int, tool_name: str, message: str | None = None):
    assert response.status_code == status_code
    body = response.json()
    assert isinstance(body, dict)
    assert body["tool"] == tool_name
    assert "error" in body
    if message is not None:
        assert body["error"] == message
    return body


class DummySemanticSearch:
    def search_documents(self, query: str, top_k: int = 5):
        if query == "explode":
            raise RuntimeError("forced failure")
        return [{"content": f"match for {query}", "file": "sample.txt", "score": 0.99}][:top_k]


def test_search_documents_valid(monkeypatch):
    monkeypatch.setattr("tool_server.app.get_semantic_search", lambda: DummySemanticSearch())
    response = client.post("/search_documents", json={"query": "vpn policy", "top_k": 1})
    assert response.status_code == 200
    body = response.json()
    assert body["tool"] == "search_documents"
    assert body["count"] == 1
    assert body["results"][0]["file"] == "sample.txt"


def test_search_documents_invalid_missing_query():
    response = client.post("/search_documents", json={"top_k": 2})
    body = assert_structured_error(response, 422, "search_documents", "Invalid request payload")
    assert "details" in body


def test_search_documents_blank_query(monkeypatch):
    monkeypatch.setattr("tool_server.app.get_semantic_search", lambda: DummySemanticSearch())
    response = client.post("/search_documents", json={"query": "   ", "top_k": 2})
    assert_structured_error(response, 400, "search_documents", "query must not be blank")


def test_search_documents_structured_error(monkeypatch):
    monkeypatch.setattr("tool_server.app.get_semantic_search", lambda: DummySemanticSearch())
    response = client.post("/search_documents", json={"query": "explode", "top_k": 2})
    assert_structured_error(response, 500, "search_documents", "forced failure")


def test_greet_tool2_valid_greeting():
    response = client.post("/greet_tool2", json={"message": "  Hello!!! "})
    assert response.status_code == 200
    assert response.json()["reply"] == "Hello from Harshwal Consultation"
    assert response.json()["used_tool"] is True


def test_greet_tool2_non_greeting():
    response = client.post("/greet_tool2", json={"message": "Tell me about VPN access"})
    assert response.status_code == 200
    assert response.json()["reply"] is None
    assert response.json()["used_tool"] is False


def test_greet_tool2_invalid_blank():
    response = client.post("/greet_tool2", json={"message": "   "})
    assert_structured_error(response, 400, "greet_tool2", "message must not be blank")


def test_greet_tool2_invalid_missing_message():
    response = client.post("/greet_tool2", json={})
    body = assert_structured_error(response, 422, "greet_tool2", "Invalid request payload")
    assert "details" in body


def test_greet_tool2_internal_error(monkeypatch):
    monkeypatch.setattr("tool_server.app.run_greet_tool2", lambda _message: (_ for _ in ()).throw(RuntimeError("greet failed")))
    response = client.post("/greet_tool2", json={"message": "hello"})
    assert_structured_error(response, 500, "greet_tool2", "greet failed")


def test_capabilities_endpoint():
    response = client.get("/capabilities")
    assert response.status_code == 200
    body = response.json()
    assert body["server"] == "Harshwal Consulting Tool Server"
    assert len(body["tools"]) == 3


def test_summarize_doc_txt_upload(monkeypatch):
    monkeypatch.setattr("tool_server.tools.summarize_doc.summarize_text", lambda text: "short summary")
    response = client.post(
        "/summarize_doc",
        files={"file": ("sample.txt", b"This is a sample text document.", "text/plain")},
    )
    assert response.status_code == 200
    assert response.json() == {"summary": "short summary"}


def test_summarize_doc_pdf_upload(monkeypatch):
    monkeypatch.setattr("tool_server.tools.summarize_doc.extract_text_from_upload", lambda name, data: "pdf text")
    monkeypatch.setattr("tool_server.tools.summarize_doc.summarize_text", lambda text: "pdf summary")
    response = client.post(
        "/summarize_doc",
        files={"file": ("dummy.pdf", b"%PDF-1.4 dummy", "application/pdf")},
    )
    assert response.status_code == 200
    assert response.json()["summary"] == "pdf summary"


def test_summarize_doc_docx_upload(monkeypatch):
    monkeypatch.setattr("tool_server.tools.summarize_doc.extract_text_from_upload", lambda name, data: "docx text")
    monkeypatch.setattr("tool_server.tools.summarize_doc.summarize_text", lambda text: "docx summary")
    response = client.post(
        "/summarize_doc",
        files={"file": ("dummy.docx", b"PK\x03\x04dummy", "application/vnd.openxmlformats-officedocument.wordprocessingml.document")},
    )
    assert response.status_code == 200
    assert response.json()["summary"] == "docx summary"


def test_summarize_doc_unsupported_file():
    response = client.post(
        "/summarize_doc",
        files={"file": ("bad.csv", b"a,b,c", "text/csv")},
    )
    body = assert_structured_error(response, 400, "summarize_doc")
    assert "Unsupported file type" in body["error"]


def test_summarize_doc_missing_file():
    response = client.post("/summarize_doc")
    body = assert_structured_error(response, 422, "summarize_doc", "Invalid request payload")
    assert "details" in body


def test_summarize_doc_internal_error(monkeypatch):
    monkeypatch.setattr("tool_server.tools.summarize_doc.summarize_text", lambda _text: (_ for _ in ()).throw(RuntimeError("summary failed")))
    response = client.post(
        "/summarize_doc",
        files={"file": ("sample.txt", b"This is a sample text document.", "text/plain")},
    )
    assert_structured_error(response, 500, "summarize_doc", "summary failed")


def test_semantic_search_prioritizes_remote_access_for_vpn_rules(tmp_path: Path):
    data_dir = tmp_path / "docs"
    data_dir.mkdir()
    (data_dir / "remote_access.txt").write_text(
        "Remote Access Policy\nRemote access requires the approved company VPN and multi-factor authentication.",
        encoding="utf-8",
    )
    (data_dir / "general_rules.txt").write_text(
        "General workplace rules cover attendance, conduct, and office behavior.",
        encoding="utf-8",
    )

    searcher = SemanticSearch(
        data_dir=data_dir,
        mapping_path=tmp_path / "mapping.json",
        index_path=tmp_path / "index.faiss",
        auto_build_if_missing=True,
    )

    results = searcher.search_documents("vpn rules", top_k=2)

    assert results
    assert results[0]["file"] == "remote_access.txt"


def _make_agent_without_runtime(monkeypatch) -> ToolServerAgent:
    monkeypatch.setattr(ToolServerAgent, "__post_init__", lambda self: None)
    agent = ToolServerAgent()
    agent.logs = []
    agent.conversation_history = []
    agent.max_history_messages = 12
    return agent


def test_agent_classifies_policy_query(monkeypatch):
    agent = _make_agent_without_runtime(monkeypatch)
    query = "What does the company policy say about VPN access and MFA?"
    assert agent._classify_query(query) == "policy_search"


def test_agent_classifies_devops_query(monkeypatch):
    agent = _make_agent_without_runtime(monkeypatch)
    query = "How do I deploy a Docker container on Kubernetes?"
    assert agent._classify_query(query) == "devops"


def test_agent_classifies_general_technical_query(monkeypatch):
    agent = _make_agent_without_runtime(monkeypatch)
    query = "What is DNS and how does it work?"
    assert agent._classify_query(query) == "technical"


def test_agent_classifies_mfa_definition_as_technical(monkeypatch):
    agent = _make_agent_without_runtime(monkeypatch)
    assert agent._classify_query("What is MFA") == "technical"


def test_agent_classifies_irrelevant_query(monkeypatch):
    agent = _make_agent_without_runtime(monkeypatch)
    query = "Who won the last cricket match?"
    assert agent._classify_query(query) == "irrelevant"


def test_agent_irrelevant_query_guardrail(monkeypatch):
    agent = _make_agent_without_runtime(monkeypatch)
    events = list(agent.run_stream("Who won the last cricket match?"))
    assert events[-1]["type"] == "final"
    assert events[-1]["final_answer"] == "Ask relevant Question. This system is built for DevOps team.\n\nNo tool used."


def test_agent_classifies_contextual_policy_followup(monkeypatch):
    agent = _make_agent_without_runtime(monkeypatch)
    agent.session_context = {"context_type": "policy_search", "last_user_query": "What does the company policy say about VPN and MFA?"}
    assert agent._classify_query("aur uske requirements kya hain?") == "contextual_policy_search"


def test_agent_classifies_contextual_summary_followup(monkeypatch):
    agent = _make_agent_without_runtime(monkeypatch)
    agent.session_context = {"context_type": "summary", "last_answer": "This file is about remote access controls."}
    assert agent._classify_query("usme key points kya the?") == "contextual_summary"


def test_uploaded_file_does_not_force_summary_for_unrelated_query(monkeypatch):
    agent = _make_agent_without_runtime(monkeypatch)
    query = (
        "Who won the last cricket match?\n\n"
        "There is an uploaded file available for this request. "
        "If summarization or file analysis is needed, use this exact file path: F:/tmp/resume.pdf"
    )
    assert agent._classify_query(query) == "irrelevant"


def test_uploaded_file_only_triggers_summary_for_file_referential_query(monkeypatch):
    agent = _make_agent_without_runtime(monkeypatch)
    query = (
        "Summarize this resume\n\n"
        "There is an uploaded file available for this request. "
        "If summarization or file analysis is needed, use this exact file path: F:/tmp/resume.pdf"
    )
    assert agent._classify_query(query) == "summary"


def test_agent_classifies_contextual_overlap_followup_without_marker(monkeypatch):
    agent = _make_agent_without_runtime(monkeypatch)
    agent.session_context = {
        "context_type": "devops",
        "last_user_query": "How do I secure VPN access?",
        "last_answer": "Use MFA for VPN access and require device compliance checks.",
    }
    assert agent._classify_query("MFA ka full form kya hai?") == "contextual_devops"


def test_agent_answers_contextual_followup_from_previous_answer(monkeypatch):
    agent = _make_agent_without_runtime(monkeypatch)
    agent.session_context = {
        "context_type": "devops",
        "last_user_query": "How do I secure VPN access?",
        "last_answer": "Use MFA for VPN access and require device compliance checks.",
    }
    monkeypatch.setattr(agent, "_answer_from_history_context", lambda user_query, context_type: "MFA stands for Multi-Factor Authentication.")
    events = list(agent.run_stream("MFA ka full form kya hai?"))
    assert events[-1]["type"] == "final"
    assert events[-1]["final_answer"] == "MFA stands for Multi-Factor Authentication.\n\nNo tool used."


def test_agent_answers_general_technical_query_without_guardrail(monkeypatch):
    agent = _make_agent_without_runtime(monkeypatch)
    monkeypatch.setattr(agent, "_answer_technical_query", lambda user_query: "DNS translates domain names to IP addresses.")
    events = list(agent.run_stream("What is DNS?"))
    assert events[-1]["type"] == "final"
    assert events[-1]["final_answer"] == "DNS translates domain names to IP addresses.\n\nNo tool used."


def test_agent_maintains_clean_session_history_across_turns(monkeypatch):
    agent = _make_agent_without_runtime(monkeypatch)
    monkeypatch.setattr(agent, "_answer_technical_query", lambda user_query: "DNS translates domain names to IP addresses.")
    monkeypatch.setattr(agent, "_answer_from_history_context", lambda user_query, context_type: "Port 53 is commonly used for DNS queries.")

    first_query = "What is DNS?\n\nAgent instruction: prefer top_k=3"
    second_query = "what about port 53?"

    first_events = list(agent.run_stream(first_query))
    second_events = list(agent.run_stream(second_query))

    assert first_events[-1]["final_answer"] == "DNS translates domain names to IP addresses.\n\nNo tool used."
    assert second_events[-1]["final_answer"] == "Port 53 is commonly used for DNS queries.\n\nNo tool used."
    assert agent.conversation_history == [
        {"role": "user", "content": "What is DNS?"},
        {"role": "assistant", "content": "DNS translates domain names to IP addresses.\n\nNo tool used."},
        {"role": "user", "content": "what about port 53?"},
        {"role": "assistant", "content": "Port 53 is commonly used for DNS queries.\n\nNo tool used."},
    ]


def test_agent_trims_session_history_to_recent_messages(monkeypatch):
    agent = _make_agent_without_runtime(monkeypatch)
    agent.max_history_messages = 4

    for idx in range(6):
        agent._append_conversation_entry("user", f"Question {idx}")

    assert agent.conversation_history == [
        {"role": "user", "content": "Question 2"},
        {"role": "user", "content": "Question 3"},
        {"role": "user", "content": "Question 4"},
        {"role": "user", "content": "Question 5"},
    ]


def test_agent_tracks_request_token_usage(monkeypatch):
    agent = _make_agent_without_runtime(monkeypatch)

    def fake_completion(**kwargs):
        return {
            "content": "DNS translates domain names to IP addresses.",
            "input_tokens": 42,
            "output_tokens": 11,
        }

    monkeypatch.setattr("agent.chat_completion_with_usage", fake_completion)

    events = list(agent.run_stream("What is DNS?"))

    assert events[-1]["final_answer"] == "DNS translates domain names to IP addresses.\n\nNo tool used."
    assert agent.request_metrics == {"input_tokens": 42, "output_tokens": 11}


def test_agent_resets_request_token_usage_each_turn(monkeypatch):
    agent = _make_agent_without_runtime(monkeypatch)
    calls = [
        {"content": "First answer.", "input_tokens": 10, "output_tokens": 4},
        {"content": "Second answer.", "input_tokens": 7, "output_tokens": 3},
    ]

    monkeypatch.setattr("agent.chat_completion_with_usage", lambda **kwargs: calls.pop(0))

    list(agent.run_stream("What is DNS?"))
    assert agent.request_metrics == {"input_tokens": 10, "output_tokens": 4}

    list(agent.run_stream("What is API?"))
    assert agent.request_metrics == {"input_tokens": 7, "output_tokens": 3}


def test_agent_falls_back_to_llm_when_policy_search_has_no_results(monkeypatch):
    agent = _make_agent_without_runtime(monkeypatch)
    monkeypatch.setattr(agent, "_call_tool", lambda tool_name, tool_input: {"results": []})
    monkeypatch.setattr(agent, "_answer_technical_query", lambda user_query: "MFA stands for Multi-Factor Authentication.")

    events = list(agent.run_stream("What does the company policy say about MFA full form?"))

    assert [event["type"] for event in events] == ["thought", "final"]
    assert events[-1]["final_answer"] == "MFA stands for Multi-Factor Authentication.\n\nNo tool used."


def test_agent_classifies_technical_followup_as_technical(monkeypatch):
    agent = _make_agent_without_runtime(monkeypatch)
    agent.session_context = {
        "context_type": "technical",
        "last_user_query": "What is DNS?",
        "last_answer": "DNS translates domain names to IP addresses.",
    }
    assert agent._classify_query("port 53 kis liye use hota hai?") == "technical"


def test_agent_focuses_search_results_on_high_signal_chunks(monkeypatch):
    agent = _make_agent_without_runtime(monkeypatch)
    results = [
        {"file": "remote_access.txt", "content": "VPN requires MFA.", "score": 0.31},
        {"file": "company_master_policy.txt", "content": "Use approved, encrypted, managed devices for work.", "score": 0.29},
        {"file": "company_master_policy.txt", "content": "General workplace rules apply.", "score": 0.18},
        {"file": "company_master_policy.txt", "content": "Another low-signal chunk.", "score": 0.12},
    ]

    focused = agent._focus_search_results(results)

    assert len(focused) == 2
    assert focused[0]["file"] == "remote_access.txt"
    assert focused[1]["content"] == "Use approved, encrypted, managed devices for work."


def test_policy_answer_uses_friendly_tool_name(monkeypatch):
    agent = _make_agent_without_runtime(monkeypatch)
    monkeypatch.setattr(agent, "_call_tool", lambda tool_name, tool_input: {"results": [{"content": "VPN requires MFA", "file": "policy.txt", "score": 0.95}]})
    monkeypatch.setattr(agent, "_answer_from_search_results", lambda user_query, observation: "VPN requires MFA according to policy.")
    events = list(agent.run_stream("What does the company policy say about VPN and MFA?"))
    assert events[-1]["final_answer"].endswith("Tools used for this query: Tool 1: RAG")
