from __future__ import annotations

import json
import os
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Generator

import httpx
from dotenv import load_dotenv
from openai_llm import chat_completion_with_usage, get_openai_model
from pydantic import BaseModel, Field
from tool_server.tools.greet_tool2 import run_greet_tool2


load_dotenv()

TOOL_DISPLAY_NAMES: dict[str, str] = {
    "search_documents": "Tool 1: RAG",
    "greet_tool2": "Tool 2: Greetings",
    "summarize_doc": "Tool 3: Summarize",
}

CONTEXT_STOPWORDS = {
    "a",
    "an",
    "and",
    "are",
    "aur",
    "about",
    "above",
    "briefly",
    "can",
    "detail",
    "details",
    "do",
    "does",
    "explain",
    "for",
    "from",
    "hai",
    "in",
    "is",
    "it",
    "ka",
    "ke",
    "ki",
    "kya",
    "main",
    "me",
    "more",
    "of",
    "or",
    "please",
    "previous",
    "response",
    "tell",
    "that",
    "the",
    "this",
    "to",
    "uska",
    "uske",
    "usko",
    "usme",
    "what",
}


class AgentDecision(BaseModel):
    thought: str = Field(..., description="Current reasoning step")
    action: str = Field(..., description="Tool name or FINAL")
    action_input: dict[str, Any] = Field(default_factory=dict)
    final_answer: str | None = None


@dataclass
class ToolServerAgent:
    base_url: str = "http://127.0.0.1:8000"
    model_name: str = "gpt-4o-mini"
    max_steps: int = 4
    max_history_messages: int = 12
    conversation_history: list[dict[str, str]] = field(default_factory=list)
    session_context: dict[str, Any] = field(default_factory=dict)
    logs: list[dict[str, Any]] = field(default_factory=list)
    request_metrics: dict[str, int] = field(default_factory=lambda: {"input_tokens": 0, "output_tokens": 0})

    def __post_init__(self) -> None:
        self.client = httpx.Client(timeout=60.0)
        self.model_name = get_openai_model(self.model_name)
        self.capabilities = self.discover_tools()

    def _llm_text(
        self,
        prompt: str,
        *,
        system_prompt: str = "You are a helpful assistant.",
        temperature: float = 0.2,
        max_tokens: int = 400,
        json_mode: bool = False,
    ) -> str:
        result = chat_completion_with_usage(
            user_prompt=prompt,
            system_prompt=system_prompt,
            model=self.model_name,
            temperature=temperature,
            max_tokens=max_tokens,
            json_mode=json_mode,
        )
        self.request_metrics["input_tokens"] += int(result["input_tokens"])
        self.request_metrics["output_tokens"] += int(result["output_tokens"])
        return str(result["content"])

    def _reset_request_metrics(self) -> None:
        self.request_metrics = {"input_tokens": 0, "output_tokens": 0}

    def discover_tools(self) -> dict[str, Any]:
        response = self.client.get(f"{self.base_url}/capabilities")
        response.raise_for_status()
        return response.json()

    def _tool_prompt(self) -> str:
        return json.dumps(self.capabilities["tools"], indent=2)

    def _build_prompt(self, user_query: str, scratchpad: list[dict[str, Any]]) -> str:
        history_text = json.dumps(self.conversation_history[-6:], indent=2)
        scratchpad_text = json.dumps(scratchpad, indent=2)
        return (
            "You are a ReAct-style agent for a DevOps, IT, and company-policy assistant. Decide whether to call one of the available tools or answer directly. "
            "Always return JSON with keys: thought, action, action_input, final_answer. "
            "Use action=FINAL only when you can answer the user. "
            "If the user asks about company policies, internal documents, security rules, VPN, MFA, remote access, IAM, passwords, retention, compliance, or similar internal policy topics, use search_documents instead of answering from chat memory. "
            "If the user asks to summarize a local file, use summarize_doc with {'file_path': '...'} as input.\n\n"
            "If the query is a general IT or technical question, answer it directly even when it is not strictly DevOps. "
            "Only use the irrelevant-question guardrail for clearly non-technical and non-IT questions. "
            "However, if the user is clearly asking a follow-up question about the immediately previous answer, answer from the recent conversation context even when that follow-up is not directly DevOps-specific.\n\n"
            f"Available tools:\n{self._tool_prompt()}\n\n"
            f"Conversation history:\n{history_text}\n\n"
            f"Scratchpad:\n{scratchpad_text}\n\n"
            f"User query: {user_query}"
        )

    def _primary_user_message(self, user_query: str) -> str:
        primary = user_query.split("\n\nAgent instruction:", 1)[0]
        primary = primary.split("\n\nThere is an uploaded file available for this request.", 1)[0]
        return primary.strip()

    def _append_conversation_entry(self, role: str, content: str) -> None:
        entry_content = content.strip()
        if role == "user":
            entry_content = self._primary_user_message(entry_content)
        self.conversation_history.append({"role": role, "content": entry_content})
        if len(self.conversation_history) > self.max_history_messages:
            self.conversation_history = self.conversation_history[-self.max_history_messages :]

    def _is_greeting_query(self, user_query: str) -> bool:
        return run_greet_tool2(self._primary_user_message(user_query)) is not None

    def _normalize_query(self, user_query: str) -> str:
        primary = self._primary_user_message(user_query).lower()
        primary = re.sub(r"[^a-z0-9\s]", " ", primary)
        return re.sub(r"\s+", " ", primary).strip()

    def _extract_file_path_from_query(self, user_query: str) -> str | None:
        match = re.search(r"use this exact file path:\s*(.+)$", user_query, re.IGNORECASE | re.DOTALL)
        if not match:
            return None
        return match.group(1).strip().strip('"')

    def _extract_preferred_top_k_from_query(self, user_query: str) -> int:
        match = re.search(r"prefer\s+top_k\s*=\s*(\d+)", user_query, re.IGNORECASE)
        if not match:
            return 3
        return max(1, min(int(match.group(1)), 20))

    def _is_summary_query(self, user_query: str) -> bool:
        lowered = self._normalize_query(user_query)
        summary_terms = (
            "summarize",
            "summarise",
            "summary",
            "summarize the uploaded file",
            "summarise the uploaded file",
            "summarize this file",
            "summarize the document",
            "summary of this file",
        )
        return any(term in lowered for term in summary_terms)

    def _is_file_referential_query(self, user_query: str) -> bool:
        normalized = self._primary_user_message(user_query).lower()
        normalized = re.sub(r"[^a-z0-9\s]", " ", normalized)
        normalized = re.sub(r"\s+", " ", normalized).strip()
        file_reference_terms = (
            "uploaded file",
            "this file",
            "the file",
            "document",
            "this document",
            "the document",
            "pdf",
            "docx",
            "txt file",
            "resume",
            "cv",
            "profile",
        )
        return any(term in normalized for term in file_reference_terms)

    def _contains_keyword(self, normalized_query: str, keywords: tuple[str, ...]) -> bool:
        return any(keyword in normalized_query for keyword in keywords)

    def _is_definition_query(self, user_query: str) -> bool:
        normalized = self._normalize_query(user_query)
        definition_patterns = (
            "what is ",
            "what are ",
            "define ",
            "meaning of ",
            "full form of ",
            "stands for ",
            "explain ",
        )
        return any(normalized.startswith(pattern) for pattern in definition_patterns)

    def _is_general_technical_definition_query(self, user_query: str) -> bool:
        normalized = self._normalize_query(user_query)
        explicit_policy_markers = (
            "policy",
            "company policy",
            "handbook",
            "according to policy",
            "what does the company policy say",
            "rules",
            "requirements",
            "remote access",
            "vpn access",
        )
        return (
            self._is_definition_query(user_query)
            and self._is_technical_query(user_query)
            and not self._contains_keyword(normalized, explicit_policy_markers)
        )

    def _is_policy_query(self, user_query: str) -> bool:
        normalized = self._normalize_query(user_query)
        policy_keywords = (
            "policy",
            "policies",
            "company policy",
            "company document",
            "company documents",
            "internal document",
            "internal documents",
            "handbook",
            "compliance",
            "vpn",
            "mfa",
            "multifactor",
            "remote access",
            "password",
            "passwords",
            "acceptable use",
            "endpoint security",
            "classification",
            "data retention",
            "cloud storage",
            "email security",
            "retention",
            "iam",
            "identity access",
            "incident",
            "change management",
            "vendor risk",
            "privacy",
            "remote work",
            "training",
            "enforcement",
        )
        explicit_doc_phrases = (
            "what does the company policy say",
            "what does the policy say",
            "according to policy",
            "according to the policy",
            "search the policy",
            "search the document",
            "search the docs",
            "company rules",
        )
        return self._contains_keyword(normalized, policy_keywords + explicit_doc_phrases)

    def _is_devops_query(self, user_query: str) -> bool:
        normalized = self._normalize_query(user_query)
        devops_keywords = (
            "devops",
            "ci cd",
            "cicd",
            "pipeline",
            "pipelines",
            "deployment",
            "deploy",
            "docker",
            "container",
            "containers",
            "kubernetes",
            "k8s",
            "helm",
            "terraform",
            "ansible",
            "jenkins",
            "github actions",
            "gitlab",
            "aws",
            "azure",
            "gcp",
            "linux",
            "server",
            "nginx",
            "prometheus",
            "grafana",
            "monitoring",
            "logging",
            "observability",
            "sre",
            "infrastructure",
            "iac",
            "cluster",
            "pod",
            "pods",
            "ingress",
            "load balancer",
            "reverse proxy",
            "artifact",
            "registry",
            "gitops",
        )
        return self._contains_keyword(normalized, devops_keywords)

    def _is_technical_query(self, user_query: str) -> bool:
        normalized = self._normalize_query(user_query)
        technical_keywords = (
            "api",
            "apis",
            "app",
            "application",
            "auth",
            "authentication",
            "authorization",
            "backend",
            "bug",
            "cache",
            "code",
            "coding",
            "computer",
            "cors",
            "cpu",
            "database",
            "db",
            "debug",
            "dns",
            "endpoint",
            "error",
            "frontend",
            "git",
            "github",
            "html",
            "http",
            "https",
            "ip address",
            "java",
            "javascript",
            "json",
            "jwt",
            "memory",
            "mfa",
            "network",
            "oauth",
            "port",
            "programming",
            "python",
            "react",
            "rest api",
            "router",
            "sdk",
            "software",
            "sql",
            "ssl",
            "tcp",
            "technical",
            "technology",
            "tls",
            "token",
            "ui",
            "url",
            "vpn",
            "web",
            "wifi",
            "iam",
        )
        return self._contains_keyword(normalized, technical_keywords)

    def _classify_explicit_query(self, user_query: str) -> str:
        if self._is_greeting_query(user_query):
            return "greeting"
        if self._is_summary_query(user_query):
            return "summary"
        if self._is_general_technical_definition_query(user_query):
            return "technical"
        if self._is_policy_query(user_query):
            return "policy_search"
        if self._is_devops_query(user_query):
            return "devops"
        if self._is_technical_query(user_query):
            return "technical"
        return "irrelevant"

    def _display_tool_name(self, tool_name: str) -> str:
        return TOOL_DISPLAY_NAMES.get(tool_name, tool_name)

    def _looks_like_followup_query(self, user_query: str) -> bool:
        normalized = self._normalize_query(user_query)
        if not normalized:
            return False

        followup_markers = (
            "usme",
            "isme",
            "issme",
            "isko",
            "iska",
            "iske",
            "uska",
            "usko",
            "uske",
            "isko explain",
            "usme kya",
            "isme kya",
            "aur",
            "also",
            "what about",
            "how about",
            "tell me more",
            "more detail",
            "more details",
            "explain more",
            "elaborate",
            "briefly",
            "shorter",
            "main points",
            "key points",
            "from this",
            "from that",
            "in this",
            "in that",
            "above",
            "previous",
            "last answer",
            "last response",
        )
        if normalized in {"aur", "also", "more", "elaborate", "shorter", "briefly"}:
            return True
        if any(marker in normalized for marker in followup_markers):
            return True
        return False

    def _context_tokens(self, text: str) -> set[str]:
        return {
            token
            for token in re.findall(r"[a-z0-9]+", text.lower())
            if len(token) >= 2 and token not in CONTEXT_STOPWORDS
        }

    def _is_contextual_reference_query(self, user_query: str) -> bool:
        context_type = self.session_context.get("context_type")
        if context_type not in {"summary", "policy_search", "devops", "technical"}:
            return False

        if self._looks_like_followup_query(user_query):
            return True

        previous_text = " ".join(
            filter(
                None,
                [
                    str(self.session_context.get("last_user_query", "")),
                    str(self.session_context.get("last_answer", "")),
                ],
            )
        )
        current_tokens = self._context_tokens(self._primary_user_message(user_query))
        previous_tokens = self._context_tokens(previous_text)
        overlap = current_tokens & previous_tokens

        if len(overlap) >= 2:
            return True
        if len(overlap) == 1 and len(current_tokens) <= 6:
            token = next(iter(overlap))
            return len(token) >= 3
        return False

    def _classify_query(self, user_query: str) -> str:
        context_type = self.session_context.get("context_type")
        if context_type and self._is_contextual_reference_query(user_query):
            return f"contextual_{context_type}"

        explicit_type = self._classify_explicit_query(user_query)
        if explicit_type != "irrelevant":
            return explicit_type

        file_path = self._extract_file_path_from_query(user_query)
        if file_path and self._is_file_referential_query(user_query):
            return "summary"
        return "irrelevant"

    def _update_session_context(
        self,
        *,
        context_type: str,
        current_query: str,
        last_answer: str,
        last_tool: str | None = None,
        file_path: str | None = None,
    ) -> None:
        self.session_context.update(
            {
                "context_type": context_type,
                "last_user_query": self._primary_user_message(current_query),
                "last_answer": last_answer,
                "last_tool": last_tool,
            }
        )
        if file_path:
            self.session_context["last_file_path"] = file_path

    def _recent_conversation_window(self, limit: int = 6) -> list[dict[str, str]]:
        return self.conversation_history[-limit:]

    def _answer_from_history_context(self, user_query: str, context_type: str) -> str:
        history_text = json.dumps(self._recent_conversation_window(), indent=2)
        context_label = {
            "summary": "a previously summarized uploaded document",
            "policy_search": "a previous company-policy retrieval result",
            "devops": "a previous DevOps discussion",
            "technical": "a previous technical discussion",
        }.get(context_type, "the recent conversation")
        prompt = (
            f"You are answering a follow-up question based on {context_label}. "
            "Use only the recent conversation context below. "
            "If the follow-up cannot be answered from that context alone, say that the available context is limited.\n\n"
            f"Recent conversation: {history_text}\n\n"
            f"Current user follow-up: {self._primary_user_message(user_query)}"
        )
        response = self._llm_text(prompt, temperature=0.2, max_tokens=300)
        return self._clean_generated_answer(response)

    def _build_contextual_policy_query(self, user_query: str) -> str:
        previous_query = self.session_context.get("last_user_query", "")
        current_query = self._primary_user_message(user_query)
        if previous_query:
            return f"Previous topic: {previous_query}. Follow-up question: {current_query}"
        return current_query

    def _clean_generated_answer(self, answer: str) -> str:
        cleaned = answer.strip()
        cleaned = re.sub(r"^No tool used\.\s*", "", cleaned, flags=re.IGNORECASE)
        cleaned = re.sub(r"\n\nTools used for this query:.*$", "", cleaned, flags=re.IGNORECASE | re.DOTALL)
        return cleaned.strip()

    def _focus_search_results(self, results: list[dict[str, Any]], limit: int = 4) -> list[dict[str, Any]]:
        if not results:
            return []

        ranked = sorted(results, key=lambda item: float(item.get("score", 0.0)), reverse=True)
        top_score = float(ranked[0].get("score", 0.0))
        minimum_score = max(top_score * 0.7, top_score - 0.08)

        focused: list[dict[str, Any]] = []
        seen_chunks: set[tuple[str, str]] = set()
        for item in ranked:
            score = float(item.get("score", 0.0))
            chunk_key = (str(item.get("file", "")), str(item.get("content", "")))
            if chunk_key in seen_chunks:
                continue
            if score < minimum_score and focused:
                continue
            focused.append(item)
            seen_chunks.add(chunk_key)
            if len(focused) >= limit:
                break

        return focused or ranked[:limit]

    def _should_fallback_from_policy_search(self, user_query: str, observation: Any) -> bool:
        if not isinstance(observation, dict):
            return True

        results = observation.get("results", [])
        if not results:
            return True

        focused_results = self._focus_search_results(results, limit=2)
        if not focused_results:
            return True

        top_score = float(focused_results[0].get("score", 0.0))
        if top_score < 0.12:
            return True

        if self._is_definition_query(user_query):
            combined_text = " ".join(str(item.get("content", "")) for item in focused_results).lower()
            acronym_match = re.search(r"\b([A-Z]{2,})\b", self._primary_user_message(user_query))
            if acronym_match:
                acronym = acronym_match.group(1)
                known_expansions = {
                    "MFA": "multi-factor authentication",
                    "VPN": "virtual private network",
                    "IAM": "identity and access management",
                }
                expected_phrase = known_expansions.get(acronym)
                if expected_phrase and expected_phrase not in combined_text:
                    return True

        return False

    def _answer_from_search_results(self, user_query: str, observation: Any) -> str:
        results = observation.get("results", []) if isinstance(observation, dict) else []
        if not results:
            return "I could not find a relevant company policy passage for that question."

        focused_results = self._focus_search_results(results)

        prompt = (
            "You are answering a company-policy question strictly from retrieved internal document passages. "
            "Write a concise answer using only the retrieved results below. "
            "If the answer is not fully supported, say that the retrieved passages do not fully cover it.\n\n"
            f"User question: {self._primary_user_message(user_query)}\n\n"
            f"Retrieved results: {json.dumps(focused_results, indent=2)}"
        )
        response = self._llm_text(prompt, temperature=0.2, max_tokens=320)
        answer = self._clean_generated_answer(response)
        if not answer:
            top_match = focused_results[0]
            return top_match.get("content", "I found policy results, but could not summarize them.")
        return answer

    def _answer_technical_query(self, user_query: str) -> str:
        prompt = (
            "You are a concise technical assistant. Answer the user directly. "
            "Do not mention tools unless one was used. Keep the answer practical, correct, and focused on IT or technical details.\n\n"
            f"User question: {self._primary_user_message(user_query)}"
        )
        response = self._llm_text(prompt, temperature=0.2, max_tokens=280)
        return self._clean_generated_answer(response)

    def _irrelevant_query_message(self) -> str:
        return "Ask relevant Question. This system is built for DevOps team."

    def _yield_direct_tool_result(
        self,
        *,
        thought: str,
        tool_name: str,
        tool_input: dict[str, Any],
        observation: Any,
        final_answer: str,
    ) -> Generator[dict[str, Any], None, dict[str, Any]]:
        thought_event = {"type": "thought", "step": 1, "thought": thought}
        self.logs.append(thought_event)
        yield thought_event

        tool_event = {
            "type": "tool",
            "step": 1,
            "tool": tool_name,
            "tool_input": tool_input,
            "observation": observation,
        }
        self.logs.append(tool_event)
        yield tool_event

        final = {"type": "final", "final_answer": final_answer, "logs": self.logs}
        self._append_conversation_entry("assistant", final_answer)
        yield final
        return {"final_answer": final_answer, "logs": self.logs}

    def _parse_decision(self, raw: str) -> AgentDecision:
        cleaned = raw.strip()
        if cleaned.startswith("```"):
            lines = cleaned.splitlines()
            if lines and lines[0].startswith("```"):
                lines = lines[1:]
            if lines and lines[-1].strip() == "```":
                lines = lines[:-1]
            cleaned = "\n".join(lines).strip()
        data = json.loads(cleaned)
        if data.get("action_input") is None:
            data["action_input"] = {}
        return AgentDecision.model_validate(data)

    def _call_tool(self, tool_name: str, tool_input: dict[str, Any]) -> Any:
        try:
            if tool_name == "search_documents":
                response = self.client.post(f"{self.base_url}/search_documents", json=tool_input)
                return response.json()
            if tool_name == "greet_tool2":
                response = self.client.post(f"{self.base_url}/greet_tool2", json=tool_input)
                return response.json()
            if tool_name == "summarize_doc":
                file_path_value = tool_input.get("file_path")
                if not file_path_value:
                    return {"error": "summarize_doc requires file_path in the tool input."}
                file_path = Path(file_path_value)
                if not file_path.exists():
                    return {"error": f"Uploaded file not found: {file_path}"}
                with file_path.open("rb") as handle:
                    response = self.client.post(
                        f"{self.base_url}/summarize_doc",
                        files={"file": (file_path.name, handle, "application/octet-stream")},
                    )
                return response.json()
            return {"error": f"Unknown tool: {tool_name}"}
        except Exception as exc:  # noqa: BLE001
            return {"error": str(exc), "tool": tool_name}

    def _fallback_final_answer(self, user_query: str, scratchpad: list[dict[str, Any]]) -> str:
        if not scratchpad:
            return "Reached max reasoning steps before producing a final answer."

        prompt = (
            "You are finishing a tool-using agent run. "
            "Based only on the user's query and the tool observations below, write the final user-facing answer. "
            f"If any tool was used, mention the friendly tool names in a short final sentence. Friendly names: {json.dumps(TOOL_DISPLAY_NAMES)}.\n\n"
            f"User query: {user_query}\n\n"
            f"Tool observations: {json.dumps(scratchpad, indent=2)}"
        )
        return self._llm_text(prompt, temperature=0.2, max_tokens=320)

    def run_stream(self, user_query: str) -> Generator[dict[str, Any], None, dict[str, Any]]:
        scratchpad: list[dict[str, Any]] = []
        self.logs = []
        self._reset_request_metrics()
        self._append_conversation_entry("user", user_query)
        query_type = self._classify_query(user_query)

        if query_type == "greeting":
            tool_input = {"message": self._primary_user_message(user_query)}
            observation = self._call_tool("greet_tool2", tool_input)
            reply = observation.get("reply") or "Hello from Harshwal Consultation"
            final_answer = reply
            self._update_session_context(
                context_type="greeting",
                current_query=user_query,
                last_answer=final_answer,
                last_tool="greet_tool2",
            )
            yield from self._yield_direct_tool_result(
                thought="The user message is a greeting, so the deterministic greeting tool should be used.",
                tool_name="greet_tool2",
                tool_input=tool_input,
                observation=observation,
                final_answer=final_answer,
            )
            return {"final_answer": final_answer, "logs": self.logs}

        file_path = self._extract_file_path_from_query(user_query)
        if query_type == "summary" and file_path:
            tool_input = {"file_path": file_path}
            observation = self._call_tool("summarize_doc", tool_input)
            summary = observation.get("summary") or observation.get("error", "")
            final_answer = f"{summary}\n\nTools used for this query: {self._display_tool_name('summarize_doc')}"
            self._update_session_context(
                context_type="summary",
                current_query=user_query,
                last_answer=summary,
                last_tool="summarize_doc",
                file_path=file_path,
            )
            yield from self._yield_direct_tool_result(
                thought="The user requested a summary for the uploaded file, so the document summarization tool should be used directly.",
                tool_name="summarize_doc",
                tool_input=tool_input,
                observation=observation,
                final_answer=final_answer,
            )
            return {"final_answer": final_answer, "logs": self.logs}

        if query_type == "summary" and not file_path:
            if self.session_context.get("context_type") == "summary":
                contextual_answer = self._answer_from_history_context(user_query, "summary")
                final_answer = f"{contextual_answer}\n\nNo tool used."
                self._update_session_context(
                    context_type="summary",
                    current_query=user_query,
                    last_answer=contextual_answer,
                    last_tool=None,
                    file_path=self.session_context.get("last_file_path"),
                )
            else:
                final_answer = "Please upload a document file before requesting a summary.\n\nNo tool used."
            final = {"type": "final", "final_answer": final_answer, "logs": self.logs}
            self._append_conversation_entry("assistant", final_answer)
            yield final
            return {"final_answer": final_answer, "logs": self.logs}

        if query_type == "policy_search":
            top_k = self._extract_preferred_top_k_from_query(user_query)
            tool_input = {"query": self._primary_user_message(user_query), "top_k": top_k}
            observation = self._call_tool("search_documents", tool_input)
            if self._should_fallback_from_policy_search(user_query, observation):
                direct_answer = self._answer_technical_query(user_query)
                final_answer = f"{direct_answer}\n\nNo tool used."
                self._update_session_context(
                    context_type="technical",
                    current_query=user_query,
                    last_answer=direct_answer,
                    last_tool=None,
                )
                thought_event = {
                    "type": "thought",
                    "step": 1,
                    "thought": "The retrieved policy passages are missing or insufficient for this query, so answer directly from the language model without using a tool response.",
                }
                self.logs.append(thought_event)
                yield thought_event
                final = {"type": "final", "final_answer": final_answer, "logs": self.logs}
                self._append_conversation_entry("assistant", final_answer)
                yield final
                return {"final_answer": final_answer, "logs": self.logs}
            answer = self._answer_from_search_results(user_query, observation)
            final_answer = f"{answer}\n\nTools used for this query: {self._display_tool_name('search_documents')}"
            self._update_session_context(
                context_type="policy_search",
                current_query=user_query,
                last_answer=answer,
                last_tool="search_documents",
            )
            yield from self._yield_direct_tool_result(
                thought="The current user turn asks about company policy or internal documents, so semantic document search should be used directly.",
                tool_name="search_documents",
                tool_input=tool_input,
                observation=observation,
                final_answer=final_answer,
            )
            return {"final_answer": final_answer, "logs": self.logs}

        if query_type == "contextual_policy_search":
            top_k = self._extract_preferred_top_k_from_query(user_query)
            contextual_query = self._build_contextual_policy_query(user_query)
            tool_input = {"query": contextual_query, "top_k": top_k}
            observation = self._call_tool("search_documents", tool_input)
            if self._should_fallback_from_policy_search(user_query, observation):
                direct_answer = self._answer_technical_query(user_query)
                final_answer = f"{direct_answer}\n\nNo tool used."
                self._update_session_context(
                    context_type="technical",
                    current_query=user_query,
                    last_answer=direct_answer,
                    last_tool=None,
                )
                thought_event = {
                    "type": "thought",
                    "step": 1,
                    "thought": "The policy follow-up is not supported by the retrieved passages, so answer directly from the language model without using a tool response.",
                }
                self.logs.append(thought_event)
                yield thought_event
                final = {"type": "final", "final_answer": final_answer, "logs": self.logs}
                self._append_conversation_entry("assistant", final_answer)
                yield final
                return {"final_answer": final_answer, "logs": self.logs}
            answer = self._answer_from_search_results(user_query, observation)
            final_answer = f"{answer}\n\nTools used for this query: {self._display_tool_name('search_documents')}"
            self._update_session_context(
                context_type="policy_search",
                current_query=user_query,
                last_answer=answer,
                last_tool="search_documents",
            )
            yield from self._yield_direct_tool_result(
                thought="The current user turn is a follow-up to a company-policy topic, so semantic search should reuse the previous topic context.",
                tool_name="search_documents",
                tool_input=tool_input,
                observation=observation,
                final_answer=final_answer,
            )
            return {"final_answer": final_answer, "logs": self.logs}

        if query_type == "irrelevant":
            final_answer = f"{self._irrelevant_query_message()}\n\nNo tool used."
            final = {"type": "final", "final_answer": final_answer, "logs": self.logs}
            self._append_conversation_entry("assistant", final_answer)
            yield final
            return {"final_answer": final_answer, "logs": self.logs}

        if query_type in {"devops", "technical"}:
            direct_answer = self._answer_technical_query(user_query)
            final_answer = f"{direct_answer}\n\nNo tool used."
            self._update_session_context(
                context_type=query_type,
                current_query=user_query,
                last_answer=direct_answer,
                last_tool=None,
            )
            final = {"type": "final", "final_answer": final_answer, "logs": self.logs}
            self._append_conversation_entry("assistant", final_answer)
            yield final
            return {"final_answer": final_answer, "logs": self.logs}

        if query_type in {"contextual_summary", "contextual_devops", "contextual_technical"}:
            context_type = query_type.removeprefix("contextual_")
            contextual_answer = self._answer_from_history_context(user_query, context_type)
            final_answer = f"{contextual_answer}\n\nNo tool used."
            self._update_session_context(
                context_type=context_type,
                current_query=user_query,
                last_answer=contextual_answer,
                last_tool=None,
                file_path=self.session_context.get("last_file_path"),
            )
            final = {"type": "final", "final_answer": final_answer, "logs": self.logs}
            self._append_conversation_entry("assistant", final_answer)
            yield final
            return {"final_answer": final_answer, "logs": self.logs}

        for step in range(1, self.max_steps + 1):
            prompt = self._build_prompt(user_query, scratchpad)
            raw = self._llm_text(
                prompt,
                system_prompt="You are a strict ReAct planner. Return only valid JSON.",
                temperature=0.0,
                max_tokens=420,
                json_mode=True,
            )
            try:
                decision = self._parse_decision(raw)
            except Exception as exc:  # noqa: BLE001
                final = {
                    "final_answer": f"Failed to parse agent decision JSON: {exc}. Raw output: {raw}",
                    "logs": self.logs,
                }
                self._append_conversation_entry("assistant", final["final_answer"])
                yield {"type": "final", **final}
                return final

            thought_event = {"type": "thought", "step": step, "thought": decision.thought}
            self.logs.append(thought_event)
            yield thought_event

            if decision.action == "FINAL":
                final_answer = decision.final_answer or "No final answer produced."
                final = {"final_answer": final_answer, "logs": self.logs}
                self._append_conversation_entry("assistant", final_answer)
                yield {"type": "final", **final}
                return final

            if decision.action == "summarize_doc" and "file_path" not in decision.action_input:
                inferred_file_path = self._extract_file_path_from_query(user_query)
                if inferred_file_path:
                    decision.action_input["file_path"] = inferred_file_path

            observation = self._call_tool(decision.action, decision.action_input)
            tool_event = {
                "type": "tool",
                "step": step,
                "tool": decision.action,
                "tool_input": decision.action_input,
                "observation": observation,
            }
            self.logs.append(tool_event)
            scratchpad.append(tool_event)
            yield tool_event

        final_answer = self._fallback_final_answer(user_query, scratchpad)
        final = {"final_answer": final_answer, "logs": self.logs}
        self._append_conversation_entry("assistant", final_answer)
        yield {"type": "final", **final}
        return final


if __name__ == "__main__":
    agent = ToolServerAgent()
    sample = "Search the policy docs for remote access requirements and answer in one paragraph."
    for event in agent.run_stream(sample):
        print(json.dumps(event, indent=2, default=str))
