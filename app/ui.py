from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from time import perf_counter
from typing import Any

import gradio as gr

from agent import TOOL_DISPLAY_NAMES, ToolServerAgent

BASE_URL = "http://127.0.0.1:8000"

CUSTOM_CSS = """
html, body, .gradio-container {
    transition: background-color 0.2s ease, color 0.2s ease;
}

html[data-theme='light'], html[data-theme='light'] body, html[data-theme='light'] .gradio-container {
    background: #f6f7fb;
    color: #18202a;
}

html[data-theme='light'] {
    --body-text-color: #18202a;
    --body-text-color-subdued: #3c4758;
    --color-accent: #0f6cbd;
    --background-fill-primary: #f6f7fb;
    --background-fill-secondary: #eef3f9;
    --block-background-fill: #ffffff;
    --block-border-color: #d7ddea;
    --input-background-fill: #ffffff;
    --button-primary-background-fill: #0f6cbd;
    --button-primary-text-color: #ffffff;
    --button-secondary-background-fill: #ffffff;
    --button-secondary-text-color: #18202a;
}

html[data-theme='light'] *,
html[data-theme='light'] *::before,
html[data-theme='light'] *::after {
    color: #18202a;
}

html[data-theme='light'] .block,
html[data-theme='light'] .gr-group,
html[data-theme='light'] .gr-box,
html[data-theme='light'] .gr-panel,
html[data-theme='light'] .gradio-container .panel-wrap,
html[data-theme='light'] .gradio-container .form,
html[data-theme='light'] .gradio-container .contain,
html[data-theme='light'] .gradio-container .wrap,
html[data-theme='light'] .gradio-container .gap,
html[data-theme='light'] .gradio-container .container,
html[data-theme='light'] .gradio-container .column,
html[data-theme='light'] .gradio-container .row,
html[data-theme='light'] .gradio-container .styler,
html[data-theme='light'] .gradio-container .tabitem,
html[data-theme='light'] .gradio-container .tabs,
html[data-theme='light'] .gradio-container .tab-nav,
html[data-theme='light'] .gradio-container .tabitem > div,
html[data-theme='light'] .gradio-container .accordion,
html[data-theme='light'] .gradio-container .label-wrap,
html[data-theme='light'] .gradio-container .scroll-hide,
html[data-theme='light'] .gradio-container .message-wrap,
html[data-theme='light'] .gradio-container .bubble-wrap,
html[data-theme='light'] .gradio-container .chatbot,
html[data-theme='light'] .gradio-container .generating,
html[data-theme='light'] .gradio-container [class*='panel'],
html[data-theme='light'] .gradio-container [class*='wrap'],
html[data-theme='light'] .gradio-container [class*='container'] {
    background: #ffffff;
    color: #18202a;
    border-color: #d7ddea;
}

html[data-theme='light'] .gradio-container .app,
html[data-theme='light'] .gradio-container .main,
html[data-theme='light'] .gradio-container .root,
html[data-theme='light'] .gradio-container .gradio-container,
html[data-theme='light'] .gradio-container .block-wrap {
    background: #f6f7fb;
}

html[data-theme='light'] textarea,
html[data-theme='light'] input,
html[data-theme='light'] select,
html[data-theme='light'] button,
html[data-theme='light'] .gradio-container .input-container,
html[data-theme='light'] .gradio-container .input-wrapper,
html[data-theme='light'] .gradio-container .wrap-inner {
    background: #ffffff;
    color: #18202a !important;
    border-color: #d7ddea;
}

html[data-theme='light'] label,
html[data-theme='light'] .prose,
html[data-theme='light'] .prose p,
html[data-theme='light'] .prose strong,
html[data-theme='light'] .prose li,
html[data-theme='light'] .gradio-markdown,
html[data-theme='light'] .gradio-markdown p,
html[data-theme='light'] .gradio-markdown h1,
html[data-theme='light'] .gradio-markdown h2,
html[data-theme='light'] .gradio-markdown h3,
html[data-theme='light'] .gradio-markdown li,
html[data-theme='light'] .gr-form,
html[data-theme='light'] .gr-textbox,
html[data-theme='light'] .gr-button,
html[data-theme='light'] .gr-slider,
html[data-theme='light'] .gr-radio,
html[data-theme='light'] .gr-file,
html[data-theme='light'] .gr-accordion,
html[data-theme='light'] .message,
html[data-theme='light'] .message p,
html[data-theme='light'] .message strong,
html[data-theme='light'] .message li,
html[data-theme='light'] .chatbot,
html[data-theme='light'] .chatbot * {
    color: #18202a !important;
}

html[data-theme='light'] .placeholder,
html[data-theme='light'] ::placeholder,
html[data-theme='light'] .gradio-container .secondary-text {
    color: #4b5565 !important;
    opacity: 1;
}

html[data-theme='light'] .message.user {
    background: #e8f1fb;
    border: 1px solid #c7dbf5;
}

html[data-theme='light'] .message.bot {
    background: #ffffff;
    border: 1px solid #d7ddea;
}

html[data-theme='light'] .gradio-container .message,
html[data-theme='light'] .gradio-container .message-wrap,
html[data-theme='light'] .gradio-container .chatbot .message,
html[data-theme='light'] .gradio-container .chatbot .message-wrap {
    background: transparent;
}

html[data-theme='light'] .gradio-container .accordion-header,
html[data-theme='light'] .gradio-container .accordion-body,
html[data-theme='light'] .gradio-container details,
html[data-theme='light'] .gradio-container summary {
    background: #ffffff;
    color: #18202a !important;
    border-color: #d7ddea;
}

html[data-theme='light'] .gradio-container .icon-button,
html[data-theme='light'] .gradio-container .tab-nav button,
html[data-theme='light'] .gradio-container .tabs button {
    background: #ffffff;
    color: #18202a !important;
    border-color: #d7ddea;
}

html[data-theme='light'] button.primary,
html[data-theme='light'] button[variant='primary'] {
    background: #0f6cbd;
    color: #ffffff !important;
    border-color: #0f6cbd;
}

html[data-theme='light'] .wrap,
html[data-theme='light'] .toast-wrap,
html[data-theme='light'] .tabs,
html[data-theme='light'] .tabitem,
html[data-theme='light'] .icon-button {
    color: #18202a;
}

html[data-theme='dark'], html[data-theme='dark'] body, html[data-theme='dark'] .gradio-container {
    background: #0f1722;
    color: #e7edf7;
}

html[data-theme='dark'] {
    --body-text-color: #e7edf7;
    --color-accent: #7cc0ff;
    --block-background-fill: #182230;
    --block-border-color: #2d3a4d;
    --input-background-fill: #111927;
}

html[data-theme='dark'] .block,
html[data-theme='dark'] .gr-group,
html[data-theme='dark'] .gr-box,
html[data-theme='dark'] .gr-panel,
html[data-theme='dark'] .gradio-container .panel-wrap,
html[data-theme='dark'] .gradio-container .form {
    background: #182230;
    color: #e7edf7;
    border-color: #2d3a4d;
}

html[data-theme='dark'] textarea,
html[data-theme='dark'] input,
html[data-theme='dark'] select,
html[data-theme='dark'] button {
    background: #111927;
    color: #e7edf7;
}

html[data-theme='dark'] label,
html[data-theme='dark'] .prose,
html[data-theme='dark'] .prose p,
html[data-theme='dark'] .prose strong,
html[data-theme='dark'] .prose li,
html[data-theme='dark'] .gradio-markdown,
html[data-theme='dark'] .gradio-markdown p,
html[data-theme='dark'] .gradio-markdown h1,
html[data-theme='dark'] .gradio-markdown h2,
html[data-theme='dark'] .gradio-markdown h3,
html[data-theme='dark'] .gradio-markdown li,
html[data-theme='dark'] .gr-form,
html[data-theme='dark'] .gr-textbox,
html[data-theme='dark'] .gr-button,
html[data-theme='dark'] .gr-slider,
html[data-theme='dark'] .gr-radio,
html[data-theme='dark'] .gr-file,
html[data-theme='dark'] .gr-accordion,
html[data-theme='dark'] .message,
html[data-theme='dark'] .message p,
html[data-theme='dark'] .message strong,
html[data-theme='dark'] .message li,
html[data-theme='dark'] .chatbot,
html[data-theme='dark'] .chatbot * {
    color: #e7edf7 !important;
}

html[data-theme='dark'] .message.bot,
html[data-theme='dark'] .message.user {
    background: #182230;
    color: #e7edf7;
}

html[data-theme='light'] .message.bot,
html[data-theme='light'] .message.user {
    background: #ffffff;
    color: #18202a;
}
"""

THEME_HEAD = """
<script>
function applyHarshwalTheme() {
    document.documentElement.setAttribute('data-theme', 'dark');
}

document.addEventListener('DOMContentLoaded', () => {
    applyHarshwalTheme();
});
</script>
"""


def _friendly_tool_name(tool_name: str) -> str:
    return TOOL_DISPLAY_NAMES.get(tool_name, tool_name)


def _extract_file_path(file_obj: Any) -> Path | None:
    if not file_obj:
        return None
    if isinstance(file_obj, Path):
        return file_obj
    if isinstance(file_obj, str):
        return Path(file_obj)
    if isinstance(file_obj, dict):
        for key in ("path", "name"):
            value = file_obj.get(key)
            if value:
                return Path(value)
    for attr in ("path", "name"):
        value = getattr(file_obj, attr, None)
        if value:
            return Path(value)
    return None


def _build_agent_query(user_message: str, file_obj: Any, search_top_k: int) -> str:
    query = user_message.strip()
    query += (
        "\n\nAgent instruction: decide automatically whether any available tool is needed. "
        f"If search_documents is used, prefer top_k={search_top_k}. "
        "If no tool is needed, answer directly and clearly say no tool used. "
        "Answer general IT and technical questions directly even when they are not strictly DevOps. "
        "Only apply the irrelevant-question guardrail to clearly non-technical and non-IT questions. "
        "If the user is asking a follow-up question about the previous answer, answer from that prior context even when the follow-up is not directly DevOps-specific."
    )
    file_path = _extract_file_path(file_obj)
    if file_path:
        query += (
            "\n\nThere is an uploaded file available for this request. "
            f"If summarization or file analysis is needed, use this exact file path: {file_path}"
        )
    return query


def _format_session_logs(session_logs: list[dict[str, Any]]) -> str:
    if not session_logs:
        return "[]"
    return json.dumps(session_logs, indent=2)


def _build_request_log_entry(
    *,
    query_text: str,
    tool_names: list[str],
    latency_ms: int,
    input_tokens: int,
    output_tokens: int,
) -> dict[str, Any]:
    return {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "query_text": query_text,
        "tools_invoked": tool_names,
        "latency_ms": latency_ms,
        "input_tokens": input_tokens,
        "output_tokens": output_tokens,
    }


def agent_query(
    user_message: str,
    file_obj: Any,
    history: list[dict[str, str]] | None,
    context_state: dict[str, Any] | None,
    request_logs: list[dict[str, Any]] | None,
    max_steps: int,
    search_top_k: int,
) -> tuple[list[dict[str, str]], list[dict[str, str]], dict[str, Any], list[dict[str, Any]], str, str, str, str, str]:
    history = history or []
    context_state = context_state or {}
    request_logs = request_logs or []
    prompt = user_message.strip()
    if not prompt:
        return history, history, context_state, request_logs, "Please enter a query.", "No tool used.", "", _format_session_logs(request_logs), ""

    agent = ToolServerAgent(base_url=BASE_URL, max_steps=max_steps)
    agent.conversation_history = list(history)
    agent.session_context = dict(context_state)
    query = _build_agent_query(prompt, file_obj, search_top_k)
    reasoning_steps: list[str] = []
    tools_used: list[str] = []
    final_answer = ""
    start_time = perf_counter()

    for event in agent.run_stream(query):
        if event["type"] == "thought":
            reasoning_steps.append(f"Thought: {event['thought']}")
        elif event["type"] == "tool":
            display_tool = _friendly_tool_name(event["tool"])
            tools_used.append(display_tool)
            reasoning_steps.append(
                f"Tool Used: {display_tool}\n"
                f"Observation: {json.dumps(event['observation'], indent=2)}"
            )
        elif event["type"] == "final":
            final_answer = event["final_answer"]

    unique_tools = list(dict.fromkeys(tools_used))
    tools_text = ", ".join(unique_tools) if unique_tools else "No tool used. Model answered directly."
    answer_text = final_answer
    if unique_tools and unique_tools != ["Tool 2: Greetings"] and "Tools used for this query:" not in answer_text:
        answer_text += f"\n\nTools used for this query: {tools_text}"

    history = history + [
        {"role": "user", "content": prompt},
        {"role": "assistant", "content": answer_text},
    ]
    latency_ms = int((perf_counter() - start_time) * 1000)
    request_logs = request_logs + [
        _build_request_log_entry(
            query_text=prompt,
            tool_names=unique_tools,
            latency_ms=latency_ms,
            input_tokens=agent.request_metrics["input_tokens"],
            output_tokens=agent.request_metrics["output_tokens"],
        )
    ]
    logs_json = _format_session_logs(request_logs)
    return history, history, dict(agent.session_context), request_logs, answer_text, tools_text, "\n\n".join(reasoning_steps), logs_json, ""


def clear_chat() -> tuple[list[dict[str, str]], list[dict[str, str]], dict[str, Any], list[dict[str, Any]], str, str, str, str, None, str]:
    return [], [], {}, [], "", "", "", "[]", None, ""


with gr.Blocks(title="Harshwal Consulting Agent UI", css=CUSTOM_CSS, head=THEME_HEAD) as demo:
    gr.Markdown("# Harshwal Consulting Agent UI")

    chat_state = gr.State([])
    context_state = gr.State({})
    request_logs_state = gr.State([])

    with gr.Row():
        with gr.Column(scale=4):
            chatbot = gr.Chatbot(label="Conversation", height=520)
            query_box = gr.Textbox(
                label="Ask Anything",
                placeholder=(
                    "Example: What does the company policy say about VPN and MFA? | "
                    "hello | summarize the uploaded file"
                ),
            )
            with gr.Row():
                send_btn = gr.Button("Send Query", variant="primary")
                clear_btn = gr.Button("Clear Chat")
            answer_box = gr.Textbox(label="Latest Answer", lines=6)

        with gr.Column(scale=2):
            gr.Markdown("## Agent Settings")
            max_steps_box = gr.Slider(label="Max Reasoning Steps", minimum=1, maximum=8, step=1, value=4)
            search_top_k_box = gr.Slider(label="Preferred Search Top K", minimum=1, maximum=10, step=1, value=3)
            file_box = gr.File(label="Optional file upload", type="filepath")
            tools_box = gr.Textbox(label="Tools Used For This Query", lines=3)
            with gr.Accordion("Reasoning Steps", open=False):
                reasoning_box = gr.Textbox(label="Thought / Tool / Observation Log", lines=20)
            with gr.Accordion("Session JSON Logs", open=False):
                logs_box = gr.Code(label="Per-Request Logs", language="json", value="[]", lines=20)

    send_btn.click(
        agent_query,
        inputs=[query_box, file_box, chat_state, context_state, request_logs_state, max_steps_box, search_top_k_box],
        outputs=[chatbot, chat_state, context_state, request_logs_state, answer_box, tools_box, reasoning_box, logs_box, query_box],
    )
    query_box.submit(
        agent_query,
        inputs=[query_box, file_box, chat_state, context_state, request_logs_state, max_steps_box, search_top_k_box],
        outputs=[chatbot, chat_state, context_state, request_logs_state, answer_box, tools_box, reasoning_box, logs_box, query_box],
    )
    clear_btn.click(
        clear_chat,
        outputs=[chatbot, chat_state, context_state, request_logs_state, answer_box, tools_box, reasoning_box, logs_box, file_box, query_box],
    )


if __name__ == "__main__":
    demo.launch(server_name="127.0.0.1", server_port=7860, share=False, show_error=True)
