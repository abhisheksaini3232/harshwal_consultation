## What The Project Covers

The assignment asked for dataset preparation and fine-tuning, a local model server setup, an MCP-style tool server with three tools, a ReAct-style tool-using agent, a user interface, and a CI/CD-ready project structure.

I have taken approx 500 datapoints on DevOps Q/A for the fne tuning phi-3-mini.

## Tech Stack Used

The primary language used in the project is Python.

For the backend tool server, I used FastAPI.

For the user interface, I used Gradio.

For the runtime language model path, I used the OpenAI API.

For retrieval, I used a local FAISS-based index over company policy documents.

For file summarization support, I used PyPDF2 for PDF parsing and python-docx for DOCX parsing.

For testing, I used pytest.

For documentation PDF generation, I used reportlab.

## Important Constraint Clarification

I want to clearly mention two practical constraints, both of which I had already discussed with HR.

The first is the model runtime path.

I have included the fine-tuning pipeline, LoRA artifacts, and GGUF outputs in the repository, but I am not using the fine-tuned model in the live application runtime.

The reason is resource constraints on local execution. Running the complete local fine-tuned inference stack reliably was not practical within the available environment, so I switched the live runtime flow to use the OpenAI API key, and I had already informed HR about this decision.

The second is the cloud and CI/CD deployment part.

I did not complete a paid cloud-based CI/CD pipeline deployment because it introduces cost. I had already discussed this with HR on messages, so instead of a cloud deployment, I kept the project structured in a CI/CD-ready way with a clean repository layout, testable modules, and automation-friendly scripts.

## Data Preparation And Training Work

For the dataset preparation part, I used the provided training JSONL source and transformed it into an instruction-style format suitable for fine-tuning.

I also generated train and validation splits.

For the model training side, I used a Phi-3 base model with a LoRA-based fine-tuning setup.

I included the training script, merge script, evaluation script, LoRA adapter outputs, and GGUF exports in the repository.

So from a submission perspective, the model training workflow is covered.

## Tool Server And Tools

The project includes three tools exposed through the FastAPI tool server.

Tool 1 is the RAG search tool for company-policy and internal-document retrieval.

Tool 2 is a greeting tool that handles greeting-type user input deterministically.

Tool 3 is the document summarization tool, which accepts uploaded files and returns a summary.

Each tool is tested with valid and intentionally invalid inputs.

Errors are returned as structured JSON objects instead of raw exceptions.

## Agent Logic And Guardrails

The agent uses routing logic to determine what kind of request the user is making.

If the user asks a company-policy question, it uses the RAG search tool.

If the user asks to summarize a document, it uses the summarization tool.

If the user asks a general technical or IT question, it answers directly.

If the user asks something clearly non-technical and outside the system scope, the guardrail responds accordingly.

I also updated the guardrails so that follow-up questions are supported properly within the same session.

That means if the user asks a follow-up question based on the previous answer, the agent can respond from session context instead of treating it as a completely unrelated query.

## Session Memory And Logging

The system includes in-session memory.

Conversation history is maintained across turns within the same active session.

This memory is not stored permanently in a database.

It is held in session state and is cleared when the user refreshes the page or explicitly clears the chat.

I also implemented structured JSON request logs per session.

For each request, the system stores timestamp, query text, tools invoked, total latency in milliseconds, and input and output token counts.

These logs are visible in the UI under the session log viewer and are also session-scoped only.

## UI Features

The Gradio UI supports multi-turn chat, optional file upload, settings for reasoning steps and search top-k, latest answer display, tool usage display, reasoning visibility, and the per-session JSON log viewer.

The interface is designed for easy demonstration during evaluation.

## Testing And Validation

I added automated test coverage for tool behavior, invalid input handling, structured error responses, retrieval logic, session memory, request metrics, and routing behavior.

The test suite is passing locally.

This helps demonstrate that the implementation is not only functional but also validated against the major runtime scenarios.

## Known Limitations

Cloud-hosted CI/CD deployment was not implemented because of cost constraints, which I had already discussed with HR in advance.

## Improvement I Would Prioritize Next

If I had more time and resources, the first implement CI/CD deployment.

