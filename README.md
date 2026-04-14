# Harshwal Consulting - Interview Assignment Submission

This folder is a clean, GitHub-ready handoff for the problem statement provided in `problem_statement/problem.txt`.

## 1) Problem Statement Coverage

The assignment requested:

1. Dataset preparation and fine-tuning
2. Local model server setup
3. MCP-style tool server with 3 tools
4. Tool-using ReAct agent
5. User interface and orchestration
6. CI/CD-ready structure

### What has been completed in this submission

- Dataset analysis and preparation pipeline
- LoRA fine-tuning pipeline (Phi-3)
- LoRA adapter export and GGUF conversion artifacts
- FastAPI tool server with 3 tools
- Agent + UI implementation
- Runtime app flow switched to **OpenAI API key only** (as requested)

## 2) Submission Structure

```text
Task/
  problem_statement/
    problem.txt
  data_preparation/
    dataset/
      train.jsonl
      training_train.jsonl
    scripts/
      prepare_dataset.py
    outputs/
      raw.json
      processed.json
      train.json
      val.json
  model_training/
    scripts/
      train.py
      merge_lora.py
      eval.py
      export_gguf.sh
    artifacts/
      lora_adapter/
        adapter_model.safetensors
        adapter_config.json
        ...
      gguf/
        model-q4_k_m.gguf
        model.gguf
  app/
    agent.py
    openai_llm.py
    ui.py
    main.py
    requirements.txt
    tool_server/
      app.py
      tools/
      data/
  docs/
```

## 3) Dataset Analysis and Preparation

Source dataset used: `data_preparation/dataset/training_train.jsonl`

- Total records: **580**
- Format: chat-style JSONL with `messages`
- Preparation script: `data_preparation/scripts/prepare_dataset.py`
- Output format: Alpaca-style (`instruction`, `input`, `output`)
- Train/Val split: **522 / 58** (90/10)

Processing outputs are included in `data_preparation/outputs/`.

## 4) Fine-tuning and Model Artifacts

Training script: `model_training/scripts/train.py`

- Base model: `microsoft/phi-3-mini-4k-instruct`
- Method: LoRA with 4-bit quantization (QLoRA-style setup)
- Adapter output: `model_training/artifacts/lora_adapter/`

Merge/export scripts:

- LoRA merge: `model_training/scripts/merge_lora.py`
- GGUF export helper: `model_training/scripts/export_gguf.sh`

Included artifacts:

- LoRA adapter (`adapter_model.safetensors`): ~96 MB
- GGUF Q4_K_M (`model-q4_k_m.gguf`): ~2286 MB
- GGUF F16 (`model.gguf`): ~7289 MB

## 5) Application Architecture (OpenAI Key Only)

### Important runtime decision

Although fine-tuned GGUF artifacts are included in this submission, the interactive app flow is configured to use **OpenAI API** only.

- Removed local model runtime dependency from app flow
- Added shared OpenAI wrapper: `app/openai_llm.py`
- Agent reasoning now calls OpenAI
- Summarization now calls OpenAI (with extractive fallback for noisy OCR/extracted text)
- Policy/document retrieval now uses a **prebuilt persistent FAISS index** (`app/tool_server/rag_index.index` + `app/tool_server/rag_index_mapping.json`)

### RAG indexing behavior

- Source documents: `app/tool_server/data/documents/*.txt`
- Build/rebuild command: `python -m tool_server.tools.semantic_search --rebuild`
- Query path at runtime: `/search_documents` reads the existing FAISS index and mapping
- If index/mapping are missing, the tool returns a clear startup error with rebuild instructions

## 6) End-to-End Flow Diagram

```mermaid
flowchart TD
    U[User] --> UI[Gradio UI app/ui.py]
    UI --> AG[ToolServerAgent app/agent.py]
    AG --> CL{Intent Classifier}

    CL -->|Greeting| GT[greet_tool2]
    CL -->|Policy / Internal docs| SD[search_documents]
    CL -->|Summarize uploaded file| SM[summarize_doc]
    CL -->|DevOps direct/follow-up| OA1[OpenAI Chat Completion]

    SD --> TS[FastAPI Tool Server app/tool_server/app.py]
    SM --> TS
    TS --> OA2[OpenAI Chat Completion]

    GT --> AG
    SD --> AG
    SM --> AG
    OA1 --> AG

    AG --> UI
    UI --> U
```

## 7) Training and Artifact Flow Diagram

```mermaid
flowchart LR
    D1[training_train.jsonl] --> P[prepare_dataset.py]
    P --> D2[train.json + val.json]
    D2 --> T[train.py LoRA fine-tuning]
    T --> L[lora_adapter artifacts]
    L --> M[merge_lora.py]
    M --> G[GGUF export]
    G --> Q[model-q4_k_m.gguf]
    G --> F[model.gguf]
```

## 8) How to Run the App

From `Task/app`:

1. Create and activate a Python virtual environment

Windows PowerShell:

```powershell
python -m venv ..\.venv
..\.venv\Scripts\Activate.ps1
```

macOS/Linux:

```bash
python -m venv ../.venv
source ../.venv/bin/activate
```

2. Install dependencies

```bash
pip install -r requirements.txt
```

3. Create environment file

- Create `app/.env`
- Add at least:

```env
OPENAI_API_KEY=your_openai_api_key
OPENAI_MODEL=gpt-4o-mini
```

4. Build RAG index once (or whenever documents change)

```bash
python -m tool_server.tools.semantic_search --rebuild
```

5. Start backend

```bash
python -m uvicorn tool_server.app:app --host 127.0.0.1 --port 8000
```

6. Start UI

```bash
python ui.py
```

7. Open

- http://127.0.0.1:7860

8. Optional: run the regression tests

```bash
python -m pytest tests/test_tools.py
```

### Optional verification

PowerShell:

```powershell
$body = @{ query = "remote access MFA"; top_k = 2 } | ConvertTo-Json
Invoke-RestMethod -Uri "http://127.0.0.1:8000/search_documents" -Method Post -ContentType "application/json" -Body $body
```

Bash:

```bash
curl -X POST http://127.0.0.1:8000/search_documents \
  -H "Content-Type: application/json" \
  -d '{"query": "remote access MFA", "top_k": 2}'
```

## 9) System Requirements

- Python 3.11+ recommended
- Windows, macOS, or Linux
- Internet access for OpenAI API calls
- An OpenAI API key with access to the configured chat model
- Enough disk space for the included training artifacts and GGUF files
- Enough RAM to run FastAPI, Gradio, FAISS, and local test workflows comfortably

For the current checked-in workspace used during validation:

- Python virtual environment under `Task/.venv`
- FastAPI backend on `127.0.0.1:8000`
- Gradio UI on `127.0.0.1:7860`
