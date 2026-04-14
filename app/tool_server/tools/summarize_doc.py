from __future__ import annotations

import io
import re
from collections import Counter
from pathlib import Path

from docx import Document
from dotenv import load_dotenv
from fastapi import APIRouter, File, UploadFile
from fastapi.responses import JSONResponse
from openai_llm import chat_completion, get_openai_model
from PyPDF2 import PdfReader

load_dotenv()

router = APIRouter(tags=["summarize_doc"])

STOPWORDS = {
    "the",
    "a",
    "an",
    "and",
    "or",
    "to",
    "of",
    "in",
    "on",
    "for",
    "with",
    "is",
    "are",
    "was",
    "were",
    "be",
    "by",
    "as",
    "that",
    "this",
    "it",
    "from",
    "at",
    "we",
    "you",
    "your",
    "our",
}


def _letter_tokens(text: str) -> list[str]:
    # Match letters across scripts (Latin, Devanagari, Cyrillic, etc.).
    return [token.lower() for token in re.findall(r"[^\W\d_]{2,}", text, flags=re.UNICODE)]


def extract_text_from_txt(file_bytes: bytes) -> str:
    return file_bytes.decode("utf-8", errors="ignore").strip()


def extract_text_from_pdf(file_bytes: bytes) -> str:
    reader = PdfReader(io.BytesIO(file_bytes))
    return "\n".join((page.extract_text() or "") for page in reader.pages).strip()


def extract_text_from_docx(file_bytes: bytes) -> str:
    document = Document(io.BytesIO(file_bytes))
    return "\n".join(paragraph.text for paragraph in document.paragraphs).strip()


def extract_text_from_upload(filename: str, file_bytes: bytes) -> str:
    suffix = Path(filename).suffix.lower()
    if suffix == ".txt":
        return extract_text_from_txt(file_bytes)
    if suffix == ".pdf":
        return extract_text_from_pdf(file_bytes)
    if suffix == ".docx":
        return extract_text_from_docx(file_bytes)
    raise ValueError("Unsupported file type. Allowed: .txt, .pdf, .docx")


def _is_low_quality_generation(text: str) -> bool:
    candidate = (text or "").strip()
    if len(candidate) < 60:
        return True

    lowered = candidate.lower()
    suspicious_patterns = ("drdr", "slsl", "look look look", "exhib exhib")
    if any(pattern in lowered for pattern in suspicious_patterns):
        return True

    word_tokens = re.findall(r"[a-zA-Z]{2,}", lowered)
    if len(word_tokens) < 20:
        return True

    counts = Counter(word_tokens)
    unique_ratio = len(counts) / len(word_tokens)
    max_freq_ratio = max(counts.values()) / len(word_tokens)
    non_ascii_ratio = sum(1 for ch in candidate if ord(ch) > 127) / max(1, len(candidate))

    return unique_ratio < 0.35 or max_freq_ratio > 0.16 or non_ascii_ratio > 0.08


def _extractive_summary(text: str, max_words: int = 200) -> str:
    cleaned = re.sub(r"\s+", " ", text).strip()

    if not cleaned:
        return (
            "Summary (extractive fallback):\n"
            "- The file appears to contain little or no machine-readable text. "
            "If this is a scanned PDF, OCR is required for a better summary."
        )

    # Start with sentence-like splits, but keep thresholds low for compact documents.
    sentences = [s.strip() for s in re.split(r"(?<=[.!?])\s+", cleaned) if len(s.strip()) >= 18]
    if not sentences:
        sentences = [line.strip() for line in text.splitlines() if len(line.strip()) >= 12]
    if not sentences:
        # Last-resort chunking so caller always gets something useful.
        chunks = [cleaned[i : i + 220].strip() for i in range(0, len(cleaned), 220)]
        sentences = [chunk for chunk in chunks if chunk]
    if not sentences:
        return "Summary (extractive fallback):\n- Unable to extract enough text for summarization."

    words = _letter_tokens(cleaned)
    freq = Counter(word for word in words if word not in STOPWORDS)
    if not freq:
        freq = Counter(words)

    scored: list[tuple[int, float, str]] = []
    for idx, sentence in enumerate(sentences):
        sent_words = _letter_tokens(sentence)
        if not sent_words:
            continue
        score = sum(freq.get(word, 0) for word in sent_words) / max(1, len(sent_words))
        scored.append((idx, score, sentence))

    if not scored:
        return "Summary (extractive fallback):\n" + "\n".join(f"- {s}" for s in sentences[:4])

    top_sentences = sorted(scored, key=lambda x: x[1], reverse=True)[:8]
    top_sentences = sorted(top_sentences, key=lambda x: x[0])

    selected: list[str] = []
    word_budget = 0
    for _, _, sentence in top_sentences:
        sent_len = len(sentence.split())
        if word_budget + sent_len > max_words and selected:
            break
        selected.append(sentence)
        word_budget += sent_len

    if not selected:
        selected = [top_sentences[0][2]]

    return "Summary (extractive fallback):\n" + "\n".join(f"- {line}" for line in selected)


def summarize_text(text: str) -> str:
    if not text.strip():
        raise ValueError("No readable text found in the uploaded document")
    prompt = (
        "You are a concise document assistant. "
        "Summarize the following document in around 200 words with clear bullet points.\n\n"
        "Document:\n"
        f"{text[:7000]}"
    )
    generated = chat_completion(
        user_prompt=prompt,
        system_prompt=(
            "You are a concise document assistant. Return a clear bullet-point summary grounded in the document."
        ),
        model=get_openai_model(),
        temperature=0.2,
        max_tokens=320,
    ).strip()
    if _is_low_quality_generation(generated):
        return _extractive_summary(text)
    return generated


@router.post("/summarize_doc")
async def summarize_doc(file: UploadFile = File(...)) -> JSONResponse:
    try:
        if not file.filename:
            return JSONResponse(status_code=400, content={"error": "filename is required", "tool": "summarize_doc"})
        if Path(file.filename).suffix.lower() not in {".txt", ".pdf", ".docx"}:
            return JSONResponse(
                status_code=400,
                content={"error": "Unsupported file type. Allowed: .txt, .pdf, .docx", "tool": "summarize_doc"},
            )
        file_bytes = await file.read()
        text = extract_text_from_upload(file.filename, file_bytes)
        summary = summarize_text(text)
        return JSONResponse(content={"summary": summary})
    except ValueError as exc:
        return JSONResponse(status_code=400, content={"error": str(exc), "tool": "summarize_doc"})
    except Exception as exc:  # noqa: BLE001
        return JSONResponse(status_code=500, content={"error": str(exc), "tool": "summarize_doc"})
