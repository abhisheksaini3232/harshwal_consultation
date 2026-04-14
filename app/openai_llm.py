from __future__ import annotations

import os
from functools import lru_cache

from dotenv import load_dotenv
from openai import OpenAI


load_dotenv()


def get_openai_model(default: str = "gpt-4o-mini") -> str:
    return os.getenv("OPENAI_MODEL", default).strip() or default


@lru_cache(maxsize=1)
def get_openai_client() -> OpenAI:
    api_key = os.getenv("OPENAI_API_KEY", "").strip()
    if not api_key:
        raise RuntimeError("OPENAI_API_KEY is missing. Please set it in .env.")
    return OpenAI(api_key=api_key)


def chat_completion(
    *,
    user_prompt: str,
    system_prompt: str,
    model: str | None = None,
    temperature: float = 0.2,
    max_tokens: int = 400,
    json_mode: bool = False,
) -> str:
    result = chat_completion_with_usage(
        user_prompt=user_prompt,
        system_prompt=system_prompt,
        model=model,
        temperature=temperature,
        max_tokens=max_tokens,
        json_mode=json_mode,
    )
    return result["content"]


def chat_completion_with_usage(
    *,
    user_prompt: str,
    system_prompt: str,
    model: str | None = None,
    temperature: float = 0.2,
    max_tokens: int = 400,
    json_mode: bool = False,
) -> dict[str, int | str]:
    client = get_openai_client()
    selected_model = model or get_openai_model()

    kwargs: dict[str, object] = {
        "model": selected_model,
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ],
        "temperature": temperature,
        "max_tokens": max_tokens,
    }
    if json_mode:
        kwargs["response_format"] = {"type": "json_object"}

    response = client.chat.completions.create(**kwargs)
    content = response.choices[0].message.content if response.choices else ""
    usage = getattr(response, "usage", None)
    input_tokens = int(getattr(usage, "prompt_tokens", 0) or 0)
    output_tokens = int(getattr(usage, "completion_tokens", 0) or 0)
    return {
        "content": (content or "").strip(),
        "input_tokens": input_tokens,
        "output_tokens": output_tokens,
    }
