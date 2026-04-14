import json
from pathlib import Path

from sklearn.model_selection import train_test_split

ROOT = Path(__file__).resolve().parents[1]
SOURCE_JSONL_PATH = ROOT / "train.jsonl"
RAW_PATH = ROOT / "data" / "raw.json"
PROCESSED_PATH = ROOT / "data" / "processed.json"
TRAIN_PATH = ROOT / "data" / "train.json"
VAL_PATH = ROOT / "data" / "val.json"


def read_jsonl(path):
    records = []
    with path.open("r", encoding="utf-8") as f:
        for line_number, line in enumerate(f, start=1):
            line = line.strip()
            if not line:
                continue
            try:
                records.append(json.loads(line))
            except json.JSONDecodeError as exc:
                raise ValueError(f"Invalid JSON on line {line_number}: {exc}") from exc
    return records


def extract_fields(item):
    if "question" in item and "answer" in item:
        return item["question"], "", item["answer"]

    messages = item.get("messages", [])
    if not messages:
        return None

    user_messages = [m.get("content", "").strip() for m in messages if m.get("role") == "user"]
    assistant_messages = [
        m.get("content", "").strip() for m in messages if m.get("role") == "assistant"
    ]

    if not user_messages or not assistant_messages:
        return None

    instruction = user_messages[-1]
    input_text = "\n".join(msg for msg in user_messages[:-1] if msg)
    output = assistant_messages[-1]
    return instruction, input_text, output


def format_alpaca(records):
    formatted = []
    for item in records:
        fields = extract_fields(item)
        if fields is None:
            continue

        instruction, input_text, output = fields
        if not instruction or not output:
            continue

        formatted.append(
            {
                "instruction": instruction,
                "input": input_text,
                "output": output,
            }
        )
    return formatted


data = read_jsonl(SOURCE_JSONL_PATH)

with RAW_PATH.open("w", encoding="utf-8") as f:
    json.dump(data, f, indent=2, ensure_ascii=False)

formatted = format_alpaca(data)

if not formatted:
    raise ValueError("No valid training records were parsed from train.jsonl")

with PROCESSED_PATH.open("w", encoding="utf-8") as f:
    json.dump(formatted, f, indent=2, ensure_ascii=False)

train, val = train_test_split(formatted, test_size=0.1, random_state=42)

with TRAIN_PATH.open("w", encoding="utf-8") as f:
    json.dump(train, f, indent=2, ensure_ascii=False)

with VAL_PATH.open("w", encoding="utf-8") as f:
    json.dump(val, f, indent=2, ensure_ascii=False)

print(f"Dataset ready: {len(formatted)} samples ({len(train)} train / {len(val)} val)")
