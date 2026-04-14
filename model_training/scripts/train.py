from pathlib import Path

import torch
from datasets import load_dataset
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
from transformers import (
    AutoConfig,
    AutoModelForCausalLM,
    AutoTokenizer,
    BitsAndBytesConfig,
    DataCollatorForLanguageModeling,
    Trainer,
    TrainingArguments,
)

ROOT = Path(__file__).resolve().parents[1]
TRAIN_PATH = ROOT / "data" / "train.json"
MODEL_DIR = ROOT / "models"
LORA_DIR = MODEL_DIR / "lora"
BASE_MODEL = "microsoft/phi-3-mini-4k-instruct"
MAX_SEQ_LENGTH = 2048

MODEL_DIR.mkdir(parents=True, exist_ok=True)
LORA_DIR.mkdir(parents=True, exist_ok=True)

if not torch.cuda.is_available():
    raise EnvironmentError("GPU required for this training script.")

if not TRAIN_PATH.exists():
    raise FileNotFoundError(
        f"Missing dataset: {TRAIN_PATH}. Run training/prepare_dataset.py first."
    )

print(f"Using device: {torch.cuda.get_device_name(0)}")


def build_prompt(example):
    instruction = str(example.get("instruction", "")).strip()
    input_text = str(example.get("input", "")).strip()
    output = str(example.get("output", "")).strip()

    if not instruction or not output:
        return None

    if input_text:
        return (
            f"### Instruction:\n{instruction}\n\n"
            f"### Input:\n{input_text}\n\n"
            f"### Response:\n{output}"
        )

    return f"### Instruction:\n{instruction}\n\n### Response:\n{output}"


def get_target_modules(model):
    available = {name.split(".")[-1] for name, _ in model.named_modules()}

    priority_sets = [
        ["qkv_proj", "o_proj", "gate_up_proj", "down_proj"],
        ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
    ]

    for module_set in priority_sets:
        selected = [module for module in module_set if module in available]
        if selected:
            return selected

    raise ValueError("Could not find compatible target modules for LoRA in this model.")


dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
bnb_config = BitsAndBytesConfig(
    load_in_4bit=True,
    bnb_4bit_quant_type="nf4",
    bnb_4bit_use_double_quant=True,
    bnb_4bit_compute_dtype=dtype,
)

tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL, trust_remote_code=True)
if tokenizer.pad_token is None:
    tokenizer.pad_token = tokenizer.eos_token

model_config = AutoConfig.from_pretrained(BASE_MODEL, trust_remote_code=True)
if isinstance(getattr(model_config, "rope_scaling", None), dict):
    rope_type = model_config.rope_scaling.get("type") or model_config.rope_scaling.get("rope_type")
    if rope_type in (None, "default"):
        # Remote Phi-3 code expects rope_scaling=None for default rotary behavior.
        model_config.rope_scaling = None
    else:
        model_config.rope_scaling["type"] = rope_type

model = AutoModelForCausalLM.from_pretrained(
    BASE_MODEL,
    config=model_config,
    quantization_config=bnb_config,
    device_map="auto",
    attn_implementation="eager",
    trust_remote_code=True,
)
model.config.use_cache = False
model = prepare_model_for_kbit_training(model)

target_modules = get_target_modules(model)
print(f"Using LoRA target modules: {target_modules}")

lora_config = LoraConfig(
    r=16,
    lora_alpha=16,
    target_modules=target_modules,
    lora_dropout=0.05,
    bias="none",
    task_type="CAUSAL_LM",
)
model = get_peft_model(model, lora_config)
model.print_trainable_parameters()

dataset = load_dataset("json", data_files=str(TRAIN_PATH))["train"]
dataset = dataset.map(lambda x: {"text": build_prompt(x)})
dataset = dataset.filter(lambda x: x["text"] is not None)

if len(dataset) == 0:
    raise ValueError("Training dataset is empty after preprocessing.")


def tokenize_batch(batch):
    return tokenizer(batch["text"], truncation=True, max_length=MAX_SEQ_LENGTH)


tokenized_dataset = dataset.map(
    tokenize_batch,
    batched=True,
    remove_columns=dataset.column_names,
)

data_collator = DataCollatorForLanguageModeling(tokenizer=tokenizer, mlm=False)

training_args = TrainingArguments(
    per_device_train_batch_size=2,
    gradient_accumulation_steps=4,
    num_train_epochs=3,
    learning_rate=2e-4,
    fp16=not torch.cuda.is_bf16_supported(),
    bf16=torch.cuda.is_bf16_supported(),
    logging_steps=10,
    output_dir=str(MODEL_DIR),
    save_strategy="epoch",
    report_to="none",
    optim="paged_adamw_8bit",
    lr_scheduler_type="cosine",
    warmup_ratio=0.05,
)

trainer = Trainer(
    model=model,
    args=training_args,
    train_dataset=tokenized_dataset,
    data_collator=data_collator,
)

trainer.train()

model.save_pretrained(str(LORA_DIR))
tokenizer.save_pretrained(str(LORA_DIR))

print("Training complete")