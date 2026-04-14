from pathlib import Path

import torch
from peft import PeftModel
from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer

ROOT = Path(__file__).resolve().parents[1]
BASE_MODEL = "microsoft/phi-3-mini-4k-instruct"
ADAPTER_DIR = ROOT / "models" / "lora"
MERGED_DIR = ROOT / "models" / "merged"
OFFLOAD_DIR = ROOT / "models" / "offload"


def build_model_config(model_name: str):
    config = AutoConfig.from_pretrained(model_name, trust_remote_code=True)
    if isinstance(getattr(config, "rope_scaling", None), dict):
        rope_type = config.rope_scaling.get("type") or config.rope_scaling.get("rope_type")
        if rope_type in (None, "default"):
            config.rope_scaling = None
        else:
            config.rope_scaling["type"] = rope_type
    return config


def main():
    if not ADAPTER_DIR.exists():
        raise FileNotFoundError(f"Adapter directory not found: {ADAPTER_DIR}")

    MERGED_DIR.mkdir(parents=True, exist_ok=True)
    OFFLOAD_DIR.mkdir(parents=True, exist_ok=True)

    # CPU merge is slower, but much more stable on Windows + limited VRAM setups.
    # float16 reduces host RAM pressure significantly versus float32.
    dtype = torch.float16
    config = build_model_config(BASE_MODEL)

    print(f"Loading base model: {BASE_MODEL}")
    base_model = AutoModelForCausalLM.from_pretrained(
        BASE_MODEL,
        config=config,
        trust_remote_code=True,
        device_map={"": "cpu"},
        low_cpu_mem_usage=True,
        offload_folder=str(OFFLOAD_DIR),
        dtype=dtype,
        attn_implementation="eager",
    )

    print(f"Loading LoRA adapter: {ADAPTER_DIR}")
    peft_model = PeftModel.from_pretrained(base_model, str(ADAPTER_DIR))

    print("Merging adapter into base model...")
    merged_model = peft_model.merge_and_unload(safe_merge=True)

    print(f"Saving merged model to: {MERGED_DIR}")
    model_bin = MERGED_DIR / "pytorch_model.bin"
    torch.save(merged_model.state_dict(), str(model_bin))
    merged_model.config.save_pretrained(str(MERGED_DIR))
    if getattr(merged_model, "generation_config", None) is not None:
        merged_model.generation_config.save_pretrained(str(MERGED_DIR))

    tokenizer_source = ADAPTER_DIR if (ADAPTER_DIR / "tokenizer_config.json").exists() else BASE_MODEL
    tokenizer = AutoTokenizer.from_pretrained(tokenizer_source, trust_remote_code=True)
    tokenizer.save_pretrained(str(MERGED_DIR))

    print("Merge complete")


if __name__ == "__main__":
    main()
