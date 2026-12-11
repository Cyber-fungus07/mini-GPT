"""
Prepare a small, clean instruction-following dataset in chat format for SFT.

Downloads `yahma/alpaca-cleaned` (`alpaca_data_cleaned.json`) from Hugging Face Hub
(or reads a local JSON file), formats each sample into `prompt` + `response` pairs,
filters out overly long samples, and writes train/val JSONL splits to `data/processed/`.
"""

import json
import random
from pathlib import Path

from huggingface_hub import hf_hub_download

DEFAULT_REPO_ID = "yahma/alpaca-cleaned"
DEFAULT_FILENAME = "alpaca_data_cleaned.json"
EOS_TOKEN = "<|endoftext|>"


def format_chat_example(record):
    """Convert an Alpaca-style record into separated prompt and response strings."""
    instruction = record.get("instruction", "").strip()
    extra_input = record.get("input", "").strip()
    output = record.get("output", "").strip()

    if not instruction or not output:
        return None

    user_message = f"{instruction}\n\n{extra_input}" if extra_input else instruction
    prompt = f"User: {user_message}\nAssistant: "
    response = f"{output}{EOS_TOKEN}"
    return {"prompt": prompt, "response": response}


def load_raw_records(input_json=None, repo_id=DEFAULT_REPO_ID, filename=DEFAULT_FILENAME):
    """Load raw instruction records from a local JSON path or Hugging Face Hub."""
    if input_json is not None:
        source_path = Path(input_json)
    else:
        try:
            cached = hf_hub_download(
                repo_id=repo_id,
                filename=filename,
                repo_type="dataset",
                local_files_only=True,
            )
        except OSError:
            cached = hf_hub_download(
                repo_id=repo_id,
                filename=filename,
                repo_type="dataset",
            )
        source_path = Path(cached)

    with source_path.open("r", encoding="utf-8") as f:
        return json.load(f)


def build_chat_splits(
    records,
    max_examples=1200,
    max_chars=1400,
    val_ratio=0.1,
    seed=42,
):
    """Filter, format, shuffle, and split records into train and validation lists."""
    examples = []
    for record in records:
        formatted = format_chat_example(record)
        if formatted is None:
            continue
        if len(formatted["prompt"]) + len(formatted["response"]) > max_chars:
            continue
        examples.append(formatted)

    rng = random.Random(seed)
    rng.shuffle(examples)

    if max_examples is not None:
        examples = examples[:max_examples]

    if not examples:
        raise ValueError("No valid examples remained after filtering.")

    val_size = max(1, int(len(examples) * val_ratio))
    val_examples = examples[:val_size]
    train_examples = examples[val_size:]
    return train_examples, val_examples


def write_jsonl(records, path):
    """Write a list of dictionaries as UTF-8 JSON Lines."""
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8") as f:
        for item in records:
            f.write(json.dumps(item, ensure_ascii=False) + "\n")
    return out_path


def prepare_chat_data(
    output_dir="data/processed",
    input_json=None,
    max_examples=1200,
    max_chars=1400,
    val_ratio=0.1,
    seed=42,
):
    """Download/load records and save train/val chat JSONL files."""
    records = load_raw_records(input_json=input_json)
    train_examples, val_examples = build_chat_splits(
        records,
        max_examples=max_examples,
        max_chars=max_chars,
        val_ratio=val_ratio,
        seed=seed,
    )

    out_dir = Path(output_dir)
    train_path = write_jsonl(train_examples, out_dir / "chat_train.jsonl")
    val_path = write_jsonl(val_examples, out_dir / "chat_val.jsonl")
    return train_path, val_path, len(train_examples), len(val_examples)


if __name__ == "__main__":
    train_path, val_path, n_train, n_val = prepare_chat_data()
    print(f"Saved {n_train} train examples to {train_path}")
    print(f"Saved {n_val} val examples to {val_path}")
