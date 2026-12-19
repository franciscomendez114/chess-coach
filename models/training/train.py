# LoRA fine-tune of Gemma 4 on the factual Q&A subset.
#
# Only the answers are trained on: the fact sheet and question are input, the loss
# is computed on the assistant turn only. The base model is frozen; only the small
# LoRA adapter is trained and saved.
#
# Run from models/training/:
#   python make_subset.py
#   python train.py
#
# Checkpoints are saved every 200 steps. If a run is stopped, running train.py again
# continues from the latest checkpoint.

import json
import os

import torch
from datasets import Dataset
from peft import LoraConfig
from transformers import AutoModelForMultimodalLM, AutoTokenizer
from trl import SFTConfig, SFTTrainer

MODEL_ID = "google/gemma-4-E2B-it"
RUN_NAME = "gemma_e2b_factual_lora"

TRAIN_PATH = "../data/processed/puzzles/positions_factual_qa_20k.jsonl"
EVAL_PATH = "../data/processed/puzzles/eval_factual_qa.jsonl"
OUTPUT_DIR = f"../data/checkpoints/{RUN_NAME}"

# The final adapter goes here; intermediate checkpoints go in OUTPUT_DIR/checkpoint-N
ADAPTER_DIR = f"{OUTPUT_DIR}/final"

# LoRA: a rank-16 adapter on every attention and MLP layer of the language model.
# The vision and audio towers are left alone, we only feed text.
LORA = LoraConfig(
    r=16,
    lora_alpha=32,
    lora_dropout=0.05,
    target_modules=r".*language_model.*\.(q_proj|k_proj|v_proj|o_proj|gate_proj|up_proj|down_proj)",
    task_type="CAUSAL_LM",
)

# 20K rows / (4 x 4) = 1250 steps per epoch. Factual rows are under ~960 tokens; conversation rows
# (game + up to 3 positions) reach ~3,500, so 4096 never cuts either.
TRAINING = SFTConfig(
    output_dir=OUTPUT_DIR,
    num_train_epochs=1,
    per_device_train_batch_size=4,
    gradient_accumulation_steps=4,
    learning_rate=2e-4,
    lr_scheduler_type="cosine",
    warmup_steps=50,
    max_length=4096,
    bf16=True,
    activation_checkpointing=True,  # recompute activations to save GPU memory
    logging_steps=10,
    eval_strategy="steps",
    eval_steps=200,
    per_device_eval_batch_size=8,
    save_steps=200,
    save_total_limit=3,  # keep only the last 3 checkpoints
    report_to="none",
)


def load_rows(path):
    # Conversation rows from check_answers.py are already split into prompt and completion, with the tools.
    # Factual Q&A rows are split here: prompt (system + user) and completion (the answer).
    # Either way the trainer computes the loss on the completion only.
    rows = []
    with open(path) as f:
        for line in f:
            row = json.loads(line)
            if "prompt" in row:
                rows.append({"prompt": row["prompt"], "completion": row["completion"], "tools": row["tools"]})
            else:
                rows.append({"prompt": row["messages"][:-1], "completion": row["messages"][-1:], "tools": None})
    return Dataset.from_list(rows)


def main():
    train_data = load_rows(TRAIN_PATH)
    eval_data = load_rows(EVAL_PATH)
    print(f"Train rows: {len(train_data)}, eval rows: {len(eval_data)}")
    print(f"Saving to: {OUTPUT_DIR}")

    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)
    model = AutoModelForMultimodalLM.from_pretrained(MODEL_ID, dtype=torch.bfloat16)

    trainer = SFTTrainer(
        model=model,
        args=TRAINING,
        train_dataset=train_data,
        eval_dataset=eval_data,
        processing_class=tokenizer,
        peft_config=LORA,
    )
    trainer.model.print_trainable_parameters()

    # If an earlier run left checkpoints in OUTPUT_DIR (say the run was stopped),
    # continue from the latest one instead of starting over
    resume = os.path.isdir(OUTPUT_DIR) and any(name.startswith("checkpoint-") for name in os.listdir(OUTPUT_DIR))
    if resume:
        print("Resuming from the latest checkpoint in", OUTPUT_DIR)

    trainer.train(resume_from_checkpoint=resume or None)
    trainer.save_model(ADAPTER_DIR)
    print(f"Saved adapter to {ADAPTER_DIR}")


if __name__ == "__main__":
    main()
