# LoRA fine-tune of a Gemma 4 model on the v3 training mix (make_train_set.py): checked teacher conversations
# plus a slice of the factual Q&A. Eval loss is on the held-out v3 eval file.
#
# Only the answers are trained on: the fact sheet and question are input, the loss is computed on the
# assistant turn only. The base model is frozen; only the LoRA adapter is trained and saved.
#
# QLoRA: the base is loaded in 4 bits, so a 31B fits on one 46 GB GPU, and each GPU trains on its own rows
# (data parallel). Sharding the bf16 model over the GPUs instead (FSDP) was tried and was ~4x slower on
# fuwen: its GPUs only talk over PCIe, and moving the weights took most of every step.
#
# Run from models/training/ on a lab server:
#   python make_train_set.py
#   accelerate launch --multi_gpu --num_processes 8 train.py --model google/gemma-4-31B-it --name gemma31b_v3_lora
#
# Eval and a checkpoint every EVAL_STEPS. The best checkpoint by eval loss is kept and becomes final/;
# training stops early if eval loss has not improved for PATIENCE evals. Running the same command again
# continues from the latest checkpoint.

import argparse
import json
import os
import shutil

import torch
from datasets import Dataset
from peft import LoraConfig
from transformers import AutoModelForMultimodalLM, AutoTokenizer, BitsAndBytesConfig, EarlyStoppingCallback
from trl import SFTConfig, SFTTrainer

TRAIN_PATH = "../data/processed/v3_train.jsonl"
EVAL_PATH = "../data/processed/v3_eval.jsonl"
CHECKPOINTS = "../data/checkpoints"

EPOCHS = 2  # the trial's eval loss was still falling at the end of its single epoch
EVAL_STEPS = 250
PATIENCE = 3
ADAPTER_FILES = ["adapter_config.json", "adapter_model.safetensors", "tokenizer.json", "tokenizer_config.json",
                 "chat_template.jinja"]

FOUR_BIT = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_use_double_quant=True,
                              bnb_4bit_compute_dtype=torch.bfloat16)

# LoRA: rank 64 on every attention and MLP layer of the language model. The vision and audio towers are
# left alone, we only feed text.
LORA = LoraConfig(
    r=64,
    lora_alpha=128,
    lora_dropout=0.05,
    target_modules=r".*language_model.*\.(q_proj|k_proj|v_proj|o_proj|gate_proj|up_proj|down_proj)",
    task_type="CAUSAL_LM",
)


def training_args(output_dir, gpus):
    return SFTConfig(
        output_dir=output_dir,
        num_train_epochs=EPOCHS,
        # 16 rows per step whatever the number of GPUs; one row per GPU at a time, so there is no padding
        per_device_train_batch_size=1,
        gradient_accumulation_steps=max(1, 16 // gpus),
        learning_rate=1e-4,
        lr_scheduler_type="cosine",
        warmup_steps=0.03,  # a fraction: 3% of the steps
        max_length=8192,  # the longest training row is about 7,700 tokens
        bf16=True,
        activation_checkpointing=True,  # recompute activations to save GPU memory
        logging_steps=10,
        eval_strategy="steps",
        eval_steps=EVAL_STEPS,
        per_device_eval_batch_size=1,  # Gemma's 262K vocabulary makes logits for 8K-token rows large
        save_steps=EVAL_STEPS,
        save_total_limit=2,  # the best checkpoint and the latest
        load_best_model_at_end=True,
        metric_for_best_model="eval_loss",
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
                rows.append({"prompt": row["messages"][:-1], "completion": row["messages"][-1:], "tools": row.get("tools")})
    return Dataset.from_list(rows)


def main():
    parser = argparse.ArgumentParser(description="LoRA fine-tune of a Gemma 4 model on the v3 mix")
    parser.add_argument("--model", required=True, help="Hugging Face repo or local folder of the base model")
    parser.add_argument("--name", required=True, help="run name: checkpoints go to data/checkpoints/<name>")
    args = parser.parse_args()
    output_dir = f"{CHECKPOINTS}/{args.name}"
    gpus = int(os.environ.get("WORLD_SIZE", 1))

    train_data = load_rows(TRAIN_PATH)
    eval_data = load_rows(EVAL_PATH)
    print(f"Train rows: {len(train_data)}, eval rows: {len(eval_data)}, GPUs: {gpus}. Saving to {output_dir}")

    tokenizer = AutoTokenizer.from_pretrained(args.model)
    model = AutoModelForMultimodalLM.from_pretrained(args.model, dtype=torch.bfloat16, quantization_config=FOUR_BIT,
                                                     device_map={"": int(os.environ.get("LOCAL_RANK", 0))})

    trainer = SFTTrainer(
        model=model,
        args=training_args(output_dir, gpus),
        train_dataset=train_data,
        eval_dataset=eval_data,
        processing_class=tokenizer,
        peft_config=LORA,
        callbacks=[EarlyStoppingCallback(early_stopping_patience=PATIENCE)],
    )
    trainer.model.print_trainable_parameters()

    # If an earlier run left checkpoints (say it was stopped), continue from the latest one
    resume = os.path.isdir(output_dir) and any(name.startswith("checkpoint-") for name in os.listdir(output_dir))
    if resume:
        print("Resuming from the latest checkpoint in", output_dir)

    trainer.train(resume_from_checkpoint=resume or None)
    # final/ is a copy of the best checkpoint's adapter
    best = trainer.state.best_model_checkpoint
    if trainer.is_world_process_zero():
        os.makedirs(f"{output_dir}/final", exist_ok=True)
        for name in ADAPTER_FILES:
            shutil.copy(f"{best}/{name}", f"{output_dir}/final/{name}")
        print(f"Best checkpoint: {best} (eval loss {trainer.state.best_metric:.4f}), adapter copied to {output_dir}/final")
    trainer.accelerator.wait_for_everyone()


if __name__ == "__main__":
    main()
