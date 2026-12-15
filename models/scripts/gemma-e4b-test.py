# Runs Gemma 4 E4B (base, or with a trained LoRA adapter) on factual Q&A rows from the eval set
# and saves its answers for scoring.
# The first run downloads the model from Hugging Face.
#
#   python gemma-e4b-test.py                  # system prompt from the training rows
#   python gemma-e4b-test.py --system none    # no system prompt
#   python gemma-e4b-test.py --system board   # prompt that says the sheet lists every piece
#   python gemma-e4b-test.py --num 600        # the whole eval set
#   python gemma-e4b-test.py --num 600 --adapter ../data/checkpoints/gemma_e4b_factual_lora/final
#
# Answers go to ../data/results/gemma_e4b_<system>.jsonl (gemma_e4b_<system>_lora.jsonl with
# --adapter), or to --save, then:
#   python score_factual_qa.py --input ../data/results/gemma_e4b_row.jsonl

import argparse
import json
from pathlib import Path

from peft import PeftModel
from tqdm import tqdm
from transformers import AutoModelForMultimodalLM, AutoProcessor

MODEL_ID = "google/gemma-4-E4B-it"
MAX_NEW_TOKENS = 256
NUM_EXAMPLES = 30
EVAL_QA = Path(__file__).parents[1] / "data" / "processed" / "puzzles" / "eval_factual_qa.jsonl"
RESULTS_DIR = Path(__file__).parents[1] / "data" / "results"

# System prompts to compare. "row" keeps the one stored in each training row, None sends no system turn.
SYSTEM_PROMPTS = {
    "row": "row",
    "none": None,
    "board": ("You are a chess coach. The fact sheet lists every piece on the board and the engine's analysis. "
              "Answer from it."),
}

parser = argparse.ArgumentParser(description="Try Gemma on factual Q&A rows")
parser.add_argument("--system", choices=SYSTEM_PROMPTS, default="row", help="which system prompt to use (default row)")
parser.add_argument("--num", type=int, default=NUM_EXAMPLES, help=f"how many eval rows to ask (default {NUM_EXAMPLES})")
parser.add_argument("--adapter", help="folder of a trained LoRA adapter (default: base model, no adapter)")
parser.add_argument("--save", help="output JSONL (default ../data/results/gemma_e4b_<system>[_lora].jsonl)")
args = parser.parse_args()
suffix = "_lora" if args.adapter else ""
save_path = Path(args.save) if args.save else RESULTS_DIR / f"gemma_e4b_{args.system}{suffix}.jsonl"


processor = AutoProcessor.from_pretrained(MODEL_ID)
model = AutoModelForMultimodalLM.from_pretrained(MODEL_ID, device_map="auto")

# The adapter only holds the small LoRA weights; it sits on top of the same base model
if args.adapter:
    model = PeftModel.from_pretrained(model, args.adapter)


def ask(messages):
    # The chat template adds Gemma's turn markers; add_generation_prompt opens the model's turn
    inputs = processor.apply_chat_template(
        messages,
        tokenize=True,
        return_dict=True,
        return_tensors="pt",
        add_generation_prompt=True,
    ).to(model.device)

    # Greedy decoding, so the same prompt always gives the same answer (needed to compare runs)
    outputs = model.generate(**inputs, max_new_tokens=MAX_NEW_TOKENS, do_sample=False)

    # generate() returns the prompt followed by the reply, so keep only the new tokens
    input_len = inputs["input_ids"].shape[-1]
    return processor.decode(outputs[0][input_len:], skip_special_tokens=True).strip()


print(f"System prompt: {args.system}")
print(f"Adapter: {args.adapter or 'none (base model)'}")
print("Sanity check:", ask([{"role": "user", "content": "What is the capital of France?"}]))

# Each row is {"type", "fen", "messages": [system, user, assistant]}.
# Gemma gets the system and user turns; the assistant turn is the correct answer to compare with.
with open(EVAL_QA, encoding="utf-8") as f:
    rows = [json.loads(line) for _, line in zip(range(args.num), f)]

save_path.parent.mkdir(parents=True, exist_ok=True)
with open(save_path, "w") as save:
    for row in tqdm(rows, desc="Gemma answers"):
        system, user, _ = row["messages"]

        # Swap the stored system turn for the chosen one, or drop it
        override = SYSTEM_PROMPTS[args.system]
        if override == "row":
            prompt = [system, user]
        elif override is None:
            prompt = [user]
        else:
            prompt = [{"role": "system", "content": override}, user]

        # Each row plus Gemma's answer as "response", the format score_factual_qa.py reads
        save.write(json.dumps({**row, "response": ask(prompt)}) + "\n")
        save.flush()  # keep finished answers on disk even if the run is stopped

print(f"Saved {len(rows)} answers to {save_path}")
