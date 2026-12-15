# Quick check of base Gemma 4 E2B: a simple chat prompt, then a few factual Q&A rows from the eval set.
# The first run downloads the model from Hugging Face.
#
#   python gemma-e2b-test.py                  # system prompt from the training rows
#   python gemma-e2b-test.py --system none    # no system prompt
#   python gemma-e2b-test.py --system board   # prompt that says the sheet lists every piece

import argparse
import json
from pathlib import Path

from transformers import AutoModelForMultimodalLM, AutoProcessor

MODEL_ID = "google/gemma-4-E2B-it"
MAX_NEW_TOKENS = 128
NUM_EXAMPLES = 30
EVAL_QA = Path(__file__).parents[1] / "data" / "processed" / "puzzles" / "eval_factual_qa.jsonl"

# System prompts to compare. "row" keeps the one stored in each training row, None sends no system turn.
SYSTEM_PROMPTS = {
    "row": "row",
    "none": None,
    "board": ("You are a chess coach. The fact sheet lists every piece on the board and the engine's analysis. "
              "Answer from it."),
}

parser = argparse.ArgumentParser(description="Try base Gemma on factual Q&A rows")
parser.add_argument("--system", choices=SYSTEM_PROMPTS, default="row", help="which system prompt to use (default row)")
args = parser.parse_args()


processor = AutoProcessor.from_pretrained(MODEL_ID)
model = AutoModelForMultimodalLM.from_pretrained(MODEL_ID, device_map="auto")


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
print("Sanity check:", ask([{"role": "user", "content": "What is the capital of France?"}]))

# Each row is {"type", "fen", "messages": [system, user, assistant]}.
# Gemma gets the system and user turns; the assistant turn is the correct answer to compare with.
with open(EVAL_QA, encoding="utf-8") as f:
    rows = [json.loads(line) for _, line in zip(range(NUM_EXAMPLES), f)]

for i, row in enumerate(rows, 1):
    system, user, assistant = row["messages"]
    expected = assistant["content"]
    question = user["content"].split("Question: ")[-1]

    # Swap the stored system turn for the chosen one, or drop it
    override = SYSTEM_PROMPTS[args.system]
    if override == "row":
        prompt = [system, user]
    elif override is None:
        prompt = [user]
    else:
        prompt = [{"role": "system", "content": override}, user]

    print(f"\n=== Example {i} ({row['type']}) ===")
    print(f"FEN:      {row['fen']}")
    print(f"Question: {question}")
    print(f"Expected: {expected}")
    print(f"Gemma:    {ask(prompt)}")
