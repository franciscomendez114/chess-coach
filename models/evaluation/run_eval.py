# Runs one model (a base, or a base with a LoRA adapter) on the eval set with vLLM, on a lab GPU server:
# every assistant turn of the eval conversations (each with the context the teacher had, check_move declared)
# and the 600 factual eval questions. Greedy, thinking off.
#
#   python run_eval.py --model google/gemma-4-31B-it --name gemma31b --tp 4
#   python run_eval.py --model google/gemma-4-31B-it --adapter ../data/checkpoints/gemma31b_v3_lora/final \
#                      --name gemma31b_v3 --tp 4
#   python run_eval.py --model meta-models/Muse-Glimmer-1.5-30B --name glimmer30b --tp 4 \
#                      --template-kwargs '{"reasoning_effort": "low"}' --think-tokens 1600   # no "off"
#
# Writes ../data/results/<name>_chat.jsonl ({id, index, raw, text}: score_chat.py scores it, judge.py judges
# it) and <name>_factual.jsonl (../scripts/score_factual_qa.py scores it).

import argparse
import json
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parents[1] / "scripts"))  # the data pipeline modules
from fact_sheet import TOOLS
from score_chat import eval_turns

RESULTS_DIR = Path(__file__).parents[1] / "data" / "results"
EVAL_QA = Path(__file__).parents[1] / "data" / "processed" / "puzzles" / "eval_factual_qa.jsonl"
MAX_NEW_TOKENS = 400
FACTUAL_MAX_NEW_TOKENS = 256
MAX_MODEL_LEN = 8192  # the longest eval prompt is about 7,500 tokens
THINK_RE = re.compile(r"<think>.*?</think>", re.DOTALL)  # in case a model thinks anyway
SPECIAL_RE = re.compile(r"<\|[^<>]*>|<[^<>|]*\|>")  # Gemma's special tokens, such as <|tool_call> and <turn|>


def reply_text(text):
    # The reply without any thinking: Glimmer writes its reasoning first ("to=self ...") and the reply after
    # "to=user"; reasoning that never reached the reply leaves nothing
    if "to=self" in text:
        return text.rsplit("to=user", 1)[1].strip() if "to=user" in text else ""
    return THINK_RE.sub("", text).strip()


def main():
    parser = argparse.ArgumentParser(description="Run one model on the eval set with vLLM")
    parser.add_argument("--model", required=True, help="Hugging Face repo or local folder of the base model")
    parser.add_argument("--adapter", help="folder of a LoRA adapter trained on that base")
    parser.add_argument("--name", required=True, help="short name for the result files")
    parser.add_argument("--tp", type=int, default=1, help="GPUs to split the model over")
    parser.add_argument("--think-tokens", type=int, default=0,
                        help="extra tokens for a model that cannot turn thinking off (Glimmer)")
    parser.add_argument("--trust-remote-code", action="store_true",
                        help="load the repo's own code (Qwen4's chat encoder lives in its repo)")
    parser.add_argument("--template-kwargs", default='{"enable_thinking": false}',
                        help="JSON for the chat template, to turn thinking off (default works for Gemma and Qwen)")
    args = parser.parse_args()

    from vllm import LLM, SamplingParams
    from vllm.lora.request import LoRARequest

    llm = LLM(args.model, tensor_parallel_size=args.tp, max_model_len=MAX_MODEL_LEN, gpu_memory_utilization=0.9,
              trust_remote_code=args.trust_remote_code, enable_lora=bool(args.adapter), max_lora_rank=64)
    lora = LoRARequest("coach", 1, str(Path(args.adapter).resolve())) if args.adapter else None
    no_thinking = json.loads(args.template_kwargs)  # as the coach will run in the app

    # Every assistant turn. A reply ends at the end of the turn or right after a tool call, where the app
    # would run check_move; raw keeps the special tokens so score_chat.py can read the call.
    turns = list(eval_turns())
    sampling = SamplingParams(temperature=0, max_tokens=MAX_NEW_TOKENS + args.think_tokens, skip_special_tokens=False,
                              stop=["<|tool_response>"], include_stop_str_in_output=True)
    outputs = llm.chat([t["prompt"] for t in turns], sampling, tools=TOOLS, chat_template_kwargs=no_thinking,
                       lora_request=lora)
    with open(RESULTS_DIR / f"{args.name}_chat.jsonl", "w") as f:
        for turn, output in zip(turns, outputs):
            raw = reply_text(output.outputs[0].text)
            # vLLM leaves out the end-of-turn token; score_chat.py reads a reply ending in it as finished
            if output.outputs[0].finish_reason == "stop" and not raw.endswith("<|tool_response>"):
                raw += "<turn|>"
            f.write(json.dumps({"id": turn["id"], "index": turn["index"], "raw": raw,
                                "text": SPECIAL_RE.sub("", raw).strip()}) + "\n")

    with open(EVAL_QA) as f:
        rows = [json.loads(line) for line in f]
    outputs = llm.chat([row["messages"][:2] for row in rows],
                       SamplingParams(temperature=0, max_tokens=FACTUAL_MAX_NEW_TOKENS + args.think_tokens),
                       chat_template_kwargs=no_thinking, lora_request=lora)
    with open(RESULTS_DIR / f"{args.name}_factual.jsonl", "w") as f:
        for row, output in zip(rows, outputs):
            f.write(json.dumps({**row, "response": reply_text(output.outputs[0].text)}) + "\n")
    print(f"{args.name}: {len(turns)} conversation turns and {len(rows)} factual questions answered")


if __name__ == "__main__":
    main()
