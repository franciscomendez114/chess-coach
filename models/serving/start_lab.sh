#!/bin/bash
# Runs the fine-tuned model with vLLM on one idle lab GPU and opens it on this Mac at http://localhost:8001.
#
#   ./start_lab.sh 4       start on ziyan's GPU 4 and keep the tunnel open; Ctrl-C stops vLLM and frees the GPU
#
# vLLM listens on the server's own localhost only, so the SSH tunnel is the one way in.
set -euo pipefail

GPU=${1:?"which GPU? check: ssh ziyan nvidia-smi"}
HOST=ziyan
FOLDER=/scratch/fm70/chess-coach
ADAPTER="$(dirname "$0")/../data/checkpoints/gemma12b_v3_lora/final"
PORT=8001

used=$(ssh "$HOST" "nvidia-smi -i $GPU --query-gpu=memory.used --format=csv,noheader,nounits" 2>/dev/null)
if [ "$used" -gt 500 ]; then
    echo "GPU $GPU on $HOST is in use ($used MiB)"; exit 1
fi

rsync -a "$ADAPTER/" "$HOST:$FOLDER/adapter/"
# The base model is a 24 GB download the first time
ssh "$HOST" "cd $FOLDER && export HF_HOME=$FOLDER/hf && .venv/bin/hf download google/gemma-4-12B-it --local-dir weights/gemma12b --quiet"

stop() {
    # Only the vLLM started here, by its process group
    ssh "$HOST" "kill -- -\$(cat $FOLDER/vllm.pid) && rm $FOLDER/vllm.pid"
    echo "vLLM stopped, GPU $GPU is free"
}
trap stop EXIT

# setsid gives vLLM its own process group, and with ";" the saved id is that group's (with "&&" it would be the shell's)
ssh "$HOST" "cd $FOLDER; export HF_HOME=$FOLDER/hf VLLM_CACHE_ROOT=$FOLDER/vllm_cache CUDA_VISIBLE_DEVICES=$GPU; \
    setsid nohup .venv/bin/vllm serve weights/gemma12b --host 127.0.0.1 --port $PORT \
        --enable-lora --max-lora-rank 64 --lora-modules coach=$FOLDER/adapter \
        --max-model-len 16384 --gpu-memory-utilization 0.9 > vllm.log 2>&1 < /dev/null & \
    echo \$! > $FOLDER/vllm.pid"

echo "Loading the model. Ready when this prints 200: curl -s -o /dev/null -w '%{http_code}' localhost:$PORT/health"
echo "Log: ssh $HOST tail -f $FOLDER/vllm.log"
ssh -N -L "$PORT:localhost:$PORT" "$HOST"
