#!/bin/sh
# The page with MedGemma 2 behind it, at an address on the internet (macOS, Linux). Ctrl-C ends both.
#   export FUNDUS_DR=/the/folder/of/the/weights
#   sh examples/fundus/online.sh
# It needs curl, llama.cpp and cloudflared (macOS: brew install llama.cpp cloudflared). The first start downloads MedGemma 2: 6.6 GB.
cd "$(dirname "$0")/../.." || exit 1
: "${FUNDUS_DR:?is not set: the folder of the weights}"
for program in python medgemma-tools curl llama-server cloudflared; do
    command -v "$program" >/dev/null || { echo "The program $program is not found. Line 5 of this script says what it needs; is the Python environment active?" >&2; exit 1; }
done
[ -f examples/fundus/tool.limits.json ] || python examples/fundus/limits.py || exit 1
marks=                                                           # the pretrained binary lesion localizer, where its weights are:
if [ -f "$FUNDUS_DR/fundus_lesions_pretrained.safetensors" ]; then
    marks="--tool examples/fundus/lesions.yaml --triage-first"
elif [ -f "$FUNDUS_DR/lesions.pt" ]; then
    marks="--tool examples/fundus/lesions_bayesian.yaml --triage-first"
fi

echo "Starting MedGemma 2 ..."
port=$(python -c 'import socket; s = socket.socket(); s.bind(("127.0.0.1", 0)); print(s.getsockname()[1])') || exit 1       # one that is free
llama-server -hf ggml-org/medgemma-2-E4B-it-GGUF:Q4_K_M --image-min-tokens 1120 --image-max-tokens 1120 --reasoning on \
    --reasoning-budget 512 -np 1 -c 12288 -cram 0 --cors-origins localhost --port "$port" -lv 2 &
model=$!
page=
trap 'kill $page $model 2>/dev/null; wait $page $model 2>/dev/null' EXIT
trap 'exit 1' INT TERM HUP QUIT
until curl -s --noproxy '*' -m 5 "http://127.0.0.1:$port/health" | grep -q '"ok"'; do
    kill -0 "$model" 2>/dev/null || { echo "MedGemma 2 did not start." >&2; exit 1; }
    sleep 1
done
command -v caffeinate >/dev/null && caffeinate -i -w $$ &         # a Mac stays awake as long as this runs and its lid is open

medgemma-tools phone $marks --tool examples/fundus/tool.yaml --require-validated --second-try --online \
    --llm server --url "http://127.0.0.1:$port/v1" --model medgemma-2-E4B-it "$@" &
page=$!
while kill -0 "$page" 2>/dev/null; do                            # beside this script, not in front of it: it can then watch both and be stopped itself
    kill -0 "$model" 2>/dev/null || { echo "MedGemma 2 has stopped, and the page ends with it. Start again." >&2; exit 1; }
    sleep 1
done
wait "$page"
