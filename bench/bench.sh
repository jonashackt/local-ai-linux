#!/usr/bin/env bash
# Benchmark the local Strata engine via its Anthropic-compatible API and store everything
# in results/<machine>/<date>-<label>/. Works on Linux and macOS (bash 3.2+).
#
#   bench/bench.sh --machine <slug> [--label <text>] [--extras]
#
# Env overrides: STRATA_API, STRATA_MODEL, STRATA_LOG (engine log, for server-side t/s).
# Run the driver (e.g. Claude Code) on a cloud model, never on the engine under test.

set -u

API="${STRATA_API:-http://127.0.0.1:47831/v1/messages}"
MODEL="${STRATA_MODEL:-qwen4-35b-a3b-ud-iq4_xs}"
LOG="${STRATA_LOG:-$HOME/.local/share/strata/install/strata-qwen4-35b-a3b-ud-iq4_xs.log}"

MACHINE="" LABEL="run" EXTRAS=0
while [ $# -gt 0 ]; do
  case "$1" in
    --machine) MACHINE="$2"; shift 2 ;;
    --label)   LABEL="$2"; shift 2 ;;
    --extras)  EXTRAS=1; shift ;;
    *) echo "unknown argument: $1" >&2; exit 2 ;;
  esac
done
[ -n "$MACHINE" ] || { echo "usage: $0 --machine <slug> [--label <text>] [--extras]" >&2; exit 2; }

for c in curl jq python3 awk; do
  command -v "$c" >/dev/null || { echo "missing dependency: $c" >&2; exit 1; }
done

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
OUT="$ROOT/results/$MACHINE/$(date +%F)-$LABEL"
mkdir -p "$OUT"
WALL="$OUT/wall.tsv"
TMP="$(mktemp)"
GPU_PID=""
trap '[ -n "$GPU_PID" ] && kill "$GPU_PID" 2>/dev/null; rm -f "$TMP"' EXIT

{
  echo "date: $(date '+%F %T')"
  echo "uname: $(uname -srm)"
  echo "api: $API"
  echo "model: $MODEL"
  if command -v nvidia-smi >/dev/null; then
    nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv,noheader
  fi
  if [ "$(uname)" = "Darwin" ]; then
    echo "cpu: $(sysctl -n machdep.cpu.brand_string)"
    echo "memory_bytes: $(sysctl -n hw.memsize)"
  fi
} > "$OUT/env.txt"

LOG_START=0
if [ -f "$LOG" ]; then
  LOG_START=$(wc -l < "$LOG")
else
  echo "note: engine log not found ($LOG), set STRATA_LOG to get server-side t/s" >&2
fi

if command -v nvidia-smi >/dev/null; then
  ( while true; do
      echo "$(date +%T) $(nvidia-smi --query-gpu=utilization.gpu,memory.used,power.draw,temperature.gpu,clocks.sm --format=csv,noheader)"
      sleep 10
    done ) > "$OUT/gpu.txt" &
  GPU_PID=$!
fi

# Unique random-word prompt of N words: guarantees a cold prefill (no cache reuse).
make_prompt() {
  python3 - "$1" <<'EOF'
import random, sys, time
n = int(sys.argv[1])
random.seed(time.time_ns())
vocab = ("river stone engine memory window garden signal harbor copper violet "
         "thunder paper lantern orbit meadow circuit anchor velvet compass ember "
         "glacier whisper timber harvest mirror canyon pixel quartz saddle tunnel").split()
salt = random.getrandbits(64)
body = " ".join(random.choice(vocab) for _ in range(n))
print(f"[run {salt}] Read the following text and reply with one short sentence about its style.\n\n{body}")
EOF
}

run() {
  local label="$1" prompt="$2" maxtok="$3" body wall out_t tps short
  body=$(jq -n --arg p "$prompt" --argjson m "$maxtok" --arg model "$MODEL" \
    '{model: $model, max_tokens: $m, stream: false, messages: [{role: "user", content: $p}]}')
  wall=$(curl -sS -m 900 -o "$TMP" -w '%{time_total}' "$API" \
    -H 'Content-Type: application/json' \
    -H 'Authorization: Bearer strata-local' \
    -H 'anthropic-version: 2023-06-01' \
    -d "$body")
  out_t=$(jq -r '.usage.output_tokens // empty' "$TMP" 2>/dev/null)
  if [ -n "$out_t" ]; then
    tps=$(awk -v t="$out_t" -v w="$wall" 'BEGIN { printf "%.1f", t / w }')
  else
    tps="ERROR: $(head -c 200 "$TMP")"
  fi
  short=$(printf '%s' "$prompt" | head -c 60 | tr '\n\t' '  ')
  printf '%s\t%s\tout=%s\twall=%ss\twall_t/s=%s\n' "$label" "$short" "$out_t" "$wall" "$tps" | tee -a "$WALL"
}

WATER="Explain the water cycle in great detail, covering evaporation, condensation, precipitation and collection."

echo "=== Strata benchmark $MACHINE / $LABEL $(date '+%F %T') ===" | tee -a "$WALL"
run "1-count"       "Count from 1 to 100, one number per line." 250
run "2-transformer" "Explain how a neural network learns, step by step." 400
run "3-ocean"       "Write a poem about the ocean." 250
run "4-count"       "Count from 1 to 100, one number per line." 250
run "5-water"       "$WATER" 800
run "6-water"       "$WATER" 800

if [ "$EXTRAS" = 1 ]; then
  echo "--- cold large prompts (wall t/s is misleading here, use server.txt) ---" | tee -a "$WALL"
  run "cold-3k-words" "$(make_prompt 3000)" 100
  run "cold-6k-words" "$(make_prompt 6000)" 100
  echo "--- sustained 5x800 ---" | tee -a "$WALL"
  for i in 1 2 3 4 5; do run "sustained-$i" "$WATER" 800; done
fi
echo "=== done $(date '+%F %T') ===" | tee -a "$WALL"

if [ -f "$LOG" ]; then
  sleep 2
  tail -n +"$((LOG_START + 1))" "$LOG" | grep -E 'generated in|Done .{1,5}request [0-9]+|TTFT of request [0-9]+' | cut -c1-300 > "$OUT/server.txt"
  "$ROOT/bench/parse-server.sh" "$OUT/server.txt" > "$OUT/server.tsv"
  echo "server-side requests: $(($(wc -l < "$OUT/server.tsv") - 1)) (see $OUT/server.tsv)"
fi
echo "results: $OUT"
