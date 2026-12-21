#!/usr/bin/env bash
# Extra Strata benchmarks: cold large prompts (long-context) and a sustained 5x800-token run.
# Server-side numbers (prompt t/s, generation t/s) must be read from the engine log afterwards.

API="http://127.0.0.1:47831/v1/messages"
export MODEL_NAME="qwen4-35b-a3b-ud-iq4_xs"

# Random-word filler with a unique salt, so the prompt is cold (no conversation-cache reuse).
make_prompt() {
  local words="$1"
  python3 - "$words" <<'EOF'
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
  local label="$1" prompt="$2" maxtok="$3" body start end wall out_t tps resp
  body=$(jq -n --arg p "$prompt" --argjson m "$maxtok" \
    '{model: $ENV.MODEL_NAME, max_tokens: $m, stream: false, messages: [{role: "user", content: $p}]}')
  start=$(date +%s.%N)
  resp=$(curl -sS -m 900 "$API" -H 'Content-Type: application/json' \
    -H "Authorization: Bearer strata-local" -H 'anthropic-version: 2023-06-01' -d "$body")
  end=$(date +%s.%N)
  wall=$(echo "$end - $start" | bc)
  out_t=$(echo "$resp" | jq -r '.usage.output_tokens // empty')
  tps=$([ -n "$out_t" ] && echo "scale=1; $out_t / $wall" | bc || echo "ERROR: $(echo "$resp" | head -c 300)")
  printf '%s\tout=%s\twall=%ss\tt/s=%s\n' "$label" "$out_t" "$wall" "$tps"
}

echo "=== Strata extras $(date '+%F %T') ==="
echo "--- cold large prompts ---"
run "cold-3k-words" "$(make_prompt 3000)" 100
run "cold-6k-words" "$(make_prompt 6000)" 100
echo "--- sustained 5x800 ---"
W="Explain the water cycle in great detail, covering evaporation, condensation, precipitation and collection."
for i in 1 2 3 4 5; do run "sustained-$i" "$W" 800; done
echo "=== done $(date '+%F %T') ==="
