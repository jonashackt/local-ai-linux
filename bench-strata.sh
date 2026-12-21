#!/usr/bin/env bash
# Controlled benchmark against the Strata desktop API (Anthropic-compatible, port 47831).
# Mirrors the Section 13 suite in performance-findings.md (Lemonade/llama-server, same UD-IQ4_XS model)
# so results are directly comparable. Non-streaming, wall-clock measured.

API="http://127.0.0.1:47831/v1/messages"
MODEL="qwen4-35b-a3b-ud-iq4_xs"

run() {
  local label="$1" prompt="$2" maxtok="$3"
  local body wall out_t in_t tps
  body=$(jq -n --arg p "$prompt" --argjson m "$maxtok" '{
    model: $ENV.MODEL_NAME,
    max_tokens: $m,
    stream: false,
    messages: [{role: "user", content: $p}]
  }')
  local start end
  start=$(date +%s.%N)
  local resp
  resp=$(curl -sS -m 600 "$API" \
    -H 'Content-Type: application/json' \
    -H "Authorization: Bearer strata-local" \
    -H 'anthropic-version: 2023-06-01' \
    -d "$body")
  end=$(date +%s.%N)
  wall=$(echo "$end - $start" | bc)
  out_t=$(echo "$resp" | jq -r '.usage.output_tokens // empty')
  in_t=$(echo "$resp" | jq -r '.usage.input_tokens // empty')
  if [ -n "$out_t" ] && [ -n "$wall" ]; then
    tps=$(echo "scale=1; $out_t / $wall" | bc)
  else
    tps="ERROR: $(echo "$resp" | head -c 300)"
  fi
  printf '%s\t%s\tin=%s\tout=%s\twall=%ss\tt/s=%s\n' "$label" "$prompt" "$in_t" "$out_t" "$wall" "$tps"
}

export MODEL_NAME="$MODEL"

echo "=== Strata benchmark $(date '+%F %T') ==="
run "1-count"     "Count from 1 to 100, one number per line." 250
run "2-transformer" "Explain how a neural network learns, step by step." 400
run "3-ocean"     "Write a poem about the ocean." 250
run "4-count"     "Count from 1 to 100, one number per line." 250
run "5-water"     "Explain the water cycle in great detail, covering evaporation, condensation, precipitation and collection." 800
run "6-water"     "Explain the water cycle in great detail, covering evaporation, condensation, precipitation and collection." 800
echo "=== done $(date '+%F %T') ==="