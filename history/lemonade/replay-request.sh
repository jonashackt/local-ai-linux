for mode in full no-tools minimal; do
  echo "=== $mode ==="

  jq --arg mode "$mode" '
    if $mode == "no-tools" then del(.tools)
    elif $mode == "minimal" then
      del(.tools) |
      .messages |= map(select(.role != "system"))
    else . end
    | del(.model, .enable_thinking)
    | .stream = false
    | .cache_prompt = false
    | .max_tokens = 1
    | .chat_template_kwargs = {enable_thinking: false}
  ' "$(dirname "$0")/request-2026-12-18.txt" |
    curl -s http://127.0.0.1:8001/v1/chat/completions \
      -H 'Content-Type: application/json' \
      -d @- |
    jq '{usage, timings}'
done