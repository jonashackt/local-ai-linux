#!/usr/bin/env bash
# Normalize Strata engine log lines to TSV. Reads a log (file or stdin), writes:
#   format  input_tokens  cached_tokens  output_tokens  gen_tok_s  prompt_tok_s
# "linux": `strata serve: prompt N tokens = R reused + X read in T ms (P tok/s), G generated in D ms (S tok/s) ...`
# "macos": `HH:MM:SS Done · request N · input I · cached C · output O · ... · S tok/s · ...`
# prompt_tok_s is "-" where the log doesn't state it. Unmatched lines are ignored.

T=$(printf '\t')
IN=$(cat "${1:-/dev/stdin}")

printf 'format\tinput\tcached\toutput\tgen_tok_s\tprompt_tok_s\n'

printf '%s\n' "$IN" | sed -nE \
  "s/.*prompt ([0-9]+) tokens = ([0-9]+) reused \+ [0-9]+ read in [0-9]+ ms \(([0-9.]+) tok\/s\), ([0-9]+) generated in [0-9]+ ms \(([0-9.]+) tok\/s\).*/linux${T}\1${T}\2${T}\4${T}\5${T}\3/p"

printf '%s\n' "$IN" | sed 's/ · /;/g; s/,//g' | sed -nE \
  "s/.*Done;request [0-9]+;input ([0-9]+);cached ([0-9]+);output ([0-9]+);.*;([0-9.]+) tok\/s;.*/macos${T}\1${T}\2${T}\3${T}\4${T}-/p"
