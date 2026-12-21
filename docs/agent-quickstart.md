# Agent quickstart: benchmark this machine and add the results

For an AI coding agent (Claude Code or similar) that was asked to "benchmark my machine and add it to the repo".
Follow the steps in order. Humans: [`benchmark-guide.md`](benchmark-guide.md) has the background.

## Rules

- **Your own model must not be the local Strata engine.** Check `echo $ANTHROPIC_BASE_URL` and your settings:
  if it points at `127.0.0.1:47831` (or any local endpoint), stop and tell the user to start a session on a
  cloud model. Otherwise your tool calls queue in front of the benchmark and the numbers are wrong.
- Credential and UI steps (installing Strata, loading the model, GitHub access) are the user's job. Say what is
  missing and wait.
- Write everything to files in English. Never commit or push without asking first.
- Don't change `bench/bench.sh` prompts or token limits: results must stay comparable.

## Steps

1. **Check prerequisites:** `command -v curl jq python3 awk`. Strata must be running with the model
   `qwen4-35b-a3b-ud-iq4_xs` loaded (UD-IQ4_XS, so results are comparable).
   Smoke test (expect an answer within a few seconds):
   ```bash
   curl -sS http://127.0.0.1:47831/v1/messages -H 'Content-Type: application/json' \
     -H 'Authorization: Bearer strata-local' -H 'anthropic-version: 2023-06-01' \
     -d '{"model":"qwen4-35b-a3b-ud-iq4_xs","max_tokens":64,"stream":false,"messages":[{"role":"user","content":"Say OK."}]}' | jq '{usage, stop_reason}'
   ```
2. **Find the engine log** (needed for server-side t/s). Linux default is in `bench/README.md`. If it doesn't exist:
   `find ~ -name 'strata-*.log' 2>/dev/null`, then `export STRATA_LOG=<path>`. Without it you only get wall-clock numbers.
3. **Check the engine is idle:** the log's last lines should be older than ~60 s, GPU utilization near 0 %
   (`nvidia-smi` on NVIDIA). If not, ask the user to pause other Strata chats.
4. **Pick a slug** `<cpu-or-gpu>-<form-factor>-<os>`, e.g. `rtx4060-laptop-linux`, `m5-pro-macos`. Existing slugs: `ls results/`.
5. **Run:** `bench/bench.sh --machine <slug> --label strata-clean --extras` (takes ~2.5 minutes). Don't run other heavy
   work meanwhile.
6. **Sanity-check the result** in `results/<slug>/<date>-strata-clean/`: `wall.tsv` has no `ERROR` lines, `server.tsv` has 13 rows (header excluded), wall-clock t/s is within a few t/s of server-side t/s for the 250-800 token rows. If wall-clock is far
   below, something else used the engine: find out what and re-run.
7. **Create `results/<slug>/machine.md`** from `results/_template/machine.md`. Fill the fields from the system, not
   from guesses: `env.txt` in the run folder, `nvidia-smi`, `sysctl -n machdep.cpu.brand_string hw.memsize` (macOS),
   `uname -a`, the engine launch args from the Strata instance config (`~/.strata/data/native-instances/*.json` on
   Linux) and the log path. Put unknowns as "unknown", don't invent.
8. **Add a row** to the table in `results/README.md`: generation t/s from `server.tsv` (`gen_tok_s`, range over the 250-800 token rows), prompt t/s of the cold 6k row (`prompt_tok_s`; "-" if the log doesn't state it, then take it from the `TTFT of request` line in `server.txt`), link to the run folder.
9. **Report** to the user: the numbers, anything odd (thermal throttling in `gpu.txt`, low draft acceptance), and what
   you did not verify. Then ask whether to commit and push (`results/<slug>/` and `results/README.md` only).

## If something doesn't work

- `bench.sh` is only tested on Linux. On macOS or elsewhere, fix portability issues in the script (small, focused
  edits) and mention them in your report. If `server.tsv` is empty although the log has request lines, the log format
  is not known to `bench/parse-server.sh`: extend it and add a sample to `bench/testdata/`.
- Strata not installed or model not loaded: tell the user, see the
  [Strata setup guide](https://github.com/desku24/strata-qwen4-8gb-vram), wait.
