# Benchmark guide

How to get clean, comparable Strata numbers on your machine. The script does the work
(`bench/bench.sh`), this page covers the setup around it.

## 1. Don't let the driver contend with the engine

Strata **serializes generation engine-wide**. If the process that drives the benchmark (a Claude Code
session, an IDE agent, a chat window) uses the same local engine as its model, its own tokens queue in
front of the benchmark requests. Earlier runs on this repo's reference machine showed 5-8 t/s wall-clock
while the engine itself did 41-45 t/s (see [`history/lemonade/performance-findings.md`](../history/lemonade/performance-findings.md) §14).

So: run the driver on a cloud model (e.g. Claude Code without a `--settings` file that points
`ANTHROPIC_BASE_URL` at Strata), on the same machine. Strata binds to `127.0.0.1` only. Close other
Strata chats while benchmarking.

## 2. Pre-flight

```bash
# engine idle? last log lines should be older than ~60 s, GPU close to 0 %
tail -3 ~/.local/share/strata/install/strata-qwen4-35b-a3b-ud-iq4_xs.log; date +%T
nvidia-smi --query-gpu=utilization.gpu,memory.used --format=csv

# API reachable?
curl -sS http://127.0.0.1:47831/v1/messages \
  -H 'Content-Type: application/json' -H 'Authorization: Bearer strata-local' \
  -H 'anthropic-version: 2023-06-01' \
  -d '{"model":"qwen4-35b-a3b-ud-iq4_xs","max_tokens":64,"stream":false,"messages":[{"role":"user","content":"Say OK."}]}' \
  | jq '{usage, stop_reason}'
```

The log path above is the Linux default. Override it with `STRATA_LOG` if yours differs.

## 3. Run

```bash
bench/bench.sh --machine <slug> --label strata-clean            # standard suite, 6 prompts
bench/bench.sh --machine <slug> --label strata-clean --extras   # + cold 3k/6k-token prompts + 5x800 sustained
```

Results land in `results/<slug>/<date>-<label>/`. See [`bench/README.md`](../bench/README.md) for the
files and env variables.

## 4. Read the results

- `wall.tsv`: client-side wall-clock t/s. Includes prefill and any queueing.
- `server.tsv` / `server.txt`: engine log of the run, normalized and raw. `gen_tok_s` is the fair generation
  speed, `prompt_tok_s` the prompt processing speed (where the log states it). For the cold-prompt rows only
  the server numbers are meaningful.
- `gpu.txt`: utilization, memory, power, temperature, SM clock every 10 s (NVIDIA only).

A clean run shows wall-clock within a few t/s of server-side. If wall-clock is far below, something else is
using the engine.

## 5. Add your results

Create `results/<slug>/machine.md` from [`results/_template/machine.md`](../results/_template/machine.md) and add a
row to [`results/README.md`](../results/README.md).
