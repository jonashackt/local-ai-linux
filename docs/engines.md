# Switching between Strata and Lemonade

Both engines need the same GPU, so only one model can be loaded at a time. This page covers how to reach each
engine (for Claude Code and for `bench/bench.sh`) and how to unload/load so you can compare them.

## Access

| | Strata | Lemonade |
|---|---|---|
| Anthropic-compatible API | `http://127.0.0.1:47831/v1/messages` | `http://127.0.0.1:13305` (Lemonade router, Claude Code uses this) |
| Direct llama-server | - | `http://127.0.0.1:8001` (also answers `/v1/messages`, used by the Lemonade benchmark run) |
| Model name | `qwen4-35b-a3b-ud-iq4_xs` | `Qwen4-35B-A3B-UD-IQ4_XS-TextOnly` (router), `Qwen4-35B-A3B-GGUF-UD-IQ4_XS` (as shown by `lemonade status`) |
| Auth | any Bearer token (`strata-local`) | any Bearer token (`lemonade`) |
| Engine log | `~/.local/share/strata/install/strata-qwen4-35b-a3b-ud-iq4_xs.log` | `lemonade logs` (opens the web UI), no file used by `bench.sh` |

### Claude Code settings

Claude Code reads the backend from a settings file. Start it with `claude --settings <file>`, without
`--settings` it uses the cloud. Both files live outside the repo (`~/.claude/`).

`~/.claude/settings-strata.json`:

```json
{
  "model": "qwen4-35b-a3b-ud-iq4_xs",
  "env": {
    "ANTHROPIC_BASE_URL": "http://127.0.0.1:47831",
    "ANTHROPIC_API_KEY": "",
    "ANTHROPIC_MODEL": "qwen4-35b-a3b-ud-iq4_xs",
    "ANTHROPIC_DEFAULT_SONNET_MODEL": "qwen4-35b-a3b-ud-iq4_xs",
    "ANTHROPIC_DEFAULT_OPUS_MODEL": "qwen4-35b-a3b-ud-iq4_xs",
    "ANTHROPIC_DEFAULT_HAIKU_MODEL": "qwen4-35b-a3b-ud-iq4_xs",
    "CLAUDE_CODE_SUBAGENT_MODEL": "qwen4-35b-a3b-ud-iq4_xs",
    "CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC": "1",
    "CLAUDE_CODE_MAX_CONTEXT_TOKENS": "131072",
    "CLAUDE_CODE_MAX_OUTPUT_TOKENS": "8192"
  }
}
```

Lemonade settings file (same layout, different values):

```json
{
  "model": "Qwen4-35B-A3B-UD-IQ4_XS-TextOnly",
  "env": {
    "ANTHROPIC_BASE_URL": "http://127.0.0.1:13305",
    "ANTHROPIC_AUTH_TOKEN": "lemonade",
    "ANTHROPIC_API_KEY": "",
    "ANTHROPIC_MODEL": "Qwen4-35B-A3B-UD-IQ4_XS-TextOnly",
    "ANTHROPIC_DEFAULT_SONNET_MODEL": "Qwen4-35B-A3B-UD-IQ4_XS-TextOnly",
    "ANTHROPIC_DEFAULT_OPUS_MODEL": "Qwen4-35B-A3B-UD-IQ4_XS-TextOnly",
    "ANTHROPIC_DEFAULT_HAIKU_MODEL": "Qwen4-35B-A3B-UD-IQ4_XS-TextOnly",
    "CLAUDE_CODE_SUBAGENT_MODEL": "Qwen4-35B-A3B-UD-IQ4_XS-TextOnly",
    "CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC": "1",
    "CLAUDE_CODE_MAX_CONTEXT_TOKENS": "32768",
    "CLAUDE_CODE_MAX_OUTPUT_TOKENS": "4096"
  }
}
```

`CLAUDE_CODE_MAX_CONTEXT_TOKENS` must not exceed what the engine was started with (Strata 131072, Lemonade 65536 in
the setup of this repo), see [`history/lemonade/performance-findings.md`](../history/lemonade/performance-findings.md) §13.

A running session can be resumed with the other backend (`claude --settings <file> --resume`). The history is kept,
but the whole transcript has to be prefilled on the new engine at the next prompt.

## Unload and load

Only one engine should hold the model while you measure (VRAM is 8 GB).

**Unload Strata** (keeps the app and server process running): click *Unload* on the model in the Strata app or web
monitor. Check:

```bash
curl -sS http://127.0.0.1:47831/v1/models     # {"object":"list","data":[]} when nothing is loaded
nvidia-smi --query-compute-apps=pid,used_memory --format=csv,noheader
```

**Load Strata:** load the model in the app (`qwen4-35b-a3b-ud-iq4_xs`). It takes noticeably longer than Lemonade.
Wait until `/v1/models` lists it, then run the smoke test from the [benchmark guide](benchmark-guide.md).

**Unload Lemonade:**

```bash
lemonade unload                 # all models, or: lemonade unload <model>
lemonade status                 # shows loaded models and context size
```

**Load Lemonade:**

```bash
lemonade list --downloaded
lemonade load Qwen4-35B-A3B-UD-IQ4_XS-TextOnly    # or pick the model in the Lemonade app
lemonade status                                    # Status must be "ready"
```

Launch args such as context size, KV quantization or `--fit-target` are set in the Lemonade app, they are not part of
`lemonade load`. The args used for the benchmark runs are in
[`results/rtx4060-laptop-linux/machine.md`](../results/rtx4060-laptop-linux/machine.md). Check what actually runs:

```bash
ps -o args= -p "$(pgrep -f 'cuda/llama-server' | head -1)"
```

Load the **TextOnly** variant (no `--mmproj` in the args) for comparable numbers, and confirm it before every run.

## Benchmark either engine

`bench/bench.sh` talks to both, only the environment differs. Keep `--machine` the same and use the engine in
`--label` so the runs sit side by side:

```bash
# Strata (defaults)
bench/bench.sh --machine rtx4060-laptop-linux --label strata-clean --extras

# Lemonade via llama-server (no engine log in the Strata format, so only wall.tsv and gpu.txt)
STRATA_API=http://127.0.0.1:8001/v1/messages STRATA_MODEL=Qwen4-35B-A3B-UD-IQ4_XS-TextOnly STRATA_LOG=/nonexistent \
  bench/bench.sh --machine rtx4060-laptop-linux --label lemonade-clean --extras
```

Same rules as always: the driver session must run on a cloud model, nothing else may use the engine.
