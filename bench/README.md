# bench

`bench.sh` runs the Strata benchmark suite against the local engine and writes a results folder.

```bash
bench/bench.sh --machine <slug> [--label <text>] [--extras]
```

Output: `results/<slug>/<date>-<label>/` with

| File | Content |
|------|---------|
| `wall.tsv` | Per-request wall-clock t/s (client side) |
| `server.txt` | Engine log lines of this run (server-side generation and prompt t/s, draft acceptance) |
| `gpu.txt` | GPU samples every 10 s (only if `nvidia-smi` exists) |
| `env.txt` | Date, OS, GPU/CPU, API and model |

Suite: 6 prompts (250-800 tokens, identical to the earlier runs in the history docs). `--extras` adds two cold
large prompts (~3k and ~6k tokens) and a sustained 5x800-token run.

## Requirements

`bash`, `curl`, `jq`, `python3`, `awk`. `nvidia-smi` is optional.

## Environment variables

| Variable | Default |
|----------|---------|
| `STRATA_API` | `http://127.0.0.1:47831/v1/messages` |
| `STRATA_MODEL` | `qwen4-35b-a3b-ud-iq4_xs` |
| `STRATA_LOG` | `~/.local/share/strata/install/strata-qwen4-35b-a3b-ud-iq4_xs.log` (Linux) |

Without the engine log the script still produces wall-clock results, only `server.txt` is missing.

## Platforms

Developed and tested on Linux. The script avoids GNU-only calls (timing via `curl -w`, no `date +%N`) so
it should also work on macOS, but this is untested. If you run it elsewhere, set `STRATA_LOG` and fix what breaks.

Before a run read [`docs/benchmark-guide.md`](../docs/benchmark-guide.md): the driver must not use the engine
under test.
