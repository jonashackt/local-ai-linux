# Strata Local-LLM Benchmark Handoff

Purpose: everything a fresh Claude Code session needs to run controlled performance
benchmarks against the **local Strata inference engine** on this machine — without
the benchmark driver itself contending with the engine under test.

Date prepared: 2026-12-21

---

## 1. Why this handoff exists

Previous benchmarks (see `performance-findings.md`, sections 10–14) were run from a
Claude Code session that **itself used the local Strata engine** as its model backend.
Every tool call by the benchmarking agent generated tokens on the same engine, and
Strata **serializes generation engine-wide** — so benchmark requests queued behind the
agent's own traffic. Result: wall-clock numbers as low as 5–8 t/s while server-side
throughput was a stable 41–45 t/s.

**Fix:** run the benchmark driver as a Claude Code session on **cloud Sonnet**
(i.e. `ANTHROPIC_BASE_URL` pointing at the Anthropic API, NOT at Strata), on this same
machine. The local Strata engine then serves only benchmark workload.

> ⚠️ The driver session must run on the same machine (Strata binds to `127.0.0.1`
> only), but its own model must NOT be the local engine. If you are reading this from
> a session configured via `~/.claude/settings-strata.json`, you ARE the contention —
> start a fresh session with cloud Sonnet instead.

---

## 2. Verified facts (re-check commands included)

| Fact | Value | Re-check command |
|------|-------|------------------|
| Strata app | v0.2.36 AppImage, running | `ps aux \| grep -i strata \| grep -v grep` |
| Engine | `strata-q4-lite` 0.1.84 CUDA 13 | `ps aux \| grep strata-q4-lite` |
| Model | `qwen4-35b-a3b-ud-iq4_xs` (Unsloth UD-IQ4_XS) | `jq -r .lastLoaded.model ~/.strata/data/native-host.json` |
| Anthropic-compatible API | `http://127.0.0.1:47831/v1/messages` | see §3 |
| GPU | NVIDIA RTX 4060 Laptop, 8188 MiB VRAM, 93 GiB RAM | `nvidia-smi` |
| Engine log | `~/.local/share/strata/install/strata-qwen4-35b-a3b-ud-iq4_xs.log` | — |
| Instance config | `~/.strata/data/native-instances/*.json` | — |

Engine launch args (from instance config — do not change unless tuning):

```
--prefill 4096 --kv int8 --spec 2 --max-context 131072
--kv-resident 16384 --vram-reserve-mib 512 --conversation-cache-mib 15360
--expert-cache auto
```

---

## 3. API access

Endpoint (Anthropic Messages API compatible):

```
POST http://127.0.0.1:47831/v1/messages
```

Auth: any Bearer token works on the local endpoint (the desktop app uses
`strata-local`). The session token lives in `~/.strata/app-session.json`
(`.token` field) — pipe it inline, never echo it into transcripts.

Smoke test:

```bash
curl -sS http://127.0.0.1:47831/v1/messages \
  -H 'Content-Type: application/json' \
  -H 'Authorization: Bearer strata-local' \
  -H 'anthropic-version: 2023-06-01' \
  -d '{
    "model": "qwen4-35b-a3b-ud-iq4_xs",
    "max_tokens": 64,
    "stream": false,
    "messages": [{"role": "user", "content": "Say OK."}]
  }' | jq '{usage, stop_reason}'
```

Expected: `usage.output_tokens` ≈ 64, response in a few seconds at idle.

There is also an OpenAI-compatible server on `127.0.0.1:18500`, but it requires a
separate API key from the instance config — prefer the 47831 endpoint above.

---

## 4. Benchmark procedure

### 4.1 Pre-flight: verify the engine is idle

```bash
tail -5 ~/.local/share/strata/install/strata-qwen4-35b-a3b-ud-iq4_xs.log
date '+%T'
```

If log lines are timestamped within the last ~60 s, another conversation is active —
wait or ask the user to pause it. Also check nothing else hits the engine:

```bash
nvidia-smi --query-gpu=utilization.gpu,memory.used --format=csv
```

Idle engine ≈ 0–5 % GPU utilization.

### 4.2 Run the suite

```bash
./bench-strata.sh | tee bench-strata-results-$(date +%F-%H%M).txt
```

The script (already in this repo) runs 6 non-streaming requests, wall-clock measured,
mirroring the historical suite in `performance-findings.md` §13/§14:

1. "Count from 1 to 100, one number per line." (250 tok)
2. "Explain how a neural network learns, step by step." (400 tok)
3. "Write a poem about the ocean." (250 tok)
4. "Count from 1 to 100, one number per line." (250 tok, repeat)
5. "Explain the water cycle in great detail, ..." (800 tok)
6. same as 5 (800 tok, repeat)

### 4.3 Extract server-side throughput

Wall-clock includes queueing; the engine log has the fair per-request number:

```bash
grep 'generated in' ~/.local/share/strata/install/strata-qwen4-35b-a3b-ud-iq4_xs.log | tail -10
```

Look for lines matching the benchmark prompt sizes (~30–45 token prompts,
250/400/800 generated tokens). Format:

```
strata serve: prompt N tokens = R reused + X read in T ms (P tok/s), G generated in D ms (S tok/s), drafts accepted A of B, C checkpoints
```

`S` = generation t/s, `P` = prompt-processing t/s, `A/B` = draft acceptance.
Also note the `decode expert cache hit rate` and `KV streaming` lines after each request.

### 4.4 GPU samples during the run

```bash
nvidia-smi --query-gpu=utilization.gpu,memory.used,power.draw,temperature.gpu --format=csv,noheader
```

Sample every 10 s in a parallel background loop (as `gpu-samples-strata.txt` shows).

### 4.5 Report

For each run record: prompt, tokens, wall time, wall t/s, server-side t/s, prompt
t/s, draft acceptance. Then GPU util/power/temp range. Compare against the baseline
table in §5.

---

## 5. Baselines to compare against (from `performance-findings.md`)

| Phase | Engine | Model | Best t/s | Median t/s | GPU util |
|-------|--------|-------|----------|------------|----------|
| Lemonade baseline (§2) | llama-server | UD-Q4_K_XL | 31.8 | ~32 | 30–40 % |
| Lemonade tuned (§10) | llama-server | UD-Q4_K_XL | 37.6 | ~33 | 30–40 % |
| Lemonade IQ4_XS (§13) | llama-server | UD-IQ4_XS | 46.6 | ~16.8 | 30–50 % |
| Strata idle-contention run (§14) | Strata q4-lite | UD-IQ4_XS | 44.8 (server) | ~43 (server) | 84–100 % |

Strata §14 wall-clock numbers (5–44 t/s) were degraded by the driver session's own
traffic. **A clean run of this handoff should show wall-clock ≈ server-side ≈ 40–47 t/s.**
If it does, that confirms the contention diagnosis and gives the official Strata numbers.

Additional things worth measuring in a clean run:

- **Prompt processing on a large fresh prompt** (the §14 log showed ~210–890 t/s on
  44k-token prompts with partial cache reuse; a truly cold large prompt is unmeasured).
- **Long-context degradation**: §14 showed Strata holding ~43 t/s at 800-token
  generations, but no test above ~1k tokens of context. Try a 4k–8k token prompt.
- **Sustained throughput**: run the 800-token prompt 5× back-to-back; check for
  thermal throttling (GPU was 80–86 °C under load).

---

## 6. Environment notes for the driver session

- Start Claude Code **without** `--settings ~/.claude/settings-strata.json` so the
  agent brain is cloud Sonnet, not the local engine.
- Working directory: this repo (`lemonade-setup/`).
- Chat with the user in German; all files written to the repo in English.
- Do not commit/push without asking the user first.
- Write results into a new section of `performance-findings.md` (continue the
  section numbering) and/or a timestamped `bench-strata-results-*.txt` file.

## 7. Task checklist for the fresh session

- [ ] Smoke test the API (§3) — confirm ~immediate response
- [ ] Pre-flight idle check (§4.1)
- [ ] Run `bench-strata.sh`, tee results (§4.2)
- [ ] Extract server-side t/s + cache stats from engine log (§4.3)
- [ ] Record GPU stats (§4.4)
- [ ] Optional extras: cold large-prompt processing, long-context test, sustained run (§5)
- [ ] Document results as a new section in `performance-findings.md`
- [ ] Compare against §5 baseline table; state whether wall-clock now matches server-side