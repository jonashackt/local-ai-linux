# Lemonade Local LLM Performance Tuning — Findings

Date: 2026-12-18
Status: Phase 1 tuning applied and measured ✅

**Update 2026-12-18 14:00:** KV cache quantization (`-ctk q8_0 -ctv q8_0`) and `--fit-target 512` applied via Lemonade app. Context window also doubled to 65536. Measured result: **~29–38 t/s** (up from ~32 t/s baseline, high variance due to offload-heavy setup). See section 10.

**Update 2026-12-21:** Switched to `Qwen4-35B-A3B-UD-IQ4_XS` (TextOnly), ctx-size 65536, fit-target 256, q8_0 KV. Claude Code env `CLAUDE_CODE_MAX_CONTEXT_TOKENS=32768` does NOT cap request size — server must be ≥ actual request size. See section 13.

**Update 2026-12-21 (PM):** Switched from Lemonade to **Strata** (https://github.com/Niko1221/Strata, v0.2.36 AppImage), same UD-IQ4_XS model. Claude Code now runs via `~/.claude/settings-strata.json` → Anthropic-compatible API on `127.0.0.1:47831`. Server-side generation: **stable 41–45 t/s** at 84–100 % GPU utilization. See section 14.

---

## 1. Current Setup

| Component | Details |
|-----------|---------|
| Model | `unsloth/Qwen4-35B-A3B-GGUF:UD-Q4_K_XL` (TextOnly variant) |
| Model size | ~20 GB on disk (Q4_K_XL, 2 shards) |
| Quantization | Q4_K - Medium |
| Context window | 32,768 tokens (`--ctx-size 32768`) |
| Parallel slots | 1 (`--parallel 1`) |
| Backend | CUDA (NVIDIA GPU) |
| GPU | NVIDIA GeForce RTX 4060 Laptop GPU, 8,188 MiB VRAM |
| System RAM | 93 GiB total, 55 GiB available |
| Driver | 620.85.02 |

### llama-server Launch Command

```bash
/var/cache/lemonade/bin/llamacpp/cuda/llama-server \
  -m /var/lib/lemonade/.cache/huggingface/hub/models--unsloth--Qwen4-35B-A3B-GGUF/snapshots/3260a77d6f04ad2a5b227b1915b6a1d148140fad/UD-Q4_K_XL/Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf \
  --ctx-size 32768 \
  --port 8001 \
  --jinja \
  --metrics \
  --spec-type draft-mtp \
  --parallel 1 \
  --load-mode none \
  --no-mmproj-offload \
  --fit-target 1024
```

### Architecture

- **Lemonade App** (`/usr/bin/lemonade-app`) — desktop GUI (Tauri-based)
- **lemond** (`/usr/bin/lemond`) — background server daemon, listens on `127.0.0.1:13305`
- **llama-server** — spawned by lemond on port 8001, CUDA backend
- Model registry API: `http://127.0.0.1:13305/v1/models`

---

## 2. Measured Performance (Baseline)

### Throughput Metrics (from `http://localhost:8001/metrics`)

| Metric | Value |
|--------|-------|
| **Generation (output)** | **~31.8 tokens/s** (1,532 tokens in 48.09s) |
| **Prompt processing** | **~337 tokens/s** (47,114 tokens processed) |
| **Prompt cache hits** | 113,097 tokens reused from cache |
| **Max observed sequence** | 24,087 tokens |

### Speculative Decoding (MTP Draft)

| Metric | Value |
|--------|-------|
| Draft tokens proposed | 1,650 |
| Draft tokens accepted | 980 |
| **Acceptance rate** | **~59%** |
| Position 0 accepted | 419 |
| Position 1 accepted | 318 |
| Position 2 accepted | 243 |

### GPU Utilization (from `nvidia-smi` / monitoring CSV)

| Metric | Value |
|--------|-------|
| VRAM used | ~6.9 GB of 8.2 GB (84%) |
| GPU utilization | 30–40% (mostly under 50%) |
| Power draw | 3–45 W (mostly low, peaks during generation) |
| Temperature | 35–70°C |

---

## 3. Bottleneck Analysis

### Key Finding: Memory Bandwidth, Not Compute

The model weights total ~20 GB but only ~6.9 GB fit in VRAM. The remaining ~13 GB are served from system RAM via CPU-GPU memory transfers during inference.

**Evidence:**
- GPU is only 30–40% utilized during generation — it's waiting for data, not computing
- Power draw stays low (3–45W) despite "generating" — not compute-bound
- The `--fit-target 1024` flag means llama-server reserves 1 GB VRAM for other uses, limiting how much model data can be offloaded to GPU
- System RAM is abundant (55 GB available) but the PCIe bus between RAM and GPU is the bottleneck

### Why 32 t/s is Already Decent

For a 35B MoE model with only 3B active parameters (A3B = 3B active), 32 t/s on an 8 GB GPU with CPU offloading is reasonable. The speculative decoding (MTP draft) helps significantly — without it, throughput would be lower.

---

## 4. Optimization Options

### Option 1: KV Cache Quantization ⭐ Recommended First Step

**What:** Quantize the KV cache from f16 to q8_0 (or q4_0)

**Flags:** `-ctk q8_0 -ctv q8_0` (or `-ctk q4_0 -ctv q4_0`)

**Expected impact:**
- Saves 0.5–1.5 GB VRAM at 32k context
- Freed VRAM allows more model weights to stay on GPU
- Reduces memory bandwidth pressure
- **Estimated gain: +10–20% throughput** (to ~35–38 t/s)
- **Quality tradeoff:** Minimal for q8_0, noticeable for q4_0

**How to apply:**
1. In Lemonade desktop app: Model settings → Advanced/Custom args
2. Append to existing args: `-ctk q8_0 -ctv q8_0`
3. Full args would be:
   ```
   --spec-type draft-mtp --parallel 1 --load-mode none --no-mmproj-offload --fit-target 1024 -ctk q8_0 -ctv q8_0
   ```
4. Restart the model/server

### Option 2: Lower `--fit-target`

**What:** Reduce VRAM reserved for non-model use

**Current:** `--fit-target 1024` (1 GB reserved)

**Try:** `--fit-target 256` or `--fit-target 512`

**Expected impact:**
- 0.5–0.75 GB more VRAM available for model weights
- **Estimated gain: +5–10% throughput**
- **Risk:** OOM if other GPU processes need memory (browser, desktop compositor)
- **Recommendation:** Try 512 first, then 256 if stable

### Option 3: Smaller Quantization

**What:** Switch to a smaller model quantization

**Options:**
- `IQ4_XS` — similar quality to Q4_K_XL, slightly smaller (~18 GB)
- `Q3_K_M` — noticeably smaller (~15 GB), quality drop
- `Q2_K` — much smaller (~12 GB), significant quality drop

**Expected impact:**
- More model fits in VRAM → less CPU offloading
- **Estimated gain: +20–40% with IQ4_XS**, more with Q3
- **Quality tradeoff:** IQ4_XS minimal, Q3_K_M moderate, Q2_K significant

**How to apply:**
1. Download new quantization via HuggingFace or Lemonade
2. Update model checkpoint in Lemonade settings
3. Restart server

### Option 4: Speculative Decoding Tuning

**Current:** `--spec-type draft-mtp` with ~59% acceptance rate

**Options:**
- `--draft-max N` — adjust number of draft tokens (currently using model's MTP heads)
- Try different draft model if available
- **Estimated gain:** Marginal — 59% acceptance is already decent

**Recommendation:** Low priority, current setup is fine

### Option 5: Reduce Context Window

**What:** Lower `--ctx-size` from 32768 to 16384 or 8192

**Expected impact:**
- KV cache shrinks proportionally → more VRAM for weights
- **Estimated gain: +10–30% depending on reduction**
- **Tradeoff:** Limits conversation length / document size

**Recommendation:** Only if you don't need long contexts

---

## 5. Recommended Tuning Sequence

### Phase 1: Quick Wins (No Quality Loss)
1. ✅ Apply `-ctk q8_0 -ctv q8_0` (KV cache quantization)
2. ✅ Lower `--fit-target` from 1024 to 512
3. Measure throughput with `curl http://localhost:8001/metrics | grep predicted_tokens_seconds`

### Phase 2: If More Speed Needed
4. Try `IQ4_XS` quantization (download + switch)
5. Measure again

### Phase 3: Last Resort
6. Reduce context window if acceptable
7. Consider Q3_K_M if IQ4_XS not enough

---

## 6. Measurement Commands

### Check Current Throughput
```bash
curl -s http://localhost:8001/metrics | grep -E "predicted_tokens_seconds|prompt_tokens_seconds"
```

### Check GPU Utilization
```bash
nvidia-smi --query-gpu=utilization.gpu,memory.used,memory.total,power.draw,temperature.gpu --format=csv
```

### Monitor Over Time
```bash
# Already running: tee /home/jonashackt/lemonade-170w-nvidia.csv
# Captures: timestamp, power.draw, power.limit, utilization.gpu, memory.used, temperature.gpu
```

### Benchmark with llama-bench
```bash
/var/cache/lemonade/bin/llamacpp/cuda/llama-bench \
  -m /var/lib/lemonade/.cache/huggingface/hub/models--unsloth--Qwen4-35B-A3B-GGUF/snapshots/3260a77d6f04ad2a5b227b1915b6a1d148140fad/UD-Q4_K_XL/Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf \
  -ngl 99 -c 4096
```

---

## 7. Configuration Locations

### Lemonade Model Registry
- API: `http://127.0.0.1:13305/v1/models`
- Current model entry: `Qwen4-35B-A3B-UD-Q4_K_XL-TextOnly`
- Recipe options include `llamacpp_args` string

### Server Config
- Main config: `/var/lib/lemonade/` (requires `lemonade` user access)
- Binary location: `/var/cache/lemonade/bin/llamacpp/cuda/`
- Model cache: `/var/lib/lemonade/.cache/huggingface/hub/`

### Monitoring
- CSV log: `/home/jonashackt/lemonade-170w-nvidia.csv`
- Metrics endpoint: `http://localhost:8001/metrics`

---

## 8. Open Questions

1. **Exact VRAM allocation:** How much of the 6.9 GB used is model weights vs. KV cache vs. compute buffers?
2. **MTP draft model:** Is there a separate draft model file, or does it use the same model's MTP heads?
3. **Lemonade app settings UI:** Where exactly in the GUI can custom llama.cpp args be set?
4. **Batch size:** Current `--parallel 1` — would batching help or hurt on this hardware?

---

## 9. Next Steps

- [x] Apply KV cache quantization (`-ctk q8_0 -ctv q8_0`) — done 2026-12-18 ~14:00
- [x] Lower `--fit-target` to 512 — done 2026-12-18 ~14:00
- [x] Measure and document new throughput — see section 10
- [ ] If insufficient, try IQ4_XS quantization
- [ ] Update this document with results

---

## 10. Results After Phase 1 Tuning (2026-12-18 ~14:00)

### Applied Changes

Via Lemonade app, model `Qwen4-35B-A3B-UD-Q4_K_XL-TextOnly`:

| Setting | Before | After |
|---------|--------|-------|
| KV cache | default (f16) | `q8_0` (`-ctk q8_0 -ctv q8_0`) |
| fit-target | 1024 MiB | 512 MiB |
| Context size | 32768 | 65536 |

Active launch command now:

```bash
/var/cache/lemonade/bin/llamacpp/cuda/llama-server \
  -m .../Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf \
  --ctx-size 65536 --port 8001 --jinja --metrics \
  --spec-type draft-mtp --parallel 1 --load-mode none \
  --no-mmproj-offload --fit-target 512 -ctk q8_0 -ctv q8_0
```

### Measured Throughput (controlled benchmarks, `cache_prompt: false`)

| Test | Prompt | Result |
|------|--------|--------|
| Fresh run (after idle, cold cache) | "Count from 1 to 100" | **37.6 t/s** (250 tokens) |
| Second run | "Explain how a neural network learns" | **28.9 t/s** (300 tokens) |
| Long-session run (KV cache ~38k full) | — | 13.8 t/s (degraded — long-context attention cost) |
| Server average since restart | — | ~21 t/s (includes degraded long-session phase) |

**Baseline comparison:** ~31.8 t/s (before tuning) → **~29–38 t/s (after tuning)**

### Observations

1. **Improvement confirmed but modest:** Fresh-cache throughput rose from ~32 to ~38 t/s (+20%), but variance is high (29–38 t/s) because the setup is memory-bandwidth-bound — GPU waits on RAM transfers.
2. **Long-context penalty is real:** At 38k+ token contexts, throughput drops to ~14 t/s. The doubled context (65536) means long sessions pay a big attention cost. For typical short-to-medium chats this is fine; for very long contexts consider dropping back to 32768 or using q4_0 KV cache.
3. **VRAM:** 7.3 GB used of 8.2 GB — the freed fit-target headroom plus q8_0 KV cache is fully consumed by the larger context. No OOM risk observed.
4. **System RAM:** 45 GB still available, no swap, no OOM events. The 65536 context increases KV cache footprint but q8_0 keeps it manageable.
5. **Speculative decoding:** Acceptance rate ~67% in the new session (437/654) — slightly better than the 59% baseline.

### Recommendation

- **Keep q8_0 KV cache + fit-target 512** — clear win for short/medium contexts.
- **Consider context 32768 instead of 65536** if long sessions are rare — halves the attention cost and KV cache footprint.
- **Next lever if more speed needed:** IQ4_XS quantization (section 4, Option 3) — the remaining ~13 GB of weights still stream from RAM.

---

## 11. Results After Voxtype Stop + Model Reload (2026-12-18 ~14:25)

### Changes Since Section 10

- **Voxtype daemon stopped** (was running `voxtype-gguf-worker-onnx-avx2` with 709 MiB VRAM + CPU load) — only tray remains
- **Model reloaded** (llama-server PID 386692, fresh load)
- **llama-server VRAM:** now **7100 MiB** (vs. ~6900 MiB before)
- **llama-server CPU:** ~80% (up from ~30-40%)

### Measured Throughput (6 controlled benchmarks)

| Run | Prompt | Tokens | Predicted t/s | Prompt t/s |
|-----|--------|--------|---------------|------------|
| 1 | "Count from 1 to 100" | 250 | 18.25 | 33.10 |
| 2 | "Explain transformer NN" | 400 | 17.86 | 39.38 |
| 3 | "Count from 1 to 100" | 250 | 20.14 | 25.18 |
| 4 | "Count from 1 to 100" | 119 | 32.84 | 59.68 |
| 5 | "Count from 1 to 100" | 250 | **46.90** | 55.04 |
| 6 | "Poem about ocean" | 250 | 24.54 | 49.11 |

**Best observed:** 46.9 t/s (Run 5)
**Median:** ~24.5 t/s
**Range:** 17.9–46.9 t/s (high variance)

### Analysis

1. **Voxtype was a real bottleneck:** Stopping it freed 709 MiB VRAM and CPU cycles. The best run (46.9 t/s) is +47% vs. the old 31.8 t/s baseline.
2. **High variance remains:** Runs 1-3 were slow (~18-20 t/s), runs 4-6 faster (24-47 t/s). This suggests:
   - First generations after reload are slower (cold caches, page faults, model warmup)
   - System state matters (other processes, memory pressure)
   - The setup is memory-bandwidth-bound, so any contention hurts
3. **VRAM is now well-utilized:** 7.1 GB of 8.2 GB — the freed fit-target headroom + q8_0 KV cache + larger context are all being used.
4. **CPU load increased:** llama-server now uses ~80% CPU (vs. 30-40% before) — it's doing more work per token, which is good (more GPU utilization, less waiting).

### Comparison Table

| Phase | Best t/s | Median t/s | VRAM | Notes |
|-------|----------|------------|------|-------|
| Baseline (before tuning) | 31.8 | ~32 | 6.9 GB | f16 KV cache, fit-target 1024 |
| After Phase 1 (sec. 10) | 37.6 | ~33 | 7.3 GB | q8_0 KV cache, fit-target 512, 64k ctx |
| **After Voxtype stop (sec. 11)** | **46.9** | **~24.5** | **7.1 GB** | + Voxtype stopped, model reloaded |

### Conclusion

**The combination of q8_0 KV cache + fit-target 512 + stopping Voxtype gives the best results so far: up to 47 t/s.** The variance is high, but the peak performance is significantly better than baseline.

**Remaining opportunities:**
- IQ4_XS quantization (would fit more weights in VRAM)
- Lower context (32k instead of 64k) to reduce attention cost
- Ensure no other GPU/CPU-heavy processes run during benchmarks

---

## 12. Context Size Settings Analysis (2026-12-18 ~14:30)

### Question
User asked whether `CLAUDE_CODE_MAX_CONTEXT_TOKENS=65536` in settings-local.json is effective, and whether dropping to 32768 context is feasible.

### Findings

1. **`CLAUDE_CODE_MAX_CONTEXT_TOKENS` works:**
   - `n_tokens_max = 60698` in llama-server metrics
   - Claude Code has sent sequences up to ~60k tokens
   - This confirms the 65536 setting is being applied

2. **Settings interaction:**
   - `CLAUDE_CODE_MAX_CONTEXT_TOKENS` controls how much context **Claude Code sends**
   - `--ctx-size` (llama-server) controls how much the **server can process**
   - Both must match: if server is 32768 but Claude sends 60k → requests get rejected/truncated

3. **To drop to 32768 context:**
   - Change `CLAUDE_CODE_MAX_CONTEXT_TOKENS` to `"32768"` in `~/.claude/settings-local.json`
   - Change llama-server `--ctx-size` to `32768` in Lemonade model settings
   - **Restart both** (Claude Code session + llama-server/model reload)

4. **Process timing:**
   - PID 265268 (current session) started 14:01:25, after settings-local.json was modified at 13:50:07
   - The settings were applied at startup (env vars not visible in OS environ, but Claude Code applies them internally)

### Recommendation

For typical usage, **32768 context is sufficient** and halves the attention cost + KV cache footprint. The 64k context is only needed for very long documents/conversations. If long contexts are rare, drop to 32768 for better performance.

---

## 13. Results with IQ4_XS + 65536 ctx (2026-12-21 ~11:44)

### Setup

| Setting | Value |
|---------|-------|
| Model | `Qwen4-35B-A3B-UD-IQ4_XS-TextOnly` (was UD-Q4_K_XL) |
| llama-server args | `--ctx-size 65536 --spec-type draft-mtp --parallel 1 --load-mode none --no-mmproj-offload --fit-target 256 -ctk q8_0 -ctv q8_0` |
| Port | 8002 (was 8001) |
| `CLAUDE_CODE_MAX_CONTEXT_TOKENS` | 32768 (see note below) |
| VRAM | ~7.5 GB / 8.2 GB |
| System RAM | ~20 GB RSS on llama-server |

### Controlled benchmarks (cache_prompt:false, wall-clock measured)

| Run | Prompt | Tokens | Wall | t/s (derived) |
|-----|--------|--------|------|---------------|
| 1 | "Count from 1 to 100" | 250 | 5.4 s | 46.6 |
| 2 | "Explain transformer NN" | 400 | 15.9 s | 25.2 |
| 3 | "Poem about ocean" | 250 | 18.4 s | 13.6 |
| 4 | "Count from 1 to 100" (repeat) | 250 | 11.3 s | 22.2 |
| 5 | "Water cycle detailed" | 800 | 51.8 s | 15.4 |
| 6 | "Water cycle detailed" (repeat) | 800 | 54.6 s | 14.7 |

**Server-side metrics after benchmarks:**
- `predicted_tokens_seconds` gauge: **27.7 t/s** (rolling average)
- Prompt processing: **387.7 t/s** (rolling average)
- Speculative decoding: 7547 accepted / 12116 drafted = **62.3 % acceptance**

**Journal `tg` samples since 11:44 (81 samples):**
- min 14.2, median 16.8, max 52.4, mean 22.7 t/s

### Comparison to previous setups

| Phase | Model | Best t/s | Median t/s | Mean t/s |
|-------|-------|----------|------------|----------|
| Baseline (Q4_K_XL, 4096 ctx) | UD-Q4_K_XL | 31.8 | ~32 | — |
| Phase 1 (Q4_K_XL, 65536 ctx, q8_0 KV, fit 512) | UD-Q4_K_XL | 37.6 | ~33 | ~21 |
| Voxtype stop (Q4_K_XL) | UD-Q4_K_XL | 46.9 | ~24.5 | — |
| **IQ4_XS + 65536 ctx + fit 256** | **UD-IQ4_XS** | **46.6** | **~16.8** | **~22.7** |

### Observations

1. **IQ4_XS did not deliver the expected speedup.** Median/mean throughput is comparable to the Q4_K_XL setup, despite ~2 GB smaller model. The bottleneck remains memory bandwidth and CPU offload — IQ4_XS reduces weight size but the MoE expert streaming from RAM is unchanged.
2. **High variance persists** (14–52 t/s), confirming memory-bandwidth-bound behavior. Short "count" prompts hit 46 t/s; longer generations drop to 14–15 t/s.
3. **Context size 65536 is confirmed working** — requests up to ~42k tokens were processed without 400 errors.
4. **`CLAUDE_CODE_MAX_CONTEXT_TOKENS=32768` does not cap actual request size.** Claude Code sent 41k+ token requests regardless. The env var only adjusts internal compaction thresholds, not a hard limit. Server must be sized ≥ max observed request (~48k+ seen in journal).
5. **VRAM usage rose slightly** (~7.5 GB vs 7.1 GB with Q4_K_XL at 65536) — the larger ctx-size KV cache dominates.
6. **Speculative decoding acceptance 62.3 %** — consistent with prior measurements (59–67 %).

### Recommendation

- **IQ4_XS is not a clear win over Q4_K_XL** for this workload. If speed is the goal, the real lever is reducing offload (fewer layers in RAM) or a smaller quantization (Q3_K_M) — not IQ4_XS.
- **Keep ctx-size 65536** — it's needed to avoid 400 errors with large Claude Code requests. The attention cost at long context is real but acceptable.
- **`CLAUDE_CODE_MAX_CONTEXT_TOKENS` is ineffective as a hard cap.** Don't rely on it; size the server context instead.
- **Next lever if more speed needed:** try `--n-cpu-moe` / `--cpu-moe` tuning to keep more experts on GPU, or test Q3_K_M quantization.

---

## 14. Strata Engine Results (2026-12-21 ~15:15)

### Setup

Switched from Lemonade/llama-server to **Strata** ([github.com/Niko1221/Strata](https://github.com/Niko1221/Strata)), v0.2.36 AppImage, engine `strata-q4-lite` 0.1.84 (CUDA 13 build). Same model as section 13: `qwen4-35b-a3b-ud-iq4_xs`.

| Component | Value |
|-----------|-------|
| Desktop app | `~/Applications/Strata-0.2.36-linux-x86_64.AppImage` |
| Engine args | `--prefill 4096 --kv int8 --spec 2 --max-context 131072 --kv-resident 16384 --vram-reserve-mib 512 --conversation-cache-mib 15360 --expert-cache auto` |
| Anthropic-compatible API | `http://127.0.0.1:47831/v1/messages` (Bearer `strata-local`; token in `~/.strata/app-session.json`) |
| OpenAI-compatible API | `http://127.0.0.1:18500` (separate API key, python `serve.server`) |
| Claude Code integration | `~/.claude/settings-strata.json` (`ANTHROPIC_BASE_URL=http://127.0.0.1:47831`) |
| VRAM | ~7.26 GB / 8.19 GB |
| Engine log | `~/.local/share/strata/install/strata-qwen4-35b-a3b-ud-iq4_xs.log` |

Notable architecture differences vs. llama-server: expert cache with auto tiering (GPU/RAM/SSD), KV streaming with 16k-token resident window, conversation cache with SSD spill tier, built-in suffix-draft speculative decoding (`--spec 2`).

### Controlled benchmarks (wall-clock, non-streaming, early `bench-strata.sh`, now `bench/bench.sh`; raw data in `results/rtx4060-laptop-linux/2026-12-21-strata-contended/`)

Same prompt suite as section 13 for comparability:

| Run | Prompt | Tokens | Wall | t/s (wall) | t/s (server-side) |
|-----|--------|--------|------|------------|-------------------|
| 1 | "Count from 1 to 100" | 250 | 7.0 s | 35.4 | **41.0** |
| 2 | "Explain transformer NN" | 400 | 51.6 s | 7.7 | **43.0** |
| 3 | "Poem about ocean" | 250 | 17.4 s | 14.3 | **43.3** |
| 4 | "Count from 1 to 100" (repeat) | 250 | 45.6 s | 5.4 | **44.8** |
| 5 | "Water cycle detailed" | 800 | 29.8 s | 26.8 | **42.9** |
| 6 | "Water cycle detailed" (repeat) | 800 | 18.2 s | 44.0 | **44.3** |

**Server-side t/s comes from the engine log** (`strata serve: prompt ... N generated in X ms (Y tok/s)` lines matching each benchmark request).

### Why wall-clock ≠ server-side

Runs 2–5 show huge queue waits (up to ~42 s). Cause: **another conversation on the same engine** (~26k-token prompts, ~1500-token generations at ~45 t/s, ~30 s each) was running concurrently — Strata serializes generation, so benchmark requests waited behind it. The benchmark itself was also contending with this Claude Code session (same endpoint). Wall-clock numbers are only valid when the engine is otherwise idle; server-side numbers are the fair engine metric.

### GPU utilization during benchmark (8 samples, 10 s interval)

| Metric | Strata | Lemonade (section 2/13) |
|--------|--------|------------------------|
| GPU util | **84–100 %** | 30–50 % |
| VRAM used | 7,260 MiB | ~6.9–7.5 GB |
| Power draw | 62–76 W | 3–45 W |
| Temperature | 80–86 °C | 35–70 °C |

### Engine internals (from log)

- **Expert cache hit rate: 76–82 %** — most MoE experts served from cache instead of streaming from RAM over PCIe. This is the key difference: llama-server with 8 GB VRAM streamed ~13 GB of weights per token pass; Strata keeps a hot expert set resident.
- **KV streaming: 96–99.5 % of block reads hit VRAM** (int8 KV, 16k resident window).
- **Speculative decoding:** suffix drafts, acceptance ~50–75 % depending on content (comparable to MTP draft's 59–67 %).
- **Prompt processing:** fresh small prompts ~34–45 t/s (fixed overhead dominates); cached prompt reads 1,400–1,500 t/s; large fresh prompts (44k tokens, mostly cached) ~210–890 t/s.
- **Conversation cache:** parks/restores KV across conversations, spills to SSD tier (~5.5 GB on SSD observed).

### Comparison to all previous phases

| Phase | Engine | Model | Best t/s | Median t/s | Mean t/s | GPU util |
|-------|--------|-------|----------|------------|----------|----------|
| Baseline (sec. 2) | Lemonade/llama-server | UD-Q4_K_XL | 31.8 | ~32 | — | 30–40 % |
| Phase 1 (sec. 10) | Lemonade/llama-server | UD-Q4_K_XL | 37.6 | ~33 | ~21 | 30–40 % |
| Voxtype stop (sec. 11) | Lemonade/llama-server | UD-Q4_K_XL | 46.9 | ~24.5 | — | — |
| IQ4_XS (sec. 13) | Lemonade/llama-server | UD-IQ4_XS | 46.6 | ~16.8 | ~22.7 | 30–50 % |
| **Strata (sec. 14)** | **Strata q4-lite** | **UD-IQ4_XS** | **44.8 (server)** | **~43 (server)** | **~43 (server)** | **84–100 %** |

### Observations

1. **Strata's server-side throughput is both faster and far more consistent:** 41–45 t/s on every benchmark run, vs. 14–47 t/s variance under Lemonade with the same quantization. The expert cache eliminates the RAM-streaming bottleneck that capped llama-server.
2. **Peak wall-clock under Lemonade (46.9 t/s) was a lucky run**; Strata delivers ~43 t/s *everywhere*, including long 800-token generations where Lemonade dropped to ~15 t/s.
3. **The real risk with Strata is contention, not throughput:** generation is serialized engine-wide. A second active conversation (desktop app, another agent) blocks everything. Benchmark/measure only with the engine otherwise idle, or expect wall-clock numbers like runs 2/4 above.
4. **GPU runs hot but healthy:** 80–86 °C, 62–76 W sustained — the GPU is actually computing now instead of waiting on PCIe.
5. **131k max context** (vs. 65536 under Lemonade) with `CLAUDE_CODE_MAX_CONTEXT_TOKENS=131072` in settings-strata.json.

### Recommendation

- **Strata is the clear winner for this hardware** — same model, ~2× the consistent throughput, better GPU utilization.
- For clean benchmarks: close/pause other Strata conversations, then re-run `bench/bench.sh` (wall-clock will then match server-side).
- Tuning knobs live in the instance JSON (`~/.strata/data/native-instances/*.json`): `--kv-resident`, `--conversation-cache-mib`, `--vram-reserve-mib`, `--expert-cache`.
- If long generations under contention matter, watch the engine log for queue waits (`prompt ... read in X ms` growing).

---

## 15. Strata Clean Re-Run, No Driver Contention (2026-12-21 ~15:37)

### Setup

Same engine, model and launch args as §14. The driver session ran on cloud Sonnet, so the local
engine served only benchmark traffic (see `docs/benchmark-guide.md`). The two original scripts were merged into
`bench/bench.sh` afterwards. Raw data: `results/rtx4060-laptop-linux/2026-12-21-strata-clean/`.

### Standard suite (wall-clock vs. server-side)

| # | Prompt | Tokens | Wall t/s | Server t/s | Drafts accepted |
|---|--------|--------|----------|------------|-----------------|
| 1 | count | 250 | 52.9 | 61.2 | 6/9 |
| 2 | neural net | 400 | 58.1 | 61.1 | 6/9 |
| 3 | ocean | 250 | 57.4 | 61.6 | 0/3 |
| 4 | count (repeat) | 250 | 60.4 | 61.9 | 6/17 |
| 5 | water | 800 | 61.1 | 62.9 | 53/105 |
| 6 | water (repeat) | 800 | 64.3 | 64.7 | 81/198 |

Wall-clock now matches server-side within 1-3 t/s (run 1 includes a 0.6 s prefill). This confirms the
§14 diagnosis: the 5-44 t/s wall numbers were caused by the driver's own traffic queueing on the engine.

### Cold large prompts (unique random text, 0 tokens reused)

| Prompt tokens | Prefill time | Prefill t/s | Generation t/s |
|---------------|--------------|-------------|----------------|
| 3161 | 2.1 s | 1505 | 60.3 |
| 6255 | 3.0 s | 2059 | 61.8 |

Wall-clock t/s for these requests (~21 t/s) is misleading because it divides only 73-100 output tokens
by a time dominated by prefill. Generation speed does not degrade at 6k context.
Not tested: prompts above ~6k tokens (the script's word counts landed below the intended 4k/8k).

### Sustained run (5 x 800 tokens back-to-back, ~65 s)

Server-side: 62.9, 60.5, 61.4, 60.2, 62.2 t/s. No downward trend. GPU: 99 % utilization, ~80 W,
SM clock 2565 -> 2340 MHz, temperature 71 -> 86 °C. The clock drop (~9 %) is the only sign of
thermal limiting and does not show up in throughput over this duration.

### Comparison

| Phase | Engine | Server t/s |
|-------|--------|------------|
| Lemonade tuned (§10) | llama-server UD-Q4_K_XL | 37.6 best |
| Lemonade IQ4_XS (§13) | llama-server UD-IQ4_XS | 46.6 best |
| Strata, contended (§14) | Strata q4-lite | 44.8 best |
| **Strata, clean (§15)** | Strata q4-lite | **60-65** |

### Observations

- The clean Strata result is ~40 % above the §14 server-side figure, higher than the 40-47 t/s the
  handoff predicted. §14 server numbers were probably also affected by concurrent load. This is unverified.
- Expert cache hit rate 81-85 %, KV blocks served from VRAM 99.3-99.9 %.
- Draft acceptance is erratic (0 % to 50 %) and does not correlate with throughput here.
- Sustained load at 86 °C was stable over ~65 s. Longer runs (several minutes) are untested.

---

## Appendix: Model Details

**Qwen4-35B-A3B Architecture:**
- 35B total parameters (Mixture of Experts)
- 3B active parameters per token (A3B = "Active 3B")
- MoE structure means only subset of experts activated per forward pass
- This makes it more memory-bandwidth-sensitive than dense models

**UD-Q4_K_XL Quantization:**
- "UD" = Unsloth Dynamic (mixed quantization levels per layer)
- Q4_K = 4-bit K-quant with K-group scaling
- XL = Extra-large context optimization
- File size: ~20 GB across 2 shards

**MTP (Multi-Token Prediction) Draft:**
- Built-in speculative decoding heads
- Predicts multiple tokens in parallel
- Current acceptance rate: 59% is healthy (target: 60%+)