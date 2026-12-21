# Lemonade / llama.cpp Performance & System Investigation

Date: 2026-12-18 · Host: pikepad (ThinkPad P1 Gen 6) · Investigated read-only.
Model under analysis: `unsloth/Qwen4-35B-A3B-GGUF` UD-Q4_K_XL, registered as
`Qwen4-35B-A3B-UD-Q4_K_XL-TextOnly`.

All findings below were measured live. Commands to re-verify are given inline.

---

## 0. Executive summary (top levers, ranked)

| # | Finding | Impact | Effort |
|---|---------|--------|--------|
| 1 | **ctx_size is 4096, not 16384.** Auto-tune shrank it. Requests >4096 tokens are rejected with a 400. | Blocks Claude Code & long chats entirely | Low (set explicitly) |
| 2 | **18 MCP tools + system prompt add ~3169 tokens (92%) to every GUI request.** | ~10 s prefill on cold cache | Low (disable tools) |
| 3 | **Prompt cache works at the backend but is not driven by the GUI.** `cache_prompt` is not sent by the web app and not a known Lemonade field. | Cold prefill every new conversation | Medium |
| 4 | **NVIDIA userspace/kernel driver mismatch (620.85.02 vs 620.70.06).** `nvidia-smi`/NVML broken until reboot. | Monitoring blind | Low (reboot) |
| 5 | **MTP speculative decoding shows 0 draft tokens** in metrics — it loaded but has not actually drafted yet this session. Acceptance rate unmeasured. | Unknown speedup | Low (measure) |

---

## 1. Actual runtime configuration (verified)

### 1.1 Running processes

```
$ ps aux | grep -iE "lemonade|llama" | grep -v grep
lemonade  3248912  /usr/bin/lemond                                    (started Dec 14)
jonashackt 3222967  /usr/bin/lemonade-app                             (Tauri desktop, started 10:45)
lemonade  3489966  .../llamacpp/cuda/llama-server ...                 (started 11:39)
jonashackt 3672334  lemonade launch claude --model Qwen4-...-TextOnly (started 12:26)
```

Note: `lemond` has been running since **Dec 14**, but the package on disk was
upgraded to **2026.50.10** on **Dec 18 11:50** (see pacman.log). The *running*
server still reports **2026.46.2** (`GET /metrics` → `lemonade_server_info`).
The 2026.50.10 binary only takes effect after a `lemond` restart. This matters
because config keys and behaviour may differ between the two.

### 1.2 llama-server start arguments (the TextOnly variant actually used)

From `/proc/3489966/cmdline`:

```
llama-server
  -m .../Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf
  --ctx-size 4096
  --port 8001
  --jinja
  --metrics
  --spec-type draft-mtp
  --parallel 1
  --load-mode none
  --no-mmproj-offload
  --fit-target 1024
```

These match the saved recipe options for
`user.Qwen4-35B-A3B-UD-Q4_K_XL-TextOnly` (see `GET /v1/models`):

```
"recipe_options": {
  "llamacpp_args": "--spec-type draft-mtp --parallel 1 --load-mode none --no-mmproj-offload --fit-target 1024"
}
```

**Important discrepancies vs. the brief:**
- Context is **4096**, not 16384. The 16384 belonged to the *multimodal*
  registration `Qwen4-35B-A3B-GGUF-UD-Q4_K_XL`. The TextOnly variant was
  auto-tuned down to 4096 (`Auto-tune ctx_size resolved to 4096` in journal,
  10:45:47 and 11:39:18).
- `--no-mmproj-offload` is present but the model carries **no mmproj at all**
  (TextOnly registration lists only the `main` checkpoint, no mmproj). So the
  flag is a no-op here. Confirmed: `/props` reports
  `modalities: {vision:false, video:false, audio:false}` and the load log shows
  **no** `loaded multimodal model` line for this instance (the 10:16/10:28
  multimodal loads did log it; the 10:45+ TextOnly loads do not).
- CUDA backend confirmed: `Using LlamaCpp Backend: cuda` (journal 10:45:47).
  Not Vulkan.

### 1.3 Verified from llama-server itself

- `GET /props`: `model_ftype: Q4_K - Medium`, `total_slots: 1`, `n_ctx: 4096`.
- `GET /slots`: `[{id:0, n_ctx:4096, speculative:true, is_processing:false}]`.
- llama.cpp build: `1.1.1-dev (build 13319, commit 6db3c5787)` — matches brief.
- CPU threads: `llama threadpool init, n_threads = 6` (journal). With 20
  logical CPUs this is the default heuristic, not tuned.
- KV cache: `kv_unified = 'false'`, single slot, `n_ctx_slot = 4096`.
- MTP draft context created against the target model (journal 11:39:28).

### 1.4 GPU memory layout (measured)

`nvidia-smi` is broken by the driver mismatch (see §4), but the matching
620.70.06 NVML lib extracted from the pacman cache works:

```
$ LD_PRELOAD=/tmp/nvlib/usr/lib/libnvidia-ml.so.620.70.06 nvidia-smi \
    --query-compute-apps=pid,used_memory --format=csv
pid, used_gpu_memory [MiB]
3489966, 6742        <- llama-server (Qwen4 TextOnly)
3210347, 62          <- baobab
3001923, 38          <- resources
2713201, 66          <- nautilus
2576461, 2           <- gnome-shell
```

Total VRAM used: **7049 MiB / 8188 MiB** (86%). llama-server alone holds
**6742 MiB**. GPU at 0% util, 51 °C, 4 W idle at time of measurement.

- **Whisper is NOT loaded** — no whisper/moonshine process is running. The
  726 MiB freed earlier by stopping VoxType is already gone; VRAM is occupied
  by the Qwen model + desktop apps.
- **llama-server RSS: ~19 GB RAM** (`VmRSS 19071108 kB`). The 33.8 GB model is
  therefore mostly in system RAM with a large part offloaded to VRAM
  (`--load-mode none`, `--fit` auto). Exact RAM/VRAM split is not exposed by
  any endpoint; the 6.7 GB VRAM vs 33.8 GB file implies most expert weights
  live in RAM (MoE A3B = 3B active params, so RAM-resident experts are fine
  for decode speed but cost memory bandwidth).

### 1.5 System RAM

`free -h`: 93 GiB total, 47 GiB used, 61 GiB buff/cache, 45 GiB available.
No swap. Plenty of headroom — RAM is not the bottleneck.

---

## 2. System prompts, tool definitions & request logging

### 2.1 Where the 18 tools + system prompt come from

- The **system prompt** ("The Lemon-Tools MCP server controls local models…")
  and the **tool definitions** are injected **client-side by the web/desktop
  app**, not by lemond. Source files (read-only inspection):
  - `/usr/share/lemonade-server/resources/web-app/startup-chat.bundle.js`
  - `/usr/share/lemonade-server/resources/web-app/mcp-runtime.058df8f0.chunk.js`
  - `/usr/share/lemonade-server/resources/web-app/view-settings.54aa1dd9.chunk.js`
- lemond itself exposes **6 MCP tools** over `POST /mcp`
  (`tools/list`): `lemonade_list_models`, `lemonade_chat`,
  `lemonade_transcribe_audio`, `lemonade_generate_image`, `lemonade_omni`,
  `lemonade_docs`. The GUI bundles these into the 18 function tools it sends.
- The TextOnly model still receives image/audio/3D tool definitions by default
  (confirmed in the captured request
  `request-2026-12-18.txt`: tools include image/audio/3D generation even
  though the model is text-only). This is pure waste for a text model.

### 2.2 Measured prompt overhead (from your earlier capture, reproducible)

| Configuration | Prompt tokens | Prefill |
|---|---:|---:|
| All 18 tools + system prompt | 3430 | 10.144 s |
| System prompt only | 261 | 1.347 s |
| User input + chat template only | 29 | 0.362 s |

→ Tool definitions ≈ **3169 tokens = 92.4 %** of the initial prompt.

### 2.3 Usage logging — available config keys (verified present)

The installed lemond binary **does** contain a local usage log. Confirmed via
`strings /usr/bin/lemond`:

- `telemetry.usage_log.enabled` (bool)
- `telemetry.usage_log.path` (string, directory)
- `telemetry.usage_log.content` — **must be `'none'` or `'full'`** (not a bool)
- Files are written as `usage-YYYY-MM-DD.jsonl` (regex
  `usage-(\d{4}-\d{2}-\d{2})\.jsonl`).
- Related: `telemetry.enabled`, `telemetry.captures` (enum: inputs/outputs/thinking),
  `telemetry.hide_inputs/hide_outputs/hide_thinking`.

Current state (`lemonade config`): `telemetry.enabled = false`, no usage_log
configured. **No usage log files exist yet** (nothing matched `*usage*` under
the Lemonade dirs).

To enable (writes prompt/response content locally — your call):
```
lemonade config set telemetry.usage_log.enabled=true \
  telemetry.usage_log.content=full telemetry.usage_log.path=/var/lib/lemonade/usage
```
(Exact path key acceptance should be re-checked against the *running* 2026.46.2
vs the on-disk 2026.50.10 — see §1.1.)

Note: `telemetry.usage_log.content` validation string says `'none' or 'full'`,
so `content=true` would be rejected; use `content=full`.

### 2.4 Reducing the default system prompt / tools

- The tool list is built by the GUI. There is **no config key** in lemond to
  shrink it; it is a client-side bundle. The realistic options:
  1. Use a **text-only agent client** (Claude Code / OpenCode) that sends its
     own minimal prompt instead of the Lemonade GUI's 18-tool bundle.
  2. In the GUI settings there is an "External MCP servers" section but it is
     **disabled/unavailable** in this build
     (`External MCP connections are temporarily unavailable…`,
     `External MCP servers are unavailable on this server.`). So you cannot
     currently prune/replace the built-in tool set from the GUI.

---

## 3. Prompt caching inside Lemonade

### 3.1 Backend caching works (measured live)

Direct test against `:8001` with two identical requests, `cache_prompt:true`:

```
run 1: prompt_n = 19,  prefill 429 ms   (cold)
run 2: prompt_n = 4,   prefill 124 ms   (15 of 19 tokens reused)
```

`GET /metrics` confirms counters: `prompt_tokens_total` and
`prompt_tokens_cached_total` both increment. llama-server was started **without**
`--no-cache-prompt`, and its help shows `--cache-prompt` is **enabled by
default**. So the backend caches automatically.

### 3.2 Lemonade does NOT drive the cache

- The web/desktop app **never sends `cache_prompt`** — `grep -rl cache_prompt`
  over all web-app chunks returns nothing.
- `cache_prompt` is **not a known Lemonade field** (no match in lemond
  strings); Lemonade ignores unknown fields silently.
- Lemonade does expose slot cache control (`save`/`restore`/`erase` on
  `/slots/{id}`) but that requires llama-server to be started with
  `--slot-save-path`, which it is not.

**Consequence:** within a single GUI conversation the llama.cpp server-side
cache is reused automatically (same slot, LRU). But a **new chat / new
conversation / changed tool set / thinking toggle** changes the prompt prefix,
which busts the cache and forces a full re-prefill. This is the main reason a
fresh GUI chat feels slow (~10 s) while a continued one feels fast.

### 3.3 Why Web GUI can feel faster than Desktop app

Both hit the same `:8001`. The difference is **cache warmth**, not transport:
- Web GUI in an already-open conversation → prefix cached → fast TTFT.
- Desktop app starting a new chat → new system prompt + tools prefix → cold
  prefill → slow first token.
- Also: "visible reasoning" (thinking) vs first visible answer token. With
  thinking on, the model emits `reasoning_content` before the answer; the
  first *answer* token arrives later than the first *any* token. Measure TTFT
  as first streamed chunk, not first answer token.

### 3.4 Context-window errors observed (evidence for §5.1)

Journal 10:46:12 (TextOnly @ 4096 ctx):
```
request (8828 tokens) exceeds the available context size (4096 tokens)
```
Two GUI requests were rejected outright because they exceeded 4096 tokens.
This is direct evidence the 4096 auto-tuned ctx is too small for real use.

---

## 4. NVIDIA driver mismatch (monitoring broken)

```
loaded kernel module:  620.70.06
userspace nvidia-smi:  620.85.02  -> "Failed to initialize NVML: Driver/library version mismatch"
booted kernel:         6.18.63-3-MANJARO
installed kernels:     6.12.122, 6.18.68, 6.6.46   (6.18.63 NOT installed!)
pacman.log 11:50:      upgraded linux618-nvidia-open 620.70.06 -> 620.85.02
```

The system was updated at 11:50 (nvidia 620.85.02 + kernel 6.18.68) but the
machine is still running the **old 6.18.63 kernel** (not in `/usr/lib/modules`)
with the **old 620.70.06 module**. Userspace is now 620.85.02 → NVML broken.

**Fix:** reboot into the installed 6.18.68 kernel (or reinstall matching
module). Until then, use the extracted-lib workaround for GPU monitoring:
```
LD_PRELOAD=/tmp/nvlib/usr/lib/libnvidia-ml.so.620.70.06 nvidia-smi ...
```
This does **not** affect inference (llama-server talks to the kernel module
directly via libcuda, which is still 620.70.06 and consistent). It only breaks
NVML-based tools (nvidia-smi, nvtop, Lemonade's GPU telemetry).

---

## 5. llama.cpp optimization candidates (all verified supported by this build)

All options below exist in `llama-server --help` for build 13319. None are in
Lemonade's reserved list, so they can be passed via
`recipe_options.llamacpp_args` on the TextOnly model. Reserved (cannot be
overridden): `--ctx-size --device --jinja --metrics --mmproj --model --port
--spec-draft-model` and aliases.

| Option | Current | Candidate | Expected effect |
|---|---|---|---|
| `--ctx-size` | 4096 (auto) | 16384 / 32768 | Removes 400 errors; needed for Claude Code. Costs KV RAM/VRAM. |
| `--flash-attn` | auto | `on` | Often faster prefill + lower KV memory on CUDA. A/B test. |
| `-ctk/-ctv` (KV quant) | f16 | `q8_0` | Halves KV memory → more ctx fits in VRAM. Small quality risk. |
| `-ncmoe N` / `-cmoe` | 0 (all on GPU) | tune | Qwen4-35B-A3B is MoE; keeping some expert layers in CPU frees VRAM for bigger ctx/KV. |
| `--moe-cache-mib` | default | raise | GPU cache for CPU-resident MoE experts. |
| `-t / -tb` | 6 | 8–12 | More threads for prompt processing (prefill is CPU+GPU bound). |
| `-b / -ub` | 2048/512 | raise `-b` | Larger batch → faster prefill if VRAM allows. |
| `--spec-draft-n-max` | 3 (default) | 4–6 | Longer MTP drafts; only helps if acceptance rate is good. |
| `--fit-target` | 1024 | lower (e.g. 512) | Smaller VRAM margin → more layers offloaded. Risk: OOM with GNOME. |
| `--slot-save-path` | unset | set | Enables `/slots` save/restore for cross-conversation cache. |

### 5.1 Context window for Claude Code — the key question

Claude Code sends a large system prompt + tool schemas + conversation. This
session's usage shows **cache_read ~1.5 M tokens cumulative**, i.e. the working
context is tens of thousands of tokens per turn. With `--ctx-size 4096` Claude
Code **cannot run** (requests >4096 are rejected — proven by the 8828-token
400 errors). 

- **4096 is not usable for agent work.** You need at least 16K, realistically
  32K–64K.
- KV cache cost scales linearly with ctx. At 4096 the model fits in 6.7 GB
  VRAM. Going to 32K–64K will push KV into RAM or force more CPU-MoE offload.
  With 93 GB RAM and 45 GB available, **RAM is not the constraint**; VRAM is.
- Recommendation: set ctx explicitly (not auto-tune) and pair with KV quant
  (`-ctk q8_0 -ctv q8_0`) and/or `-ncmoe` to keep it in VRAM. A/B benchmark
  16K vs 32K vs 64K.

### 5.2 MTP speculative decoding — measure before trusting

`GET /metrics` shows `spec_decode_num_draft_tokens_total = 0` and
`accepted = 0` for the current session — the MTP draft context was created but
no drafts have been counted yet (the session has been mostly idle / my probes
were 1–5 token responses). The brief's 30–34 tok/s gain may or may not be
attributable to MTP. **Action:** run a generation benchmark and read
`spec_decode_num_accepted_tokens_total / spec_decode_num_draft_tokens_total`
to get the real acceptance rate before tuning `--spec-draft-n-max`.

---

## 6. External MCP servers

- The GUI has an "External MCP servers" settings section, but in this build it
  is **unavailable**:
  - `External MCP servers are unavailable on this server.`
  - `External MCP connections are temporarily unavailable while the local GUI
    client is being introduced.`
  - `saveMcpServer/testMcpServer/removeMcpServer/connectMcpServer` all throw
    "temporarily unavailable".
- lemond's own MCP server (`POST /mcp`) is built-in and working (6 tools), but
  there is **no config to register arbitrary external MCP servers** in this
  version.
- A slim read-only Linux-diagnosis MCP server would therefore have to run as a
  **separate process pointed at by an agent client** (Claude Code's
  `mcpServers`), not through Lemonade. That is viable today via Claude Code
  config, independent of Lemonade.

---

## 7. Open questions / needs your decision

1. **Reboot for driver fix?** Needed to restore nvidia-smi/telemetry. Does not
   affect inference. Your call — I did not reboot.
2. **Restart lemond to pick up 2026.50.10?** The running server is 2026.46.2;
   disk is 2026.50.10. A restart changes behaviour/config surface. Not done.
3. **Enable usage logging?** Writes prompt/response content to disk locally.
   Privacy-relevant; your call.
4. **Raise ctx_size + KV quant + MoE offload?** Requires a model reload (you
   said no reloads without consent). I have not reloaded.
5. **Benchmarks:** I ran only tiny (≤19 token) cache probes and read-only
   queries. No large benchmarks, no reloads, per your constraint.

## 8. Reproduce / re-verify

```bash
# running server version
curl -s localhost:13305/metrics | grep lemonade_server_info
# actual llama-server args
tr '\0' ' ' < /proc/$(pgrep -f llama-server)/cmdline; echo
# model recipe options
curl -s localhost:13305/v1/models | python3 -m json.tool | grep -A4 recipe_options
# GPU memory (driver-mismatch workaround)
LD_PRELOAD=/tmp/nvlib/usr/lib/libnvidia-ml.so.620.70.06 nvidia-smi \
  --query-compute-apps=pid,used_memory --format=csv
# cache behaviour
curl -s localhost:8001/metrics | grep -E "prompt_tokens(_cached)?_total"
# reserved args / driver state
journalctl -u lemond | grep "Reserved arguments" | tail -1
cat /sys/module/nvidia/version; uname -r; ls /usr/lib/modules/
```