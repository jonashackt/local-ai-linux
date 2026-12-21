# Machine: rtx4060-laptop-linux

| | |
|---|---|
| Host | ThinkPad P1 Gen 6 |
| GPU / VRAM | NVIDIA GeForce RTX 4060 Laptop, 8188 MiB |
| System RAM | 93 GiB |
| OS / kernel | Manjaro, Linux 6.18 |
| GPU driver | 620.85.02 |
| Strata version | 0.2.36 (AppImage) |
| Engine | `strata-q4-lite` 0.1.84, CUDA 13 |
| Model / quant | `qwen4-35b-a3b-ud-iq4_xs` (Unsloth UD-IQ4_XS) |
| Engine launch args | `--prefill 4096 --kv int8 --spec 2 --max-context 131072 --kv-resident 16384 --vram-reserve-mib 512 --conversation-cache-mib 15360 --expert-cache auto` |
| Engine log path | `~/.local/share/strata/install/strata-qwen4-35b-a3b-ud-iq4_xs.log` |

## Notes

- 35B MoE on 8 GB VRAM: experts are offloaded to system RAM, the expert cache hit rate (81-85 %) matters.
- Runs:
  - `2026-12-21-strata-contended`: Strata, driver session used the same engine, wall-clock numbers are distorted. Kept for reference only.
  - `2026-12-21-strata-clean`: Strata, driver on cloud Sonnet. Standard suite (`wall.tsv`, `server.txt`) and extras (`wall-extras.tsv`, `server-extras.txt`, `gpu-extras.txt`).
  - `2026-12-21-lemonade-clean`: Lemonade's llama-server (launch args below), driver on cloud, standard suite plus extras in one run. Wall-clock only, no engine log in a parsable format. Single run.

### Lemonade launch args (as set in the Lemonade app)

Model `Qwen4-35B-A3B-UD-IQ4_XS-TextOnly`, `llama-server` CUDA backend, port 8001:

```
--ctx-size 65536 --jinja --metrics --spec-type draft-mtp --parallel 1 --load-mode none
--no-mmproj-offload --fit-target 256 -ctk q8_0 -ctv q8_0
```

Seen in the process list: the app's argument field contained `--parallel 1--spec-type --parallel 1` (a duplicated, glued
fragment). llama-server started anyway. Not investigated whether it changes behavior, so treat the args above as
the intended ones. An earlier test run loaded the multimodal variant (`--mmproj` set, not TextOnly) and was discarded.
