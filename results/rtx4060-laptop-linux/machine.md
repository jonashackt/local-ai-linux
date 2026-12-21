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
  - `2026-12-21-contended`: driver session used the same engine, wall-clock numbers are distorted. Kept for reference only.
  - `2026-12-21-clean`: driver on cloud Sonnet. Standard suite (`wall.tsv`, `server.txt`) and extras (`wall-extras.tsv`, `server-extras.txt`, `gpu-extras.txt`).
