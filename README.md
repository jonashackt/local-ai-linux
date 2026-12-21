# local-ai-linux

Performance tuning and benchmarking of local LLMs on Linux — running a 35B MoE model
(`Qwen4-35B-A3B`, UD-IQ4_XS) on a laptop GPU with 8 GB VRAM plus system-RAM offload.
Compares the Lemonade/llama-server stack against the Strata engine on identical
hardware and prompts.

- [`performance-findings.md`](performance-findings.md) — full tuning history and measured results (baseline → KV-cache quantization → Strata)
- [`strata-benchmark-handoff.md`](strata-benchmark-handoff.md) — self-contained brief for running clean Strata benchmarks without driver contention
- [`bench-strata.sh`](bench-strata.sh) — benchmark suite (6 prompts, wall-clock measured)

References: [Strata](https://github.com/Niko1221/Strata) · [strata-qwen4-8gb-vram setup guide](https://github.com/desku24/strata-qwen4-8gb-vram)