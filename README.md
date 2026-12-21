# local-ai-linux

Performance tuning and benchmarking of local LLMs on Linux: a 35B MoE model (`Qwen4-35B-A3B`, UD-IQ4_XS)
on a laptop GPU with 8 GB VRAM plus system-RAM offload. Lemonade/llama-server vs. the Strata engine, same
hardware, same prompts. Result: Strata reaches 60-65 t/s (Lemonade: 32-47 t/s).

## Quick start

```bash
bench/bench.sh --machine <your-slug> --label clean --extras
```

Needs a running Strata engine and `curl`, `jq`, `python3`. Read the [benchmark guide](docs/benchmark-guide.md)
first: the benchmark driver must not use the engine under test.

**Using an AI agent (Claude Code etc.)?** Point it at [`docs/agent-quickstart.md`](docs/agent-quickstart.md): it knows what to run and which files to create.

## Where to look

- [`results/`](results/README.md): measured numbers per machine, add yours here
- [`bench/`](bench/README.md): the benchmark script
- [`docs/benchmark-guide.md`](docs/benchmark-guide.md): how to get clean, comparable numbers
- [`history/lemonade/`](history/lemonade/performance-findings.md): the full tuning story (baseline, KV-cache quantization, Strata)

References: [Strata](https://github.com/Niko1221/Strata) · [strata-qwen4-8gb-vram setup guide](https://github.com/desku24/strata-qwen4-8gb-vram)
