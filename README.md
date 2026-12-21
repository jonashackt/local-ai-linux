# local-ai-linux

Performance tuning and benchmarking of local LLMs on Linux: a 35B MoE model (`Qwen4-35B-A3B`, UD-IQ4_XS)
on a laptop GPU with 8 GB VRAM plus system-RAM offload. Lemonade/llama-server vs. the Strata engine, same
hardware, same prompts. Result: Strata reaches 60-65 t/s (Lemonade: 32-47 t/s).

## Quick start

Without an AI agent, you only need a terminal:

1. Install [Strata](https://github.com/Niko1221/Strata), load the model `qwen4-35b-a3b-ud-iq4_xs` and check that it answers on `http://127.0.0.1:47831`.
2. Install `curl`, `jq` and `python3` (`awk` is usually there).
3. Close all other Strata chats and anything else that uses the engine (an AI agent on the local model counts too).
4. Run the suite, about 2.5 minutes with `--extras`:
   ```bash
   bench/bench.sh --machine <your-slug> --label strata-clean --extras
   ```
   `<your-slug>` names your machine, e.g. `rtx4060-laptop-linux`. If the script can't find the engine log, set `STRATA_LOG=<path>` (see [`bench/README.md`](bench/README.md)); without it you only get wall-clock numbers.
5. Look at `results/<your-slug>/<date>-strata-clean/`: `wall.tsv` (client-side) and `server.tsv` (engine-side) should be within a few t/s of each other.
6. Add your machine: copy [`results/_template/machine.md`](results/_template/machine.md) to `results/<your-slug>/machine.md`, fill it in, and add a row to [`results/README.md`](results/README.md).

More background in the [benchmark guide](docs/benchmark-guide.md).

**Using an AI agent (Claude Code etc.)?** Point it at [`docs/agent-quickstart.md`](docs/agent-quickstart.md): it knows what to run and which files to create. It must run on a cloud model, not on the local engine.

## Where to look

- [`results/`](results/README.md): measured numbers per machine, add yours here
- [`bench/`](bench/README.md): the benchmark script
- [`docs/benchmark-guide.md`](docs/benchmark-guide.md): how to get clean, comparable numbers
- [`docs/engines.md`](docs/engines.md): access to Strata and Lemonade (Claude Code settings, ports) and how to unload/load each
- [`history/lemonade/`](history/lemonade/performance-findings.md): the full tuning story (baseline, KV-cache quantization, Strata)

References: [Strata](https://github.com/Niko1221/Strata) · [strata-qwen4-8gb-vram setup guide](https://github.com/desku24/strata-qwen4-8gb-vram)
