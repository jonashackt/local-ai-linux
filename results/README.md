# Results

One folder per machine, one subfolder per run. Add yours with `bench/bench.sh --machine <slug>` and a
`machine.md` (copy from [`_template/machine.md`](_template/machine.md)).

| Machine | Engine / model | Generation t/s | Prompt t/s (cold 6k) | Run |
|---------|----------------|----------------|----------------------|-----|
| [rtx4060-laptop-linux](rtx4060-laptop-linux/machine.md) | Strata 0.2.36, UD-IQ4_XS | 60-65 (server-side) | ~2060 | [2026-12-21-strata-clean](rtx4060-laptop-linux/2026-12-21-strata-clean/) |
| [rtx4060-laptop-linux](rtx4060-laptop-linux/machine.md) | Lemonade/llama-server, UD-IQ4_XS TextOnly | 28-47 (wall-clock); 5x800 sustained: 29 first run, then 15-17 | not measured, 6k prompt took 13.7 s wall | [2026-12-21-lemonade-clean](rtx4060-laptop-linux/2026-12-21-lemonade-clean/) |

The Lemonade row has wall-clock numbers only: `bench.sh` has no server-side log for llama-server. Wall-clock and
server-side are close on a clean run, so the rows are comparable for the 250-800 token prompts. How to switch
engines: [`docs/engines.md`](../docs/engines.md).

## Comparing machines

- Same model file (UD-IQ4_XS), same prompts, same suite. Record engine args and memory architecture in `machine.md`.
- Compare the **server-side** numbers (`server.tsv`). Wall-clock for the cold-prompt rows is dominated by prefill.
- Only clean runs count: the benchmark driver must not use the engine under test
  ([`docs/benchmark-guide.md`](../docs/benchmark-guide.md)).
