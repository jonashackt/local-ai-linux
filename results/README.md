# Results

One folder per machine, one subfolder per run. Add yours with `bench/bench.sh --machine <slug>` and a
`machine.md` (copy from [`_template/machine.md`](_template/machine.md)).

| Machine | Engine / model | Generation t/s (server-side) | Prompt t/s (cold 6k) | Run |
|---------|----------------|------------------------------|----------------------|-----|
| [rtx4060-laptop-linux](rtx4060-laptop-linux/machine.md) | Strata 0.2.36, UD-IQ4_XS | 60-65 | ~2060 | [2026-12-21-clean](rtx4060-laptop-linux/2026-12-21-clean/) |

## Comparing machines

- Same model file (UD-IQ4_XS), same prompts, same suite. Record engine args and memory architecture in `machine.md`.
- Compare the **server-side** numbers (`server.tsv`). Wall-clock for the cold-prompt rows is dominated by prefill.
- Only clean runs count: the benchmark driver must not use the engine under test
  ([`docs/benchmark-guide.md`](../docs/benchmark-guide.md)).
