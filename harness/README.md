# Harness

- `engine_probe.py`: speed probe over `/v1/chat/completions`, the same client for every engine. Cold cells (short, 30k and 120k token prompts at 1, 2 and 4 sessions) and multi-turn conversations over 4 sessions. Sampled decoding with the model card's settings.
- `gpu_sampler.py`, `throttle_join.py`: a 1 Hz GPU log and the rule that drops a timed cell with thermal slowdown, a hot start or an adapter drop. `clean_reps.py` takes medians over the cells that passed, pooled over runs.
- `panel_extract.py`: cuts the fidelity panel out of llama-perplexity's BF16 reference files (`--kl-divergence-base`): the prefix tokens and the reference log-probabilities per position.
- `fidelity_panel.py`: scores a served engine on the panel. KL(reference || engine) over the reference's kept support, and top-1 agreement. Prompts are raw token ids and uncached.
- `flare_determinism.py`: the same positions three times in one server, with and without the prefix cache.

`../bench.sh` runs the probe and the panel against a variant.
