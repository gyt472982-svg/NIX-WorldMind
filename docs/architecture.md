# Architecture

## Design principles

- **Modular:** research areas live in separate packages.
- **Testable:** public behavior has automated tests.
- **Reproducible:** experiments document configuration and random seeds.
- **Dependency-light:** core mathematical utilities use the Python standard library.
- **Evidence-led:** implementations are separated from hypotheses and interpretations.

## Initial package

`worldmind.information` contains discrete probability metrics:

- `entropy(p)`: Shannon entropy.
- `cross_entropy(p, q)`: cross-entropy between target and predicted distributions.
- `kl_divergence(p, q)`: relative entropy from target distribution to prediction.

All functions expect finite, non-negative probabilities summing to one. Zero-probability events are supported. Logarithm base defaults to 2, so outputs are in bits.

## Planned module boundaries

- `information`: uncertainty and information measures.
- `experiments`: reproducible experiment runners and shared configuration.
- Future `memory`, `attention`, `learning`, and `planning` modules should be introduced only with concrete specifications and evaluation tasks.
