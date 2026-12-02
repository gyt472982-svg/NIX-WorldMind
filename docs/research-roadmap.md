# Research Roadmap

This roadmap makes the project's progression explicit. Each phase should produce artifacts that can be inspected, tested, and reproduced.

## Phase 0 — Foundations

- Establish terminology and research standards.
- Implement tested information-theory primitives.
- Record assumptions, units, and mathematical definitions.

**Exit criteria:** package installs cleanly; tests pass; APIs are documented.

## Phase 1 — Information and representation

Research questions:
- How should a system represent uncertainty?
- What is gained or lost through compression?
- How can information flow between modules be measured?

Candidate work:
- Discrete and continuous entropy estimators.
- Mutual information estimators with controlled synthetic data.
- Compression and prediction baselines.

## Phase 2 — Learning and adaptation

Research questions:
- How do different learning rules respond to noisy feedback?
- How should generalization be measured?

Candidate work:
- Simple supervised learning baselines.
- Tabular reinforcement-learning environments.
- Ablations and reproducible evaluation.

## Phase 3 — Cognitive building blocks

Prototype modules for memory, attention, planning, and reasoning. Each module must have a narrow specification, baseline, and evaluation protocol.

## Phase 4 — Integration

Connect modules through explicit interfaces. Compare integrated behavior against isolated baselines and simpler alternatives.

## Phase 5 — Research reports

Publish experiment configurations, results, negative findings, limitations, and replication instructions.

## Rules for adding a research module

1. State a falsifiable question or a clearly scoped engineering objective.
2. Define inputs, outputs, assumptions, and evaluation metrics.
3. Include a baseline and automated tests where practical.
4. Make randomness controllable with explicit seeds.
5. Report limitations; do not overstate what results demonstrate.
