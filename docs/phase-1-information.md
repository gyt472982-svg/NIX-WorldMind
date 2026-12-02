# Phase 1 — Information and Representation

## Goal
Build measurable tools for describing uncertainty and statistical dependencies in discrete systems before introducing more complex learning or cognitive architectures.

## Implemented primitives
- **Surprisal:** information content of one event, `-log_b p(x)`.
- **Shannon entropy:** expected surprisal, `H(X) = -Σ p(x) log_b p(x)`.
- **Cross-entropy:** expected coding cost under a predictive distribution.
- **KL divergence:** relative entropy `D_KL(P || Q)`; it is asymmetric.
- **Mutual information:** dependence between discrete variables, `I(X;Y) = Σ p(x,y) log_b(p(x,y)/(p(x)p(y)))`.

The default logarithm base is 2, so values are expressed in bits.

## Validation experiments
Tests cover known cases: a fair binary variable has one bit of entropy; a uniform four-outcome variable has two bits; independent fair binary variables have zero mutual information; identical fair binary variables have one bit; and a positive target probability paired with zero predicted probability yields infinite KL divergence.

## Next experiment
Model a binary symmetric communication channel. Vary the bit-flip probability and measure mutual information between sent and received bits.

## Limitations
These functions operate on supplied discrete probability distributions. They do not estimate probabilities from raw data, establish causality, or explain biological cognition.
