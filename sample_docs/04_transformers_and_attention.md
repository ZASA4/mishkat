---
title: "Transformers and the Attention Mechanism"
course: "CS-401 · Machine Learning"
lecturer: "Dr. N. Farouk"
language: en
---

# Transformers and the Attention Mechanism

*Lecture 4 — why attention replaced recurrence*

## Scaled dot-product attention

Attention maps a query and a set of key-value pairs to a weighted sum of the values. Scaled dot-product attention computes the softmax of Q times K transpose divided by the square root of d_k, and multiplies the result by V. The division by the square root of d_k is not cosmetic: without it the dot products grow with dimension, the softmax saturates, and the gradient vanishes.

Self-attention is the case where queries, keys and values all come from the same sequence, so every position can attend to every other position in a single operation. The path length between any two tokens is therefore constant, whereas a recurrent network needs a number of steps proportional to their distance.

## Multi-head attention

Instead of one attention function over d_model dimensions, the transformer runs h attention heads in parallel over d_model divided by h dimensions each, then concatenates and projects the results. The base model uses h = 8 heads with d_model = 512, giving 64 dimensions per head. Different heads learn different relations — syntactic dependency, coreference, positional offset — which a single averaged head would blur together.

## Positional encoding

Attention is permutation-equivariant, so without positional information a transformer cannot tell one word order from another. The original model adds fixed sinusoidal encodings, using sine for even dimensions and cosine for odd ones with geometrically increasing wavelengths, which lets the model attend by relative offset and extrapolate beyond training lengths. Learned absolute embeddings and rotary position embeddings are the common modern alternatives.

## The full architecture

The architecture introduced in 'Attention Is All You Need' in 2017 has an encoder and a decoder of six identical layers each. Every layer contains a multi-head attention sublayer and a position-wise feedforward network of inner dimension 2048, each wrapped in a residual connection followed by layer normalisation. The decoder adds a masked self-attention sublayer so that a position can never attend to a later one.

The dominant cost is the attention matrix itself, which is quadratic in the sequence length: O(n squared times d) time and O(n squared) memory. That quadratic term is the reason context windows were historically short, and the target of every efficient-attention variant since, from sparse and linear attention to FlashAttention's IO-aware exact computation.

- Encoder and decoder: 6 layers each.
- d_model = 512, feedforward inner dimension = 2048, h = 8 heads.
- Attention cost: O(n²·d) time, O(n²) memory.
- Residual connection plus layer normalisation around every sublayer.
