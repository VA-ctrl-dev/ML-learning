# Small LLM Architecture

The example in `LLM project/` implements a small decoder-only transformer:

```text
input token ids
       |
token embeddings + position embeddings
       |
masked multi-head self-attention
       |
feed-forward network
       |
normalization and residual connections
       |
linear output projection
       |
next-token probabilities
```

The decoder mask prevents a token from attending to tokens that appear later
in the sequence. Training uses cross-entropy loss between the predicted next
token and the actual next token.
