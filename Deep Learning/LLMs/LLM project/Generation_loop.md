# Text Generation

To generate text, the model:

1. Encodes the prompt as token IDs.
2. Predicts a probability distribution for the next token.
3. Selects a token using greedy decoding or sampling.
4. Appends the token and repeats until the requested length is reached.

Greedy decoding is deterministic and always chooses the highest-probability
token. Sampling adds variety but is more sensitive to the temperature setting.
