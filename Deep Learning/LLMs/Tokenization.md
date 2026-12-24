# Tokenization

Tokenization converts text into small pieces called **tokens**. A token can
represent a character, a word, or a subword such as a common prefix or suffix.
Modern language models normally use subword tokenizers because they balance
vocabulary size with the ability to represent rare words.

## Example

```text
"learning is fun"
```

A character tokenizer might produce:

```text
["l", "e", "a", "r", "n", "i", "n", "g", " ", "i", "s", " ", "f", "u", "n"]
```

The companion project in `LLM project/` uses character-level tokenization to
keep the implementation small and easy to understand.
