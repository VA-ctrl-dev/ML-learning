class CharacterTokenizer:
    """A minimal character-level tokenizer for educational projects."""

    def __init__(self, text):
        self.characters = sorted(set(text))
        self.vocab_size = len(self.characters)
        self.char_to_id = {char: index for index, char in enumerate(self.characters)}
        self.id_to_char = {index: char for char, index in self.char_to_id.items()}

    def encode(self, text):
        return [self.char_to_id[char] for char in text]

    def decode(self, token_ids):
        return "".join(self.id_to_char[int(token_id)] for token_id in token_ids)
