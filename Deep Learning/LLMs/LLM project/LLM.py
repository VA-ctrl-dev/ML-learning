import torch
import torch.nn as nn


class TinyTransformer(nn.Module):
    def __init__(self, vocab_size, context_length, embedding_dim=64, num_heads=4):
        super().__init__()
        self.context_length = context_length
        self.token_embedding = nn.Embedding(vocab_size, embedding_dim)
        self.position_embedding = nn.Embedding(context_length, embedding_dim)
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=embedding_dim,
            nhead=num_heads,
            dim_feedforward=embedding_dim * 4,
            batch_first=True
        )
        self.transformer = nn.TransformerEncoder(
            encoder_layer,
            num_layers=2
        )
        self.output = nn.Linear(embedding_dim, vocab_size)

    def forward(self, token_ids):
        batch_size, sequence_length = token_ids.shape
        positions = torch.arange(sequence_length, device=token_ids.device)
        positions = positions.unsqueeze(0).expand(batch_size, -1)

        mask = torch.triu(
            torch.ones(sequence_length, sequence_length, device=token_ids.device),
            diagonal=1
        ).bool()

        embeddings = (
            self.token_embedding(token_ids)
            + self.position_embedding(positions)
        )
        hidden = self.transformer(embeddings, mask=mask)
        return self.output(hidden)
