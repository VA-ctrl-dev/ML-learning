import torch


def create_training_sequences(token_ids, context_length):
    """Return input and next-token target sequences."""
    inputs = []
    targets = []

    for index in range(len(token_ids) - context_length):
        inputs.append(token_ids[index:index + context_length])
        targets.append(token_ids[index + 1:index + context_length + 1])

    return (
        torch.tensor(inputs, dtype=torch.long),
        torch.tensor(targets, dtype=torch.long)
    )
