import torch


@torch.inference_mode()
def generate(model, tokenizer, prompt, length=100, temperature=1.0, device="cpu"):
    model.eval()
    model = model.to(device)
    token_ids = torch.tensor(
        tokenizer.encode(prompt),
        dtype=torch.long,
        device=device
    ).unsqueeze(0)

    for _ in range(length):
        context = token_ids[:, -model.context_length:]
        logits = model(context)[0, -1]
        logits = logits / temperature
        probabilities = torch.softmax(logits, dim=-1)
        next_token = torch.multinomial(probabilities, num_samples=1)
        token_ids = torch.cat((token_ids, next_token.view(1, 1)), dim=1)

    return tokenizer.decode(token_ids[0].tolist())
