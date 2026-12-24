"""
An introductory recurrent neural network example.

The model learns to predict the next value in a sine sequence by reading a
short window of previous values.
"""

import torch
import torch.nn as nn
import torch.optim as optim


torch.manual_seed(42)
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# Create 80 sequential sine samples and turn them into 16-value windows.
series = torch.sin(torch.linspace(0, 20, 800, device=device)).unsqueeze(-1)
window_size = 16
X = torch.stack([series[i:i + window_size] for i in range(len(series) - window_size)])
y = torch.stack([series[i + window_size] for i in range(len(series) - window_size)])

split = int(len(X) * 0.8)
X_train, X_eval = X[:split], X[split:]
y_train, y_eval = y[:split], y[split:]


class SineRNN(nn.Module):
    def __init__(self, input_size=1, hidden_size=32, num_layers=1):
        super().__init__()
        self.rnn = nn.RNN(input_size, hidden_size, num_layers, batch_first=True)
        self.output = nn.Linear(hidden_size, 1)

    def forward(self, x):
        sequence_output, _ = self.rnn(x)
        return self.output(sequence_output[:, -1])


model = SineRNN().to(device)
loss_fn = nn.MSELoss()
optimizer = optim.Adam(model.parameters(), lr=1e-3)

for epoch in range(100):
    model.train()
    optimizer.zero_grad()
    predictions = model(X_train)
    loss = loss_fn(predictions, y_train)
    loss.backward()
    optimizer.step()

    if epoch % 20 == 0:
        model.eval()
        with torch.inference_mode():
            eval_loss = loss_fn(model(X_eval), y_eval)
        print(f"Epoch {epoch:3d} | train loss: {loss.item():.6f} | eval loss: {eval_loss.item():.6f}")
