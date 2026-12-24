"""
As we will move forward, we will start making neural networks and training them. 

Neural networks are the technology behind the modern Image classification and Text generating AI. 

We will use the torch.nn module of PyTorch to design our neural network.

In this file, we are going to design a Feed Forward Neural Network(FFN) and train it on a dataset. 
"""

import torch
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F
from sklearn.model_selection import train_test_split
"""
We train AI model on GPUs as GPUs execute floating-point operations in parrallel very fast. 
We will write a device diagnostic code to determine if any GPU is connected to our computer or not
"""
device = torch.device("cuda" if torch.cuda.is_available() else "cpu") 

torch.manual_seed(42) 
torch.cuda.manual_seed(42) 

X = torch.rand((18829, 1), dtype=torch.float32, device=device)
Y = (X * 2.6378) + 63.88

X_train, X_eval, Y_train, Y_eval = train_test_split(X, Y, test_size=0.2,random_state=42) 

# We will define a FFN class which will be the subclass of nn.Module.

class FeedForward(nn.Module):
    def __init__(self, input_dim, hidden_dim, output_dim):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim), 
            nn.ReLU(), 
            nn.Linear(hidden_dim, output_dim) 
        ) 

    def forward(self, x:torch.Tensor) -> torch.Tensor:
        return self.net(x)

model = FeedForward(input_dim=1, hidden_dim=10, output_dim=1).to(device)

# Training: Defining loss type, optimizer, training and eval loop.

loss_fn = nn.MSELoss()
optimizer = optim.Adam(model.parameters(),lr=1e-2)
epochs = 20

for epoch in range(epochs):
    model.train() 

    optimizer.zero_grad() 
    
    y_pred = model(X_train) 
   
    loss = loss_fn(y_pred, Y_train)

    loss.backward() 
    optimizer.step()

    with torch.inference_mode():
        model.eval() 
       
        y_pred_eval = model(X_eval) 

        eval_loss = loss_fn(y_pred_eval, Y_eval) 

    print(f"Train loss: {loss} | Eval loss: {eval_loss}") 