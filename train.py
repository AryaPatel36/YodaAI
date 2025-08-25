# train.py
import torch
import torch.nn as nn
import torch.optim as optim
import time
import matplotlib.pyplot as plt
from torch.utils.data import DataLoader, TensorDataset
from model import TinyRNN

# Select device
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# Load cleaned and encoded dataset
with open("yoda_free_text_90k.txt", "r", encoding="utf-8") as f:
    lines = [line.encode("utf-8").decode("utf-8").strip().lower() for line in f if line.strip()]
    text = "\n".join(lines)

# Tokenize
chars = sorted(set(text))
char2idx = {ch: i for i, ch in enumerate(chars)}
idx2char = {i: ch for ch, i in char2idx.items()}
encoded = [char2idx[c] for c in text if c in char2idx]

# Create sequences
seq_len = 100
inputs, targets = [], []
for i in range(len(encoded) - seq_len):
    inputs.append(encoded[i:i+seq_len])
    targets.append(encoded[i+1:i+seq_len+1])

X = torch.tensor(inputs)
y = torch.tensor(targets)

# Create DataLoader
batch_size = 64
dataset = TensorDataset(X, y)
dataloader = DataLoader(dataset, batch_size=batch_size, shuffle=True)

# Initialize model
vocab_size = len(chars)
model = TinyRNN(vocab_size).to(device)
criterion = nn.CrossEntropyLoss()
optimizer = optim.Adam(model.parameters(), lr=0.0007)

# Train with early stopping
epochs = 100
patience = 5
best_loss = float('inf')
bad_epochs = 0
losses = []

for epoch in range(epochs):
    start_time = time.time()
    model.train()
    print("Training on:", next(model.parameters()).device)
    total_loss = 0
    for xb, yb in dataloader:
        xb, yb = xb.to(device), yb.to(device)
        optimizer.zero_grad()
        out, _ = model(xb)
        loss = criterion(out.view(-1, vocab_size), yb.view(-1))
        loss.backward()
        optimizer.step()
        total_loss += loss.item()

    avg_loss = total_loss / len(dataloader)
    losses.append(avg_loss)
    epoch_time = time.time() - start_time
    print(f"Epoch {epoch+1}/{epochs}, Loss: {avg_loss:.4f}, Time: {epoch_time:.2f}s")

    # Early stopping logic
    if avg_loss < best_loss:
        best_loss = avg_loss
        bad_epochs = 0
        torch.save({
            'model_state_dict': model.state_dict(),
            'char2idx': char2idx,
            'idx2char': idx2char
        }, "yoda_rnn_best.pth")
    else:
        bad_epochs += 1
        if bad_epochs >= patience:
            print("Early stopping triggered!")
            break

# Plot loss curve
plt.plot(losses)
plt.title("Training Loss Curve")
plt.xlabel("Epoch")
plt.ylabel("Loss")
plt.grid(True)
plt.show()

# Save final model and mappings
torch.save({
    'model_state_dict': model.state_dict(),
    'char2idx': char2idx,
    'idx2char': idx2char
}, "yoda_rnn.pth")
