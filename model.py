# model.py
import torch
import torch.nn as nn

class TinyRNN(nn.Module):
    def __init__(self, vocab_size, embed_dim=64, hidden_dim=128):
        super(TinyRNN, self).__init__()
        self.embed = nn.Embedding(vocab_size, embed_dim)
        self.lstm = nn.LSTM(embed_dim, hidden_dim, num_layers=2, batch_first=True)
        self.fc = nn.Linear(hidden_dim, vocab_size)

    def forward(self, x, hidden=None):
        x = self.embed(x)
        if hidden is None:
            h0 = torch.zeros(2, x.size(0), self.lstm.hidden_size).to(x.device)
            c0 = torch.zeros(2, x.size(0), self.lstm.hidden_size).to(x.device)
            hidden = (h0, c0)
        out, hidden = self.lstm(x, hidden)
        logits = self.fc(out)
        return logits, hidden
