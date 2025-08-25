# generate.py
import torch
from model import TinyRNN

# Load model
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
checkpoint = torch.load("yoda_rnn.pth", map_location=device)
char2idx = checkpoint['char2idx']
idx2char = checkpoint['idx2char']
vocab_size = len(char2idx)

model = TinyRNN(vocab_size).to(device)
model.load_state_dict(checkpoint['model_state_dict'])
model.eval()

def generate_text(prompt, length=300, temperature=1.0, top_k=3):
    prompt = f"prompt: {prompt.lower()} → "
    input_seq = torch.tensor([[char2idx[c] for c in prompt if c in char2idx]], dtype=torch.long).to(device)
    output = prompt
    hidden = None
    with torch.no_grad():
        for _ in range(length):
            out, hidden = model(input_seq, hidden)
            last_logits = out[:, -1, :] / temperature
            probs = torch.nn.functional.softmax(last_logits, dim=-1)

            if top_k > 0:
                top_probs, top_idx = torch.topk(probs, k=top_k)
                top_probs = top_probs.squeeze()
                top_idx = top_idx.squeeze()
                next_char = top_idx[torch.multinomial(top_probs, 1).item()].item()
            else:
                next_char = torch.multinomial(probs.squeeze(), 1).item()

            output += idx2char[next_char]
            
            if output.strip().endswith("\nprompt:"):
                break

            input_seq = torch.tensor([[next_char]], dtype=torch.long).to(device)
    return output
