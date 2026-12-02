import torch
import argparse
from model import GPTLanguageModel

# Command-line arguments
parser = argparse.ArgumentParser()

parser.add_argument(
    "--checkpoint",
    type=str,
    default="mini_gpt_base.pt"
)

parser.add_argument(
    "--max_new_tokens",
    type=int,
    default=2000
)

parser.add_argument(
    "--prompt",
    type=str,
    default=""
)

args = parser.parse_args()

# Device selection
if torch.cuda.is_available():
    device = "cuda"
elif torch.backends.mps.is_available():
    device = "mps"
else:
    device = "cpu"

print("Device:", device)

# Load dataset to reconstruct vocabulary
with open("input.txt", "r", encoding="utf-8") as f:
    text = f.read()

chars = sorted(list(set(text)))
vocab_size = len(chars)

# Character-level tokenizer
stoi = {ch: i for i, ch in enumerate(chars)}
itos = {i: ch for i, ch in enumerate(chars)}

encode = lambda s: [stoi[c] for c in s]
decode = lambda l: ''.join([itos[i] for i in l])

# Initialize model
model = GPTLanguageModel(vocab_size).to(device)

# Load trained checkpoint
model.load_state_dict(
    torch.load(args.checkpoint, map_location=device)
)

# Set evaluation mode
model.eval()

# Create initial context
if args.prompt:
    context = torch.tensor(
        [encode(args.prompt)],
        dtype=torch.long,
        device=device
    )
else:
    context = torch.zeros(
        (1, 1),
        dtype=torch.long,
        device=device
    )

# Generate text
with torch.no_grad():
    generated = model.generate(
        context,
        max_new_tokens=args.max_new_tokens
    )

print(decode(generated[0].tolist()))