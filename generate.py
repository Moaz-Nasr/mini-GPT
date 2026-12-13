"""Generate text from the saved model without training.

Usage:
    python generate.py                       # interactive: type a prompt, get text
    python generate.py --prompt "ROMEO:"     # one-shot
    python generate.py --length 1000         # longer output
"""
import argparse
import torch

# importing v3 only loads the model definition and hyperparameters;
# training is skipped because it sits under `if __name__ == '__main__'`
from v3 import GPTLanguageModel, CHECKPOINT, device

ckpt = torch.load(CHECKPOINT, map_location=device, weights_only=True)
chars = ckpt['chars']
stoi = {ch: i for i, ch in enumerate(chars)}
itos = {i: ch for i, ch in enumerate(chars)}

model = GPTLanguageModel().to(device)
model.load_state_dict(ckpt['model'])
model.eval()
print(f"loaded model from step {ckpt['step']} (val loss {ckpt['val_loss']:.4f}) on {device}")


@torch.no_grad()
def generate(prompt='', length=500):
    # drop characters the model never saw during training
    ids = [stoi[c] for c in prompt if c in stoi] or [0]
    idx = torch.tensor([ids], dtype=torch.long, device=device)
    out = model.generate(idx, max_new_tokens=length)[0].tolist()
    return ''.join(itos[i] for i in out)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--prompt', default=None, help='text to start from')
    parser.add_argument('--length', type=int, default=500, help='characters to generate')
    args = parser.parse_args()

    if args.prompt is not None:
        print(generate(args.prompt, args.length))
    else:
        print("type a prompt and press Enter (empty = start from scratch, Ctrl+C to quit)")
        while True:
            try:
                prompt = input('\n> ')
            except (KeyboardInterrupt, EOFError):
                break
            print(generate(prompt, args.length))
