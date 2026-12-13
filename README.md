# mini GPT

A small character-level GPT (decoder-only transformer) trained on Tiny Shakespeare, written in PyTorch.

- 10.8M parameters: 6 layers, 6 attention heads, 384-dim embeddings, 256-character context
- Trained for 5000 steps; best validation loss **1.486** at step 3000

## Files

| File | What it is |
|---|---|
| `v3.py` | Model definition and training script. Saves the checkpoint with the lowest validation loss to `best_model.pt`. |
| `generate.py` | Loads `best_model.pt` and generates text, no training needed. |
| `v2.py` | Earlier version of the model. |
| `input.txt` | Training data: Tiny Shakespeare (~1.1 MB). |
| `gpt-dev.ipynb` | Development notebook. |

## Usage

Requires Python and PyTorch (a CUDA GPU is used if available, otherwise the CPU).

```bash
pip install torch

# 1. train once (about 10-40 minutes on a laptop GPU); writes best_model.pt
python v3.py

# 2. generate text whenever you want
python generate.py                        # interactive: type a prompt, get text
python generate.py --prompt "ROMEO:"      # one-shot
python generate.py --length 1000          # longer output
```

The trained weights are not included in this repository; step 1 recreates them.

## Sample output

```
ROMEO:
All that did swear to lay be made enmity.

GLOUCESTER:
My lord of France is unquited. What that are you now?

BUCKINGHAM:
No, now shall I speak, that now I can live.
```
