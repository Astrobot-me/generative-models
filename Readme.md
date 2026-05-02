# MiniLLM — Character-level Language Model

A small transformer trained on TinyStories dataset from scratch.

## Architecture
- RMSNorm, RoPE, Grouped Query Attention (GQA), SwiGLU
- 4 transformer blocks, d_model=256, 8Q/2KV heads
- ~1.75M parameters
## Training
- Dataset: roneneldan/TinyStories (~20M chars)
- Steps: 3000, final loss: ~1.02
- Hardware: Google Colab T4 GPU
## Usage
```python
import torch, json
# Load vocab and config
char_to_idx = json.load(open("vocab.json"))
idx_to_char = {int(v): k for k, v in char_to_idx.items()}
config      = json.load(open("config.json"))
def encode(s): return [char_to_idx[c] for c in s if c in char_to_idx]
def decode(ids): return "".join([idx_to_char[i] for i in ids])
# Load model
model = MiniLLM(**config)
model.load_state_dict(torch.load("model.pt", map_location="cpu"))
model.eval()
```
