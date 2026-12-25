# minigpt-from-scratch

A tiny GPT-style transformer language model built **from scratch in pure
Python + NumPy** — no PyTorch, no TensorFlow, no autograd library. The
backpropagation engine, causal multi-head self-attention, layer norm, Adam
optimizer, character tokenizer and text generation are all implemented by
hand in this repo, and the model genuinely learns: on the built-in toy corpus
the training loss falls from **3.3156 to 0.1838** over 300 steps (measured
run below).

## Demo

```bash
pip install -e .
minigpt demo --steps 300
```

Actual output from a local run (seed 0, default config):

```text
Training a tiny GPT on the built-in corpus (NumPy only)...
step    0  loss 3.3156
step   50  loss 1.5015
step  100  loss 0.8253
step  150  loss 0.4473
step  200  loss 0.3096
step  250  loss 0.1884
step  299  loss 0.1838
parameters: 28,224
vocab size: 27 characters
loss: 3.3156 (step 0) -> 0.1838 (step 299)

generated (prompt='the cat'):
the cat. a small bird sang in the tree. the sun rose over the hill. we reaead a loond we we rote a sotk ang. the caat bok saw t
```

The generated text is imperfect — this is a 28k-parameter character model
trained for 300 steps on a few repeated sentences — but it has clearly
learned the corpus's words, spacing and sentence structure. The demo took
about 24 seconds on the machine it was measured on.

## Architecture

Default config: 2 transformer layers, 4 attention heads, embedding width 32,
context length (`block_size`) 32, character vocabulary built from the corpus
(27 characters for the built-in corpus → 28,224 parameters).

```mermaid
flowchart TD
    A["token ids (B, T)"] --> B["token embedding + position embedding"]
    B --> C["Transformer block x N"]
    subgraph Block["one pre-norm block"]
        C1["LayerNorm"] --> C2["causal multi-head self-attention"]
        C2 --> C3["+ residual"]
        C3 --> C4["LayerNorm"] --> C5["MLP: 32 -> 128 -> 32, GELU"]
        C5 --> C6["+ residual"]
    end
    C --> D["final LayerNorm"]
    D --> E["linear head -> logits (B, T, vocab)"]
    E --> F["cross-entropy loss (training)"]
    E --> G["temperature / top-k sampling (generation)"]
```

The same thing as ASCII, for terminals:

```text
ids (B,T)
  -> token embedding + position embedding
  -> [ LayerNorm -> causal multi-head attention -> +residual
       LayerNorm -> MLP (GELU)                  -> +residual ] x n_layer
  -> final LayerNorm
  -> linear head -> logits (B,T,vocab)
```

### What's implemented by hand

- **Autograd engine** (`autograd.py`) — a small reverse-mode `Tensor` over
  NumPy arrays: broadcasting add/mul, batched matmul, transpose, reshape,
  softmax, layer norm, GELU, embedding lookup and cross-entropy, each with
  its own backward pass. Gradients are verified against numerical
  (finite-difference) gradients in the tests.
- **Causal multi-head self-attention** (`model.py`) — separate Q/K/V/output
  projections, head splitting/merging, scaled dot-product scores, and an
  additive upper-triangular mask so a position can only attend to itself and
  earlier positions. A test proves changing a future token cannot change
  earlier logits.
- **Transformer blocks** — pre-norm layout with residual connections, layer
  norm with learnable gain/bias, and a 4x-wide GELU MLP.
- **Adam optimizer** (`optim.py`) — bias-corrected first/second moments,
  optional weight decay.
- **Character tokenizer** (`tokenizer.py`) — vocabulary is the sorted set of
  characters in the corpus.
- **Generation** (`train.py`) — autoregressive sampling with temperature and
  top-k filtering, context cropped to `block_size`.

## Usage

Install (only dependency is NumPy):

```bash
pip install -e .
```

Or run without installing, from the repo root:

```bash
PYTHONPATH=src python3 -m minigpt demo
```

### Train on your own text and generate from the checkpoint

```bash
minigpt train --input examples/tiny.txt --steps 500 --out checkpoint.npz
minigpt generate --checkpoint checkpoint.npz --prompt "the cat" \
    --max-new-tokens 120 --temperature 0.8 --top-k 10
```

Checkpoints are `.npz` files containing the weights plus the config and
vocabulary, so `generate` can rebuild the exact model.

### Useful flags

`demo`, `train` and `generate` share `--block-size`, `--n-layer`, `--n-head`,
`--n-embd` and `--seed`. `train` also takes `--batch-size` and `--lr`
(defaults: batch 16, Adam lr 3e-3). Run `minigpt <command> --help` for the
full list.

### Use it as a library

```python
from minigpt import BUILTIN_CORPUS, generate, train

model, tokenizer, losses = train(BUILTIN_CORPUS, steps=300, seed=0)
print(losses[0], "->", losses[-1])
print(generate(model, tokenizer, "the cat", max_new_tokens=80))
```

## Tests

```bash
python3 -m unittest discover -s tests -v
```

16 tests, all passing in 6.6s in the measured local run. They cover:

- finite-difference gradient checks for matmul/broadcasting, softmax, GELU,
  layer norm, embedding lookup, cross-entropy, transpose/reshape;
- tokenizer round-trips and unknown-character handling;
- forward-pass shapes, context-length limits, causal masking, gradient flow
  to *every* parameter, and checkpoint save/load round-trips;
- end-to-end training where the loss must actually decrease on the tiny
  corpus, plus generation length/prompt behaviour.

## Project layout

```text
src/minigpt/
  autograd.py    Tensor + backward passes (the engine everything sits on)
  model.py       GPT, transformer blocks, causal attention, checkpoints
  optim.py       Adam
  tokenizer.py   character-level tokenizer
  train.py       training loop, built-in corpus, sampling/generation
  cli.py         `minigpt demo|train|generate`
tests/           unittest suite (gradient checks included)
examples/        tiny.txt — a small corpus to train on
```

## Limitations

This is a learning project, not a production model: character-level tokens,
float64 arithmetic, no dropout, no learning-rate schedule, no KV cache during
generation, and everything runs on CPU through small NumPy operations. It is
meant to make every moving part of a GPT readable in a few hundred lines.

## License

MIT — see [LICENSE](LICENSE).
