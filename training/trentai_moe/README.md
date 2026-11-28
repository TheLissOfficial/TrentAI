# TrentAI-3B-MoE

Original, train-from-scratch decoder-only language model for the TrentAI project.

This implementation is a research foundation, not a pretrained model. No pretrained
weights are bundled. Training from random initialization requires a substantial
multi-GPU setup and a large, licensed, quality-controlled corpus.

## Initial architecture

- Decoder-only Transformer with RoPE, RMSNorm, SwiGLU and grouped-query attention.
- Sparse Mixture-of-Experts feed-forward blocks.
- 24 decoder layers, hidden size 2,048, 16 query heads and 4 KV heads.
- 5 experts per MoE layer; top-2 routing.
- Expert intermediate size 3,456.
- 32,768-token vocabulary; tied input/output embeddings.
- 4,096-token initial context window.

The configuration targets approximately 2.87B total parameters (implementation-dependent).
Only two of five experts are selected per token. This is an architectural target, not a
claim that the model already has trained capability.

## Repository files

- `config.json`: canonical architecture configuration.
- `modeling_trentai.py`: PyTorch model implementation.
- `tokenizer/train_tokenizer.py`: train a new BPE tokenizer from approved text files.
- `train.py`: small, transparent causal-LM training loop for JSONL text data.
- `data/README.md`: dataset format, licensing and safety guidance.

## Environment

Python 3.11+ and a recent PyTorch build are required. Install the dependencies:

```bash
pip install -r training/trentai_moe/requirements.txt
```

For GPU training, install the PyTorch build matching the CUDA version on the machine.
The initial configuration is not intended for a single consumer GPU. Use distributed
training, activation checkpointing, mixed precision and optimizer sharding before any
serious run. The included trainer is a correctness-oriented starter, not a production
distributed trainer.

## Train the tokenizer

Put plain-text corpus files in a directory you control, then run:

```bash
python training/trentai_moe/tokenizer/train_tokenizer.py \
  --input-dir /path/to/approved-text --output-dir training/trentai_moe/tokenizer/out
```

Review the corpus licenses and remove personal, confidential, unsafe or low-quality data
before training. The tokenizer output is a project artifact and must be versioned
separately from model weights.

## Train the model

Prepare JSONL files where each line has a `text` field:

```json
{"text":"An original training passage in the target language."}
```

Then:

```bash
python training/trentai_moe/train.py \
  --config training/trentai_moe/config.json \
  --tokenizer training/trentai_moe/tokenizer/out/tokenizer.json \
  --data /path/to/train.jsonl \
  --output training/trentai_moe/checkpoints
```

This starter trainer is intended for smoke tests and small experiments. It does not make
a 3B run feasible by itself. Before a real pretraining run, add distributed data loading,
FSDP/DeepSpeed, checkpoint resume, validation/perplexity tracking, gradient clipping,
learning-rate scheduling, experiment tracking and robust data deduplication.

## Hugging Face-style layout

A trained release should contain at least:

- `config.json`
- `configuration_trentai.py`
- `modeling_trentai.py`
- `model.safetensors.index.json` and sharded `.safetensors` weights
- `tokenizer.json`, `tokenizer_config.json`, `special_tokens_map.json`
- `generation_config.json`
- `README.md` with license, provenance, training details and limitations

Do not create placeholder weight files. Export real tensors only after training.


## Pubblicazione su Hugging Face

Per i limiti del piano gratuito, lo stato del backend e la procedura di pubblicazione degli artefatti, consulta [`deploy/huggingface/README.md`](../../deploy/huggingface/README.md). Non pubblicare checkpoint segnaposto: al momento non esistono pesi pre-addestrati.
