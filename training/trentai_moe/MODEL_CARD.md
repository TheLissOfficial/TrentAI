# TrentAI-3B-MoE

TrentAI-3B-MoE is an original decoder-only sparse Mixture-of-Experts language-model
project developed in the TrentAI repository.

## Status

**Architecture and training scaffold only. No pretrained weights are published yet.**
The configuration targets approximately 2.87 billion total parameters, with five experts
per MoE layer and top-2 expert routing. Actual parameter counts should be measured from
the instantiated model before a training run.

## Intended language and use

The project aims to support general language tasks and high-quality Trentino-language
conversation. Dialect coverage requires a carefully licensed corpus and review by
competent speakers from different Trentino areas. A historical dictionary is a lexical
reference, not a sufficient language-model training corpus.

## Training and data

No training run is claimed. Training data, licenses, preprocessing, compute, optimizer,
schedule, evaluation results and model limitations must be documented here before
publishing trained weights.

## Safety and limitations

Untrained checkpoints produce unmeaningful output. Do not use this model for high-stakes
medical, legal, financial or safety decisions. Evaluate factuality, dialect quality,
bias, privacy leakage and robustness before deployment.
