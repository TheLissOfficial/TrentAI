# Training run artifacts

This folder documents the continued character-level training run.

- `TRAINING_REPORT.md`: metrics and limitations.
- `model.json`: browser-export weights, distributed in the accompanying ZIP artifact.
- `model.pt`: PyTorch checkpoint, distributed in the accompanying ZIP artifact.

Run: 1,000 total steps (800-step starting checkpoint plus 200 continuation steps).
Architecture: 3-layer, 3-head, 96-dimensional character-level causal Transformer.
Parameters: 379,041.
Corpus: 1,563,181 characters from the user's automatic OCR transcription of the Trentino dictionary.
Estimated train loss: 2.1208.
Estimated validation loss: 2.1960.

Important: the OCR transcription is unproofread. These metrics measure next-character prediction only and do not establish conversational quality or dialect correctness. The model is experimental and not a general-purpose assistant.
