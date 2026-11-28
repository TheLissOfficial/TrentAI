# Mini GPT in puro NumPy

Un piccolo transformer (decoder-only, stile GPT) scritto **solo con NumPy**: niente API,
niente PyTorch, niente rete. Backpropagation scritta a mano, ottimizzatore AdamW,
tokenizzazione a livello di carattere. Serve per capire e sperimentare; per modelli più
capaci usa `../train_scratch.py` (PyTorch) o `../train_lora.py`.

```bash
python training/numpy_gpt/mini_llm.py gradcheck      # verifica la backprop (gradienti numerici)
python training/numpy_gpt/mini_llm.py train --data training/numpy_gpt/sample_corpus_it.txt \
    --steps 1500 --out training/numpy_gpt/modello.npz
python training/numpy_gpt/mini_llm.py generate --model training/numpy_gpt/modello.npz \
    --prompt "Il nonno " --n 300 --temp 0.7
```

- `--resume modello.npz` continua un addestramento.
- Più grande: `--layers 4 --dim 128 --block 128` (in NumPy il costo cresce in fretta).
- `sample_corpus_it.txt` è solo una prova (3 KB): il modello ci fa overfitting. Per risultati
  sensati servono almeno centinaia di KB di testo.
- I file `*.npz` (pesi) non vanno su git.
