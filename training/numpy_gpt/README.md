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

## Addestrarlo sul dialetto trentino

`train` legge anche i `.jsonl` di conversazioni (trasformati in blocchi `Utente: ... / Bepi: ...`)
e salva solo il checkpoint con la validation migliore. `ask` fa una domanda al modello:

```bash
python training/numpy_gpt/mini_llm.py train --data training/data/bepi_dialect.jsonl \
    --layers 3 --dim 96 --heads 4 --block 128 --steps 800 --out training/numpy_gpt/bepi.npz
python training/numpy_gpt/mini_llm.py ask "Come rinnovo la carta d'identità a Trento?" \
    --model training/numpy_gpt/bepi.npz
```

Limiti onesti: con ~27 mila caratteri (108 conversazioni) un modello a caratteri da zero
impara il *suono* del dialetto e qualche frase memorizzata, ma non risponde in modo affidabile
e inventa i fatti. Per un bot utile servono molti più dati oppure il fine-tuning LoRA di un
modello pre-addestrato (`../train_lora.py`).
