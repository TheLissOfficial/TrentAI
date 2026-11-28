# Adèstrar El Bepi senzà API

Tuto ché el core sul to computer: gnun'a chiamata a la Mistral API, gnun cost.

## Còsa te ghè ca

| File | Còsa l'è |
|---|---|
| `data/bepi_dialect.jsonl` | 108 conversazioni italiano → dialeto trentino (el corpus de partida; zontà n'altre!) |
| `data/vocabolario_1904.jsonl` | ~18.000 conversazioni fate dal Vocabolario Trentino-Italiano del 1904 (public domain) |
| `build_vocab_dataset.py` | Cria `vocabolario_1904.jsonl` da la trascrizion OCR del vocabolario |
| `train_scratch.py` | Adèstra 'n transformer caracter-par-caracter dal zèro: sol CPU el cor en pochi menuti |
| `train_lora.py` | Fine-tuning LoRA de 'n model open-source (Qwen, SmolLM, Llama...) co' Hugging Face |
| `chat_local.py` | Ciaolà co' el model adèstrà, da terminale |
| `export_js.py` | Esporta el checkpoint en `model.json`, quel che 'l core nt' el browser su GitHub Pages |

## 1. Model dal zèro (la via svelta)

```bash
python -m venv .venv && source .venv/bin/activate
pip install torch --index-url https://download.pytorch.org/whl/cpu
python training/train_scratch.py --steps 4000 --batch-size 16 \
  n_layer=3 n_head=3 n_embd=96 block_size=192
python training/chat_local.py
```

Senze `--data`, el training 'l dòpra **tuti** i file `data/*.jsonl`: el corpus de
conversazioni el vegn ripetù 4 volte (`--persona-repeat`) parché la persona del Bepi
la resta èlna anca col vocabolario en mez.

El model l'è picoło (~375k parametri): el na mpara el stil e le parole del dialeto,
mo par de le risposte sconece le gh'è 'n limi. L'è 'n model "adèstrabile" de ver:
pi te ghe dèti date, pi el devnta bòn.

## 1b. Farghe 'mparar dal to chat

Sul sit, sota cada respuesta del Bepi, gh'è 'l boton **"✝ No 'l dis ben: insegnale
tu"**: te scrivi la respuesta giosta e la resta salvà nt' el browser. Co' te ghè
abastanza, carca **"Scarga l'insegnamènt (JSONL)"**: te vegn fora `bepi_insegna.jsonl`.
Metlo nt' `training/data/`, ri-adèstra e pùbica:

```bash
mv ~/Downloads/bepi_insegna.jsonl training/data/
python training/train_scratch.py --steps 4000 --batch-size 16 \
  n_layer=3 n_head=3 n_embd=96 block_size=192
python training/export_js.py
git add -A && git commit -m "model: l'à 'mparà dal to chat" && git push
```

Dopo 'n menuto el sit l'è agiornà col model che 'l sa le robe che te ghè insegnà.

## 2. LoRA su model open (la via seria)

Par 'n model che 'l sa parlar de tuto e 'l mantien el dialeto, fai 'n fine-tuning
LoRA su 'n model open-source:

```bash
pip install -r training/requirements.txt
python training/train_lora.py --model Qwen/Qwen2.5-0.5B-Instruct --epochs 3
python training/chat_local.py --hf training/out/lora
```

Con na GPU co' 8 GB te te po' scelger model pi grani: `Qwen/Qwen2.5-1.5B-Instruct`,
`HuggingFaceTB/SmolLM2-1.7B-Instruct`, `meta-llama/Llama-3.2-1B-Instruct`.

## 3. Mètar el model nt'el chatbot

La persona (el prompt de sistema) l'è condivisa co' l'ap: `chat_local.py` la lerj da
`apps/api/src/api/bepi/persona.py`. Se te vò dòprar el to model locàl via server
OpenAI-compatible (ollama, llama.cpp):

```bash
# co' ollama, dapò la conversion GGUF:
python training/chat_local.py --hf training/out/lora --merge
# converti in GGUF co' llama.cpp e poi:
ollama create bepi -f Modelfile
```

Dapò te pòti puntar l'ap al to server locàl senzà API Mistral:

```
MISTRAL_BASE_URL=http://127.0.0.1:11434/v1
BEPI_MODEL=bepi
```

## Come smenzar ben

- Zonti conversazioni reału in `data/bepi_dialect.jsonl` (el formato l'è
  `{"messages": [{"role": "user", ...}, {"role": "assistant", ...}]}`).
- I adèstramenti i ghe l'à 'n semi fisso (42): i risulti i se repete.
- I checkpoint i resta in `checkpoints/` e `out/`, che i ghe l'à nt'.gitignore:
  no sta pùsarli su git.
