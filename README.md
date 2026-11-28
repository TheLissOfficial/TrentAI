# El Bepi Virtuale

Un chatbot AI che parla dialetto trentino: un assistente pratico per burocrazia, trasporti,
servizi e vita di tutti i giorni, costruito come Mistral App (FastAPI + TanStack Start) sopra
i modelli Mistral.

## Com'è fatto

- **`apps/api`** — il backend FastAPI:
  - `src/api/bepi/persona.py` — la persona di El Bepi: il prompt di sistema in dialetto
    trentino, con istruzioni, stile, etica e un piccolo glossario.
  - `src/api/routers/api/bepi/chat.py` — `POST /api/bepi/chat`: riceve la cronologia della
    conversazione (stateless, il client la rinvia tutta) e risponde chiamando la Mistral API
    con le credenziali del chiamante (`utils.mistral.caller_mistral_client`).
  - `src/api/bepi` — il package dei router; `packages/py/env/src/env/bepi.py` — le
    impostazioni (`BEPI_MODEL`, default `mistral-small-latest`, e `BEPI_TEMPERATURE`).
- **`apps/web`** — l'interfaccia chat: bolle di messaggi, campo per il proprio nome
  (la personalizzazione: El Bepi ti chiama per nome) e suggerimenti iniziali.

## In locale

```bash
bash tools/install.sh        # dipendenze (Bun + uv)
mistral dev --no-open        # gateway locale + API + web
```

Per le chiamate al modello serve una credenziale Mistral: `mistral login` nella shell che
avvia `mistral dev`, oppure `MISTRAL_API_KEY` in `.env`.

## Test

```bash
cd apps/api && ../../tools/uv.sh run --all-packages python -m pytest tests -q
cd apps/web && bun run test
```

## Deploy

```bash
mistral deploy               # dalla root del progetto, dopo un push pulito
```

## Nota sul "nuovo LLM"

El Bepi non è un modello addestrato da zero: è un'istanza personalizzata di un modello
Mistral (`BEPI_MODEL`), resa capace di parlare trentino da persona, istruzioni e glossario.
È l'approccio standard per un chatbot di dialetto: il fine-tuning su un corpus di dialetto
resta possibile in futuro (dataset di coppie italiano→trentino) ma non serve per partire.

## Modello addestrabile, senzà API

In `training/` c'è la pipeline per addestrare un modello locale sul dialetto, senza alcuna
chiamata API: un transformer carattere-per-carattere da zero (gira su CPU) e un fine-tuning
LoRA su modelli open-source. Vedi [training/README.md](training/README.md).

## Il chatbot sul web (GitHub Pages)

**https://thelissofficial.github.io/TrentAI** — il sito statico nella root (`index.html`,
`app.js`, `model.json`, `vocab.json`) serve El Bepi via GitHub Pages:

- il modello addestrato gira **interamente nel browser** (inferenza in JavaScript puro,
  pesi esportati da `training/export_js.py`);
- il **Vocabolario Trentino-Italiano del 1904** (è public domain) è in memoria come
  dizionario: quando gli scrivi, trova le parole trentine (o italiane) e le usa;
  per le domande sul lessico ("come se dis X?", "cossa vol dir X?") risponde
  direttamente dal dizionario;
- sota ogni respuesta gh'è 'l boton "✍ No 'l dis ben: insegnale tu": le correzioni
  restano nel browser e le puoi scaricare in JSONL da mettere in `training/data/`
  per ri-addestrare il modello.
