# El Bepi Virtuale

Assistente AI in dialetto trentino, costruito con FastAPI, TanStack Start e un modello Mistral configurabile. Il modello linguistico fornisce la capacità generale; la persona, il dizionario e il recupero dei documenti aggiungono il contesto trentino.

## Architettura

- **`apps/api`** — backend FastAPI.
  - `src/api/bepi/persona.py`: stile, lingua, precisione e comportamento dell'assistente.
  - `src/api/bepi/dictionary.py`: recupero lessicale dal vocabolario storico.
  - `src/api/bepi/retrieval.py`: RAG locale su file Markdown e testo.
  - `src/api/routers/api/bepi/chat.py`: endpoint `POST /api/bepi/chat`, cronologia stateless e contesto recuperato.
  - `src/api/routers/api/bepi/tools.py`: endpoint separati per eseguire snippet Python e JavaScript in container Docker effimeri.
- **`apps/web`** — interfaccia responsive: chat, nuova conversazione, copia risposta e visualizzazione dei blocchi di codice.
- **`training/`** — pipeline sperimentale per il modello carattere-per-carattere e fine-tuning LoRA.

## Capacità e limiti attuali

- Il ragionamento generale dipende dal modello configurato in `BEPI_MODEL`; il prompt richiede risposte verificate, passaggi spiegati e incertezza esplicita, senza esporre ragionamenti interni privati.
- Il RAG attuale è **lessicale**: seleziona paragrafi per sovrapposizione di termini. Non usa embeddings o un vector database. Aggiungi documenti revisionati in `apps/api/src/api/bepi/knowledge/`; sono supportati Markdown e testo semplice. Riavvia l'API dopo averli modificati.
- Gli endpoint Python/JavaScript sono **disabilitati per impostazione predefinita**. Non sono ancora invocati automaticamente dal modello durante una chat.
- Il runner richiede Docker installato sull'host API e immagini disponibili localmente. I container non hanno rete, mount host o privilegi Linux, hanno memoria/CPU/PID limitati e timeout.
- Non attivare i code tools su un server pubblico senza un reverse proxy autenticato e un token segreto robusto. Imposta `BEPI_CODE_TOOLS_ENABLED=true` e `BEPI_TOOLS_TOKEN` (almeno 32 caratteri casuali) solo in un ambiente controllato. Non mettere il token nel frontend.
- Il piccolo modello character-level in `training/` è sperimentale e non sostituisce un modello generale tipo Mistral, Claude o DeepSeek.

## In locale

```bash
bash tools/install.sh
mistral dev --no-open
```

Per le chiamate al modello serve una credenziale Mistral: `mistral login` nella shell che avvia `mistral dev`, oppure `MISTRAL_API_KEY` in `.env`.

## Test

```bash
cd apps/api && ../../tools/uv.sh run --all-packages python -m pytest tests -q
cd apps/web && bun run test
cd apps/web && bun run build
```

## Deploy

```bash
mistral deploy
```

## Knowledge base (RAG)

Consulta `apps/api/src/api/bepi/knowledge/README.md`. Inserisci solo documenti pertinenti, revisionati e con fonte/data. Le trascrizioni OCR non corrette possono far recuperare informazioni errate.

## Modello addestrabile

La pipeline in `training/` comprende un piccolo Transformer carattere-per-carattere e il fine-tuning LoRA di modelli open-source. Vedi [training/README.md](training/README.md). Il modello piccolo è utile per esperimenti sul dialetto, non per ottenere da solo le capacità di un assistente moderno.

## GitHub Pages

La pagina statica `https://thelissofficial.github.io/TrentAI` è un'esperienza separata dal client web TanStack e dall'API FastAPI. Non confondere il modello browser esportato con il modello Mistral usato dal backend.


## Nuove funzioni in sviluppo

- **Function calling**: il modello Mistral può scegliere autonomamente se richiamare Python o JavaScript. L'esecuzione resta limitata a due funzioni consentite, con container effimeri e limiti di risorse. Disabilitata per impostazione predefinita.
- **RAG semantico**: il retriever usa embeddings Mistral (mistral-embed), similarità coseno e cache SQLite; se il servizio embeddings non risponde, usa il retriever lessicale come ripiego.
- **Memoria conversazionale**: cronologia salvata in SQLite. Ogni conversazione riceve un identificativo e un token bearer casuale; il client conserva il token localmente. Non c'è ancora autenticazione con account o sincronizzazione tra dispositivi.
- **Storage di produzione**: configurare volumi persistenti e scrivibili con BEPI_VECTOR_DB_PATH e BEPI_CONVERSATIONS_DB_PATH. I percorsi predefiniti possono essere effimeri nei deploy.
- **CI**: il workflow GitHub Actions esegue test backend, test frontend e build frontend su pull request e push su main.

Prima di attivare i code tools su un'istanza pubblica, aggiungere autenticazione utente, rate limiting, monitoraggio dei consumi e verificare la configurazione Docker. I token di conversazione sono credenziali bearer: usare HTTPS e non condividerli.

CI checks are configured in the default branch and run on pull requests. Check the pull request's Actions checks for the current result before merging.
