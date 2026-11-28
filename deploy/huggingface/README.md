# Hugging Face: piano gratuito per TrentAI

## Decisione attuale

Hugging Face può essere usato da subito come archivio del progetto e dei futuri artefatti del modello, ma **non va considerato un backend gratuito sempre attivo**.

Secondo la documentazione ufficiale consultata il 28 novembre 2026:

- I **Static Spaces** sono gratuiti e possono pubblicare file statici.
- I **Gradio Spaces** e **Docker Spaces** eseguono codice su compute. La creazione con CPU Basic richiede attualmente un piano PRO per gli account personali (o Team/Enterprise per le organizzazioni).
- L'eccezione ZeroGPU è limitata a specifici Gradio Spaces e non fornisce un server FastAPI generico sempre acceso. Ha requisiti e quote proprie.
- La CPU Basic è indicata come hardware senza tariffa oraria, ma questo non elimina il requisito del piano per creare uno Space compute.

Fonti ufficiali:
- https://huggingface.co/docs/hub/spaces-overview
- https://huggingface.co/docs/huggingface_hub/guides/manage-spaces
- https://huggingface.co/docs/hub/spaces-gpus

**Regola di progetto: nessun upgrade, abbonamento, GPU a pagamento o servizio con addebito automatico.** Non aggiungere una carta di pagamento. Se un passaggio mostra un prezzo o richiede un piano a pagamento, fermarsi.

## Cosa possiamo fare gratuitamente adesso

1. Tenere il codice sorgente su GitHub.
2. Preparare la pubblicazione futura di configurazione, tokenizer, codice del modello e checkpoint su un Hugging Face Model Repository.
3. Conservare separatamente i dataset revisionati in un Dataset Repository, rispettando licenze, consenso e provenienza.
4. Continuare a usare GitHub Pages per l'interfaccia statica.
5. Sviluppare e testare localmente l'API e il modello, senza dichiarare che siano pubblici o sempre disponibili.

Un Model Repository o un Dataset Repository **non esegue** il backend: ospita artefatti. Un Static Space pubblica contenuti statici e non esegue FastAPI.

## Stato reale del modello

La cartella `training/trentai_moe/` contiene un'architettura MoE originale, il codice PyTorch e una pipeline sperimentale. Non contiene un checkpoint pre-addestrato. La configurazione è un obiettivo architetturale, non una prova di training completato.

Prima di pubblicare un modello utilizzabile servono:
- tokenizer addestrato e verificato;
- corpus autorizzato, pulito e revisionato;
- training completato e checkpoint reali;
- test indipendenti e valutazione linguistica;
- documentazione di licenze, dati, parametri, limiti e risultati.

Non caricare pesi segnaposto e non presentare il modello non addestrato come un assistente funzionante.

## Layout previsto per una futura release

Una volta ottenuto un checkpoint reale, il Model Repository dovrà contenere almeno:

- `config.json`
- `configuration_trentai.py`
- `modeling_trentai.py`
- pesi reali in formato Safetensors (eventualmente suddivisi in shard)
- `tokenizer.json` e configurazione dei token
- `generation_config.json`
- una Model Card completa, aggiornata con dati e valutazioni reali

La pubblicazione dovrà essere fatta solo dopo aver verificato che il codice di caricamento sia compatibile con Transformers/Hugging Face e che il round-trip del checkpoint funzioni.

## Backend: criterio per scegliere la soluzione

Il backend FastAPI attuale dipende ancora da componenti Mistral. Non basta cambiare una variabile d'ambiente per trasformarlo in un server del modello TrentAI.

Prima di collegare la UI:
1. sostituire il client Mistral con un'interfaccia di inferenza indipendente;
2. implementare un adapter per il checkpoint TrentAI effettivamente disponibile;
3. mantenere RAG lessicale come fallback locale, senza richiedere embeddings esterni;
4. verificare CORS, persistenza e limiti di risorse;
5. eseguire test automatici e test di carico adeguati all'hardware disponibile.

Non abilitare i runner Python/JavaScript su un endpoint pubblico senza revisione di sicurezza, autenticazione e isolamento adeguati.

## Prossimo traguardo senza costi

Preparare e validare il caricamento del modello su Hugging Face quando esisteranno tokenizer e checkpoint reali. Nel frattempo il sito deve dichiarare chiaramente quando il backend non è configurato: niente risposte simulate e niente falsa indicazione che il modello sia già stato addestrato o distribuito.
