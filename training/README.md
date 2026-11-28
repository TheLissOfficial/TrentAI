# Adèstrar El Bepi: stato reale e prossimi passi

## Prima de tut: no confonder el dizionario col corpus de dialogo

El repository el contiene sorgenti con qualità diversa:

| Sorgente | Uso giusto | Limiti |
|---|---|---|
| `data/bepi_dialect.jsonl` | Piccolo corpus iniziale di conversazioni | Poche conversazioni; no basta par un assistente generale |
| `data/corpus/poesie_trentine_ottocento.md` | Esempi autentici de lingua, forme e costruzioni | Poesia, no dialogo quotidiano |
| `data/corpus/omaggio_giacomo_floriani_trascrizione.txt` | Testo trentino da studiar e revisionar | Va controllà la trascrizion e i diritti del testo |
| `data/corpus/vocabolario_...txt` | Fonte lessicale storica | OCR automatico: contiene errori |
| `training/data/vocabolario_1904.jsonl` | Esempi sintetici par consultar voci del dizionario | Generadi da frasi modello; **no i è conversazioni naturali** |

El file `vocabolario_1904.jsonl` l'è stà generà combinando voci OCR con frasi predefinite. El pol servir par esperimenti lessicali, ma ripeterlo nel training no insegna a conversar: el insegna soprattutto a ripeter quei stampi. Per questo el training scratch el lo esclude de default.

## Stato del modello

- `train_scratch.py`: piccolo Transformer carattere-per-carattere, utile par verifiche didattiche, no par un assistente moderno.
- `training/trentai_moe/config.json`: descrive un'architettura MoE più grande; **no significa che i pesi del modello esista o che el sia stà addestrà**.
- `training/trentai_moe/train.py`: trainer minimo da esperimenti, no una pipeline de pretraining distribuito.
- No gh'è, al momento, un checkpoint verificà de un modello trentino da 3 miliardi de parametri.

El progetto resta orientà a un modello proprio. No se deve spacciar un servizio esterno o un modello terzo come "el modello de El Bepi".

## Esperimento piccolo (no produzione)

Serve Python e PyTorch. El comando sotto allena el piccolo modello scratch usando el corpus conversazionale disponibile:

```bash
python -m venv .venv
source .venv/bin/activate
pip install torch
python training/train_scratch.py --steps 1000 --batch-size 8
```

El trainer el carica i file JSONL in `training/data/`, ma el salta `vocabolario_1904.jsonl` de default. Se te lo vol includer esplicitamente par un esperimento lessicale:

```bash
python training/train_scratch.py --include-generated-dictionary
```

No usar sto piccolo modello par valutar la qualità de un assistente: la dimension e la quantità de dati le è troppo limitade.

## Prima de un vero addestramento

1. Riveder l'OCR del vocabolario e conservar la fonte original.
2. Raccoglier dialoghi trentini scritti o corretti da parlanti competenti, con consenso e provenienza registrade.
3. Separar i dati per valle/varietà quando la provenienza la se cognosse; no mescolar forme diverse come se le fosse identiche.
4. Crear esempi de conversazion naturali: domande, spiegazioni, ragionamento, correzioni, richieste pratiche e risposte che ammette l'incertezza.
5. Deduplicar e divider i dati in training, validation e test prima de addestrar.
6. Valutar el modello con domande mai viste, revisade da parlanti trentini.
7. Solo dopo aver costruì un corpus adeguà, pianificar hardware, costi e una pipeline multi-GPU.

## Formato dei dialoghi

Ogni riga JSONL la deve contener un oggetto con `messages`:

```json
{"messages":[{"role":"user","content":"...?"},{"role":"assistant","content":"..."}]}
```

Aggiungi esempi autentici e verificadi in `training/data/bepi_dialect.jsonl`. No crear conversazioni artificiali a partire da ogni voce del dizionario e no presentar un OCR come testo già corretto.
