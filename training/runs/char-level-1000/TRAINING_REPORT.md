# TrentAI — addestramento continuato

- Architettura: Transformer causale character-level (GPT-style)
- Parametri: 379,041
- Passi totali: 1.000 (800 checkpoint iniziale + 200 aggiuntivi)
- Hardware: CPU
- Corpus: 1,563,181 caratteri
- Vocabolario caratteri: 129
- Loss train (stima su 10 batch): 2.1208
- Loss validation (stima su 10 batch): 2.1960
- Sorgente: trascrizione automatica del Vocabolario Trentino caricata dall'utente.
- Limite: OCR non revisionato; il modello apprende sequenze di caratteri, non il significato o una conversazione affidabile. I valori di loss sono indicativi e non confrontabili perfettamente con la precedente esecuzione se lo split non coincide.

I pesi completi sono distribuiti nel pacchetto ZIP allegato alla conversazione. Il file model.json esportato per il browser e il checkpoint model.pt sono inclusi nel pacchetto.
