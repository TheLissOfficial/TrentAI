# Knowledge base for El Bepi

Put curated `.md` and `.txt` documents in this directory (subfolders are supported).
The API retrieves relevant paragraphs and adds them to the chat context.

Guidelines:
- Prefer authoritative, dated documents; include source URLs and update dates in the document.
- Do not put secrets, private personal data, or copyrighted material without permission here.
- Review OCR before adding it: OCR errors are retrieved as if they were facts.
- This first implementation uses lexical retrieval, not embeddings or a vector database.
- Restart the API after changing files so the retrieval cache is refreshed.
