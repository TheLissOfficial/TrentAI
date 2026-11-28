"""Adèstra El Bepi in dialetto trentino: 'n transformer caracter-par-caracter, dal zèro.

- Sol to computer: torch sol CPU o su GPU, corpus en JSONL en ``data/``.
- El model salvà el se dòpra co' ``chat_local.py``.
"""

from .train_scratch import main

if __name__ == "__main__":
    main()
