"""El chat de El Bepi: una domanda, 'na risposta in dialetto trentino.

Stateless: el chiamante el manda tuta la conversazion, e la ciama la Mistral API
col so propri credential.
"""

from fastapi import params

# El segment de URL l'è el nom del package: chat.py l'è `/api/bepi/chat`.

dependencies: tuple[params.Depends, ...] = ()
