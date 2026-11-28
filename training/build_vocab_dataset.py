"""Cria conversazioni de adèstramnto dal Vocabolario Trentino-Italiano (1904).

El lessico l'è public domain (A. grassi e a. signorine de Trento, revision del prof.
Vittore Ricci, Trento 1904). 'St script 'l lerj la trascrizion OCR del vocabolario
('na pagina par riga, co' i cap «--- Page N ---») e 'l tira fora le copie
parola trentina → traduzion italiana, trasformande en conversazioni
italiano → dialeto par el model.

    python training/build_vocab_dataset.py --transcript OCR/transcript.md --out training/data/vocabolario_1904.jsonl
"""

import argparse
import json
import random
import re
from pathlib import Path

ENTRY_RE = re.compile(
    r"^(\*?[A-Za-zÀ-ɏ'’]+(?: [A-Za-zÀ-ɏ'’]+)?(?: \([^)]{1,25}\))?)\s-\s(.+)$"
)

TEMPLATES = [
    ("Come se dis '{it}' en dialeto trentin?", "Se dis '{tr}'."),
    ("Come si dice {it} in trentino?", "En trentin se dis {tr}."),
    ("Come si dice {it} in dialetto?", "I dis {tr}, cussì a Trento."),
    ("Che vuol dire {tr}?", "{tr} 'l vol dir {it}, en italian."),
    ("Cosa significa {tr}?", "'L vol dir {it}."),
    ("Dimmi come si dice {it} in dialetto trentino", "{tr}! Echela la parola."),
    ("Traduci {it} in trentino", "{tr}."),
    ("In dialetto come si dice {it}?", "{tr}."),
    ("Sai come si dice {it} in dialetto?", "Sé! Se dis {tr}."),
    ("Che significa la parola trentina {tr}?", "La vol dir {it}."),
]

FLOURISHES = [" Psér, roba fàcil!", " Cussì i dis i veji.", " Gnènt de mej!"]


def skip_line(line: str) -> bool:
    stripped = line.strip()
    return (
        not stripped
        or stripped.startswith("--- Page")
        or stripped.isdigit()
        or (len(stripped) == 1 and stripped.isalpha())
        or stripped.startswith("APPENDICE")
        or stripped.startswith("VOCABOLARIO")
    )


def merge_hyphens(lines: list[str]) -> list[str]:
    merged = []
    for line in lines:
        if merged and merged[-1].endswith("-") and line[:1].islower():
            merged[-1] = merged[-1][:-1] + line
        else:
            merged.append(line)
    return merged


def extract_entries(lines: list[str]) -> list[tuple[str, str]]:
    entries = []
    current = None
    for line in lines:
        match = ENTRY_RE.match(line.strip())
        if match:
            if current:
                entries.append(current)
            current = (match.group(1).lstrip("*"), match.group(2))
        elif current:
            current = (current[0], current[1] + " " + line.strip())
    if current:
        entries.append(current)
    return entries


def primary_translation(gloss: str) -> str:
    cut = re.split(r"[;,.:(]| V\. | V |\s+donde\s+", gloss, maxsplit=1)[0]
    translation = re.sub(r"\s+", " ", cut).strip(" .;:,")
    translation = translation.replace("’", "'")
    if translation.startswith(("V.", "vedi")) or "V." in translation[:12]:
        return ""
    if not re.search(r"[A-Za-zÀ-ɏ]{2}", translation) or not 2 <= len(translation) <= 50:
        return ""
    return translation


def collect_pairs(entries: list[tuple[str, str]]) -> list[tuple[str, str]]:
    pairs = []
    seen: dict[str, set[str]] = {}
    for headword, gloss in entries:
        translation = primary_translation(gloss)
        if not translation or headword.lower() in ("v", "nar"):
            continue
        if len(headword) < 2 or len(headword) > 25:
            continue
        known = seen.setdefault(headword.lower(), set())
        if translation.lower() in known or len(known) >= 2:
            continue
        known.add(translation.lower())
        pairs.append((headword, translation))
    return pairs


def write_vocab(pairs: list[tuple[str, str]], out: Path) -> None:
    """La busca trentino ↔ italiano par el browser (vocab.json)."""
    entries = [
        {"t": headword, "i": re.sub(r"\s+(?:etc|ecc)\.?$", "", translation).strip()}
        for headword, translation in pairs
        if headword.lower() != translation.lower() and translation
    ]
    out.write_text(json.dumps(entries, ensure_ascii=False, separators=(",", ":")), encoding="utf-8")
    print(f"vocabolario par el browser: {len(entries):,} parole ({out.stat().st_size / 1e6:.1f} MB)")


def build_conversations(pairs: list[tuple[str, str]], seed: int) -> list[dict]:
    rng = random.Random(seed)
    conversations = []
    for index, (headword, translation) in enumerate(pairs):
        if headword.lower() == translation.lower():
            conversations.append(
                {
                    "messages": [
                        {"role": "user", "content": f"Che 'l vol dir '{headword}' en dialeto?"},
                        {"role": "assistant", "content": f"'{headword}' l'è istès anca en dialeto: 'l vol dir '{translation}'."},
                    ]
                }
            )
            continue
        prompt, response = TEMPLATES[index % len(TEMPLATES)]
        user = prompt.format(it=translation, tr=headword)
        bepi = response.format(it=translation, tr=headword)
        if rng.random() < 0.12:
            bepi += rng.choice(FLOURISHES)
        conversations.append(
            {
                "messages": [
                    {"role": "user", "content": user},
                    {"role": "assistant", "content": bepi},
                ]
            }
        )
        if rng.random() < 0.25:
            conversations.append(
                {
                    "messages": [
                        {"role": "user", "content": f"Se dis '{headword}': cossa 'l vol dir?"},
                        {"role": "assistant", "content": f"'{headword}' en dialeto 'l vol dir '{translation}'."},
                    ]
                }
            )
    return conversations


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--transcript", type=Path, required=True)
    parser.add_argument("--out", type=Path, default=Path(__file__).parent / "data" / "vocabolario_1904.jsonl")
    parser.add_argument("--vocab", type=Path, default=Path(__file__).parent.parent / "vocab.json")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    text = args.transcript.read_text(encoding="utf-8")
    start = text.find("àncora - àncora")
    if start == -1:
        raise SystemExit("no' cata 'l inizio del lessico ('àncora - àncora') nt' la trascrizion")
    lines = [line for line in text[start:].splitlines() if not skip_line(line)]
    entries = extract_entries(merge_hyphens(lines))
    pairs = collect_pairs(entries)
    write_vocab(pairs, args.vocab)
    conversations = build_conversations(pairs, args.seed)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w", encoding="utf-8") as stream:
        for conversation in conversations:
            stream.write(json.dumps(conversation, ensure_ascii=False) + "\n")

    chars = sum(len(json.dumps(c, ensure_ascii=False)) for c in conversations)
    print(f"voci lete: {len(entries):,} · copie valide: {len(pairs):,} · conversazioni: {len(conversations):,} ({chars:,} caratteri)")
    print(f"scrit en {args.out}")


if __name__ == "__main__":
    main()
