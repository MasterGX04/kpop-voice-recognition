"""
Connect sentences written by Gemini from the learner's OWN vocabulary (the words they have not marked known), so the real-sentence quiz can
use the words they are actually trying to learn and not only Tatoeba's.

Gemini supplies only a Japanese sentence and its English. Everything else is worked out locally by core/connect_mining.py, the same
code that vets the Tatoeba sentences: the sentence must contain exactly ONE of the requested clause links with a real clause on each
side, no Latin letters, a sane length. A sentence the tagger cannot confirm is dropped, so a Gemini slip in the structure never reaches
a question. (Whether a sentence is natural can't be checked locally: each one is credited as AI-written.)

Accepted sentences are appended to data/connect_sentences/gemini_sentences.json; core/connect_corpus.py reads that file beside the
Tatoeba bank.
"""

import json
import os
import random

from core import connect_mining, gemini_client

_PATH = os.path.join(os.path.dirname(__file__), "..", "data", "connect_sentences", "gemini_sentences.json")
MAX_STORED = 600

# Each link with what it means, so Gemini writes the right relation (and the English shows it: the quiz needs that cue).
LINK_HINTS = {
    "から": "から = because / so (reason clause, then から)",
    "ので": "ので = because / so (softer, polite)",
    "けど": "けど = but",
    "が": "が = but (written / formal)",
    "のに": "のに = even though (disappointment or complaint)",
    "し": "し = and what's more (lists two reasons or points)",
    "たら": "たら = if / when",
    "ば": "ば = if (the え-sound + ば)",
    "ながら": "ながら = while doing (same person, two actions)",
    "ても": "ても = even if / even though",
}

SCHEMA = {
    "type": "object",
    "properties": {
        "sentences": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "link": {"type": "string", "description": "The connector used, exactly as listed."},
                    "ja": {"type": "string", "description": "One Japanese sentence using that connector once."},
                    "en": {"type": "string", "description": "Natural English translation that makes the relation explicit."},
                    "word": {"type": "string", "description": "Which of the given vocabulary words the sentence uses."},
                },
                "required": ["link", "ja", "en"],
            },
        },
    },
    "required": ["sentences"],
}


def buildPrompt(words: list, links: list, per: int) -> str:
    vocab = "\n".join(f"- {w['lemma']}: {w['gloss']}" for w in words)
    hints = "\n".join(f"- {LINK_HINTS[link]}" for link in links)
    return (
        "You write example sentences for a Japanese learner (about JLPT N4-N3) practising how Japanese links two ideas.\n\n"
        f"Write {per} sentences for EACH connector below ({per * len(links)} in total).\n"
        f"Connectors:\n{hints}\n\n"
        f"Vocabulary the learner is studying (use one of these in each sentence where it fits naturally, never force it):\n{vocab}\n\n"
        "Rules for every sentence:\n"
        "- Everyday spoken Japanese, 10-28 characters, ONE sentence, ending with 。 or ？ - no quotation marks, no names of people.\n"
        "- Exactly one connector from the list, between two real clauses. Do not use any other clause-linking word "
        "(no second から / けど / ので / のに / し / たら / ば / ながら / ても, no て-form chains of reasons).\n"
        "- The clause before the connector must be a complete plain-form clause (plain past, plain negative, 〜い-adjective, "
        "〜だ), not a noun phrase. Natural, not textbook-stiff. Write kanji normally, with no furigana or romaji.\n"
        "- The English must be a natural translation that makes the relation explicit with a word such as because, so, but, "
        "although, even if, while, if, when, and.\n"
        "- Different topics and different sentence shapes; do not repeat a sentence.\n"
        "Return JSON only."
    )


def _load() -> list:
    try:
        with open(_PATH, "r", encoding="utf-8") as f:
            rows = json.load(f)
        return rows if isinstance(rows, list) else []
    except (OSError, ValueError):
        return []


def storedCount() -> int:
    return len(_load())


def pickWords(vocab: list, n: int = 10, rng=None) -> list:
    """[{lemma, gloss}] for up to `n` words to write about: words the learner has NOT marked known, not suspended, with a meaning."""
    rng = rng or random.Random()
    usable = []
    for card in vocab:
        meaning = card.get("meaning") or {}
        gloss = meaning.get("gloss") if meaning.get("status") == "found" else None
        if card.get("known") or card.get("suspended") or not gloss or not card.get("lemma"):
            continue
        usable.append({"lemma": card["lemma"], "gloss": "; ".join(gloss[:2])})
    rng.shuffle(usable)
    return usable[:n]


def generate(vocab: list, links: list = None, per: int = 2, client=None, model: str = None, rng=None, tagger=None) -> dict:
    """Ask Gemini for sentences, keep the ones the tagger confirms, store them. Returns {added, rejected, total, byLink, links}.
    `vocab` is the card list from vocab_store_ja.listAllVocab(). Raises gemini_client.GeminiError with a user-showable message.
    `client` / `tagger` are injectable so the tests never touch the network."""
    rng = rng or random.Random()
    words = pickWords(vocab, 10, rng)
    if not words:
        raise gemini_client.GeminiError("No words to write about: every word in your vocabulary is marked known, suspended, or has no meaning yet.")
    links = links or rng.sample(sorted(LINK_HINTS), 5)
    links = [link for link in links if link in LINK_HINTS]
    model = model or gemini_client.modelName()
    if client is None:
        apiKey = gemini_client.loadApiKey()
        if not apiKey:
            raise gemini_client.GeminiError("No Gemini API key. Put GEMINI_API_KEY=... in a .env file in the project root.")
        client = gemini_client._makeClient(apiKey)
    try:
        raw = gemini_client._generate(client, model, buildPrompt(words, links, per), schema=SCHEMA, temperature=0.8)
    except gemini_client.GeminiError:
        raise
    except Exception as exc:
        raise gemini_client._friendly(exc, model) from exc
    try:
        items = json.loads(raw)["sentences"]
    except (TypeError, ValueError, KeyError) as exc:
        raise gemini_client.GeminiError("Gemini returned an answer in an unexpected format. Try again.") from exc

    if tagger is None:
        import fugashi
        tagger = fugashi.Tagger()
    stored = _load()
    seen = {row["ja"] for row in stored}
    added, rejected, byLink = [], 0, {}
    for item in items if isinstance(items, list) else []:
        try:
            ja, en, link = str(item["ja"]).strip(), str(item["en"]).strip(), str(item["link"]).strip()
        except (TypeError, KeyError):
            rejected += 1
            continue
        entry = connect_mining.entryFromSentence(tagger, ja, en, maxLen=40, wantLink=link) if link in LINK_HINTS and en else None
        if entry is None or ja in seen:
            rejected += 1
            continue
        entry["source"] = "gemini"
        entry["word"] = str(item.get("word") or "")
        entry["tatoeba"] = None
        added.append(entry)
        seen.add(ja)
        byLink[link] = byLink.get(link, 0) + 1
    stored = (stored + added)[-MAX_STORED:]
    os.makedirs(os.path.dirname(_PATH), exist_ok=True)
    with open(_PATH, "w", encoding="utf-8", newline="\n") as f:
        json.dump(stored, f, ensure_ascii=False, indent=0)
    return {"added": len(added), "rejected": rejected, "total": len(stored), "byLink": byLink, "links": links}
