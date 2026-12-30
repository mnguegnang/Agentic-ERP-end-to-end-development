"""Contract PDF chunker: 512 tokens, 50-token overlap (Blueprint §2.3).

Stage 4 implementation.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

CHUNK_SIZE = 512
CHUNK_OVERLAP = 50


def chunk_text(text: str, chunk_size: int = CHUNK_SIZE, overlap: int = CHUNK_OVERLAP) -> list[str]:
    """Split text into overlapping token-approximate chunks.

    Uses whitespace tokenisation as an approximation; Stage 4 will switch to a
    proper tokeniser (e.g. tiktoken or sentence-transformers AutoTokenizer).
    """
    words = text.split()
    chunks: list[str] = []
    start = 0
    while start < len(words):
        end = min(start + chunk_size, len(words))
        chunks.append(" ".join(words[start:end]))
        start += chunk_size - overlap
    return chunks


#: Longest section kept in one passage, in words. The embedding model reads 512
#: tokens and cuts the rest off without a warning; 300 words plus the passage
#: label stay below that.
MAX_SECTION_WORDS = 300
_SECTION_HEADING = re.compile(r"^SECTION (\d+) — (.+)$|^(EXHIBIT [A-Z]) — (.+)$", re.MULTILINE)


@dataclass(frozen=True)
class Passage:
    """A piece of a contract that stays inside one section."""

    section: str  # "4", "EXHIBIT A", or "0" for the opening part
    title: str
    text: str


def split_contract(text: str, max_words: int = MAX_SECTION_WORDS) -> list[Passage]:
    """Split a contract at its section headings, so a clause is never cut in two.

    A section longer than ``max_words`` becomes several passages. A text without
    headings yields passages of section "0".
    """
    starts = list(_SECTION_HEADING.finditer(text))
    pieces = [("0", "Parties and dates", text[: starts[0].start()] if starts else text)]
    for i, m in enumerate(starts):
        end = starts[i + 1].start() if i + 1 < len(starts) else len(text)
        title = (m[2] or m[4]).capitalize()
        pieces.append((m[1] or m[3], title, text[m.start() : end]))
    return [
        Passage(section, title, part)
        for section, title, body in pieces
        for part in chunk_text(body, chunk_size=max_words, overlap=30)
    ]
