"""Read article texts from the CirrusSearch dump (the weekly export of Wikipedia's search index).

Location: https://dumps.wikimedia.org/other/cirrus_search_index/<date>/index_name=<wiki>_content/
Format: bzip2-compressed JSON lines, in pairs: a header line {"index": {"_id": ...}}, then the
document. The document has the same page_id as the SQL dumps, the plain-text `opening_text`
(the first paragraph) and `text` (the whole article), and much more (categories, Wikidata id).
"""

import bz2
import json
import re
from collections.abc import Iterable, Iterator
from pathlib import Path

import pyarrow as pa

# "This short article [about <topic>] can be made longer. You can help Wikipedia by adding to it."
# \s+ between the words, because some stub templates use non-breaking spaces (\xa0).
STUB_NOTICE = re.compile(
    r"This\s+short\s+article(?:\s+about\s+.*?)?\s+can\s+be\s+made\s+longer\.\s*"
    r"You\s+can\s+help\s+Wikipedia\s+by\s+adding\s+to\s+it\."
)

# Far more than the embedding model reads (256 tokens, roughly 1,000 characters)
MAX_CHARS = 2000


def iter_articles(paths: Iterable[str | Path]) -> Iterator[dict]:
    """Yield the document of every article: namespace 0, no redirect. Header lines are skipped."""
    for path in paths:
        with bz2.open(path, "rt", encoding="utf-8") as f:
            for line in f:
                record = json.loads(line)
                if record.get("page_type") == "primary" and record.get("namespace") == 0:
                    yield record


def clean_text(text: str) -> str:
    """Remove the stub notice and turn every run of whitespace (also \\xa0) into one space."""
    return " ".join(STUB_NOTICE.sub(" ", text).split())


def article_text(record: dict) -> tuple[str, str] | None:
    """The text to embed for one article and where it came from, or None if it has no text.

    The first paragraph (`opening_text`) if there is one, otherwise the start of the whole
    article (`text`): Cirrus leaves `opening_text` empty for many short stubs.
    """
    opening = clean_text(record.get("opening_text") or "")[:MAX_CHARS]
    if opening:
        return opening, "opening_text"
    body = clean_text(record.get("text") or "")[:MAX_CHARS]
    if body:
        return body, "text"
    return None


def build_texts(paths: Iterable[str | Path], page_ids: list[int], titles: list[str]) -> pa.Table:
    """One text per article of the graph, in the graph's order: row i = article index i.

    Articles without a text in the dump (deleted or redirected since the SQL dump) get their
    title, as the title-embedding heuristic does. The column `source` says which one was used.
    """
    found = {}
    for record in iter_articles(paths):
        chosen = article_text(record)
        if chosen is not None:
            found[record["page_id"]] = chosen

    texts, sources = [], []
    for page_id, title in zip(page_ids, titles, strict=True):
        text, source = found.get(page_id, (title.replace("_", " "), "title"))
        texts.append(text)
        sources.append(source)

    return pa.table(
        {
            "page_id": pa.array(page_ids, pa.int64()),
            "text": pa.array(texts, pa.string()),
            "source": pa.array(sources, pa.string()),
        }
    )


def parse_dump_listing(html: str) -> list[str]:
    """The part files on the web page of one dump folder, e.g. [...-00000.json.bz2].

    The folder is listed as a plain HTML page with one link per file. Wikimedia writes the
    file _SUCCESS last, so without it the dump of that date is not finished yet.
    """
    if 'href="_SUCCESS"' not in html:
        raise ValueError("no _SUCCESS file: this dump is not finished (or the date is wrong)")
    names = sorted(set(re.findall(r'href="([^"/]+\.json\.bz2)"', html)))
    if not names:
        raise ValueError("no .json.bz2 files in this folder")
    return names
