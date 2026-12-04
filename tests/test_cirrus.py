import bz2
import json

import pytest

from wikigraph.ingest.cirrus import (
    MAX_CHARS,
    article_text,
    build_texts,
    clean_text,
    iter_articles,
    parse_dump_listing,
)

NOTICE = (
    "This short article about a place can be made longer. You can help Wikipedia by adding to it."
)


@pytest.mark.parametrize(
    "text",
    [
        f"Belgrade is a city. {NOTICE}",
        "Belgrade is a city. This short article can be made longer. "
        "You can help Wikipedia by adding to it.",
        "Belgrade is a city. This short article about a\xa0person\xa0or group of people can be "
        "made\xa0longer. You can help Wikipedia by adding to it.",
    ],
)
def test_clean_text_removes_stub_notice(text):
    assert clean_text(text) == "Belgrade is a city."


def test_clean_text_keeps_other_sentences():
    text = f"Arras is a commune. {NOTICE} It is found in the region Hauts-de-France."
    assert clean_text(text) == "Arras is a commune. It is found in the region Hauts-de-France."


def test_clean_text_normalizes_whitespace():
    assert clean_text("  Munich\xa0is \n a  city. ") == "Munich is a city."


def test_article_text_prefers_opening_text():
    record = {"opening_text": "Pizza is a food.", "text": "Pizza is a food. It has cheese."}
    assert article_text(record) == ("Pizza is a food.", "opening_text")


def test_article_text_falls_back_to_text():
    record = {"opening_text": None, "text": f"Belgrade is a city. {NOTICE}"}
    assert article_text(record) == ("Belgrade is a city.", "text")


def test_article_text_none_without_any_text():
    assert article_text({"text": ""}) is None
    assert article_text({"text": NOTICE}) is None  # nothing left after cleaning


def test_article_text_is_cut():
    text, _ = article_text({"opening_text": "word " * 1000})
    assert len(text) == MAX_CHARS


def write_dump(path, documents):
    """A tiny Cirrus dump: a header line before every document, like the real one."""
    with bz2.open(path, "wt", encoding="utf-8") as f:
        for doc in documents:
            f.write(json.dumps({"index": {"_id": doc["page_id"]}}) + "\n")
            f.write(json.dumps(doc) + "\n")


@pytest.fixture
def dump(tmp_path):
    path = tmp_path / "simplewiki_content-20261129-00000.json.bz2"
    write_dump(
        path,
        [
            {"page_id": 1, "namespace": 0, "page_type": "primary", "opening_text": "Banana."},
            {"page_id": 2, "namespace": 0, "page_type": "redirect", "text": ""},
            {"page_id": 3, "namespace": 0, "page_type": "primary", "text": f"Belgrade. {NOTICE}"},
            {"page_id": 4, "namespace": 4, "page_type": "primary", "opening_text": "Help page."},
            {"page_id": 5, "namespace": 0, "page_type": "primary", "text": NOTICE},
        ],
    )
    return path


def test_iter_articles_skips_headers_redirects_and_other_namespaces(dump):
    assert [record["page_id"] for record in iter_articles([dump])] == [1, 3, 5]


def test_build_texts_follows_graph_order(dump):
    table = build_texts(
        [dump], page_ids=[3, 1, 5, 9], titles=["Belgrade", "Banana", "Stub", "New_page"]
    )
    assert table.to_pydict() == {
        "page_id": [3, 1, 5, 9],
        "text": ["Belgrade.", "Banana.", "Stub", "New page"],
        "source": ["text", "opening_text", "title", "title"],
    }


LISTING = """<html><head><title>Index of /other/cirrus_search_index/20261129/</title></head><body>
<a href="../">../</a>
<a href="_SUCCESS">_SUCCESS</a>                22-Nov-2026 10:40       0
<a href="simplewiki_content-20261129-00001.json.bz2">simplewiki_content-20261129-00001.js..&gt;</a>
<a href="simplewiki_content-20261129-00000.json.bz2">simplewiki_content-20261129-00000.js..&gt;</a>
</body></html>"""


def test_parse_dump_listing_finds_part_files_in_order():
    assert parse_dump_listing(LISTING) == [
        "simplewiki_content-20261129-00000.json.bz2",
        "simplewiki_content-20261129-00001.json.bz2",
    ]


def test_parse_dump_listing_needs_success_file():
    with pytest.raises(ValueError, match="not finished"):
        parse_dump_listing(LISTING.replace('href="_SUCCESS"', 'href="other"'))


def test_parse_dump_listing_needs_files():
    with pytest.raises(ValueError, match="no .json.bz2"):
        parse_dump_listing('<a href="_SUCCESS">_SUCCESS</a>')
