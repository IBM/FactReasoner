"""Ranked passages for the Google retriever (SourceRetriever(passage_mode="ranked"))."""
import re
from unittest.mock import patch

import numpy as np
import pytest
from bs4 import BeautifulSoup

from fact_reasoner.core.retriever import SourceRetriever, _extract_html_blocks

VOCAB = ["quinoa", "spirulina", "fish", "growth", "rocket", "engine", "filler"]


def bow(texts):
    """A deterministic stand-in for the sentence embedder: unit bag-of-words vectors."""
    out = []
    for t in texts:
        words = re.findall(r"[a-z]+", t.lower())
        v = np.array([words.count(w) for w in VOCAB], dtype=float) + 1e-9
        out.append(v / np.linalg.norm(v))
    return np.array(out)


def make(mode="ranked", **kw):
    with patch("fact_reasoner.core.retriever.SearchAPI"):
        r = SourceRetriever(service_type="google", fetch_text=True, top_k=kw.pop("top_k", 2),
                            passage_mode=mode, **kw)
    r._embed = bow
    return r


def filler(n):
    return "\n".join("This filler sentence says nothing at all." for _ in range(n))


def run(r, pages):
    hits = [{"title": k, "snippet": "", "link": k} for k in pages]
    r.google_retriever.get_snippets.return_value = {"q spirulina fish growth": hits}
    with patch("fact_reasoner.core.retriever.fetch_text_from_link",
               side_effect=lambda link, size, **kw: pages[link] if size is None else pages[link][:size]):
        return r.query("q spirulina fish growth")


def test_ranked_finds_passage_beyond_head_cap():
    page = filler(150) + "\nSpirulina in fish feed improves fish growth." + "\n" + filler(20)
    assert page.index("Spirulina") > 4000
    ranked = run(make("ranked", passages_per_page=1), {"u": page})
    head = run(make("head"), {"u": page})
    assert "Spirulina in fish feed improves fish growth" in ranked[0]["text"]
    assert "Spirulina" not in head[0]["text"]
    assert len(ranked[0]["text"]) <= 1000


def test_ranking_is_per_page():
    pages = {
        "a": filler(30) + "\nSpirulina raises fish growth.\n" + filler(30),
        "b": filler(30) + "\nThe rocket engine fired.\n" + filler(30),
    }
    res = run(make("ranked", passages_per_page=1), pages)
    by = {x["link"]: x["text"] for x in res}
    assert "Spirulina" in by["a"] and "rocket" not in by["a"]
    assert "rocket" in by["b"] and "Spirulina" not in by["b"]


def test_overlapping_chunks_are_merged_once():
    page = filler(40) + "\nSpirulina fish growth one.\nSpirulina fish growth two.\n" + filler(40)
    r = make("ranked", passages_per_page=2, passage_chunk_size=200, passage_chunk_overlap=100)
    text = run(r, {"u": page})[0]["text"]
    assert text.count("Spirulina fish growth one") == 1
    assert text.count("Spirulina fish growth two") == 1


def test_head_mode_unchanged_signature():
    # The default mode still calls fetch_text_from_link(link, size) with no extras.
    r = make("head")
    r.google_retriever.get_snippets.return_value = {"q": [{"title": "t", "snippet": "", "link": "u"}]}
    calls = []
    with patch("fact_reasoner.core.retriever.fetch_text_from_link",
               side_effect=lambda *a, **kw: calls.append((a, kw)) or "Some page text here."):
        r.query("q")
    assert calls == [(("u", 4000), {})]


def test_html_blocks_keep_lists_drop_boilerplate():
    html = """<html><body><nav><li>Home</li><li>About</li></nav>
    <p>First paragraph.</p><ul><li>Item one</li><li><p>Item two</p></li></ul>
    <footer><p>Copyright notice</p></footer></body></html>"""
    text = _extract_html_blocks(BeautifulSoup(html, "html.parser"), ("p", "li"))
    assert text.split("\n") == ["First paragraph.", "Item one", "Item two"]


def test_mode_validation_and_alias():
    with pytest.raises(ValueError):
        make("best")
    assert make("head", use_in_memory_vectorstore=True).passage_mode == "ranked"


def test_dot_leaders_removed():
    page = filler(20) + "\nSpirulina fish growth ........................ 15\n" + filler(20)
    text = run(make("ranked", passages_per_page=1), {"u": page})[0]["text"]
    assert "Spirulina fish growth" in text and "....." not in text


def test_pages_mentioning_chatgpt_are_kept():
    page = "ChatGPT and FActScore are mentioned here.\nSpirulina fish growth.\n" + filler(5)
    res = run(make("ranked", passages_per_page=1), {"u": page})
    assert res[0]["text"]
