# Copyright 2023-present the International Business Machines.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

import logging
import re
import threading
from concurrent.futures import Future, ThreadPoolExecutor, as_completed
from concurrent.futures import TimeoutError as FuturesTimeoutError
from io import BytesIO
from itertools import islice
from typing import Any

import numpy as np
import requests
import wikipedia
from bs4 import BeautifulSoup
from langchain_community.retrievers import WikipediaRetriever
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter
from pymilvus import MilvusClient
from pymilvus.model.dense import SentenceTransformerEmbeddingFunction
from pypdf import PdfReader
from tqdm import tqdm

from fact_reasoner import telemetry
from fact_reasoner.core.base import Atom, Context
from fact_reasoner.core.query_builder import QueryBuilder

# Local imports
from fact_reasoner.core.summarizer import ContextSummarizer
from fact_reasoner.ntrs_api import NTRSAPI
from fact_reasoner.search_api import SearchAPI

# chromadb is one of three retrieval backends (google / wikipedia / chromadb, milvus) and is
# imported lazily inside ChromaReader rather than here. It is not a declared
# dependency of this project at all: every release up to and including 1.5.9 (the
# latest) carries unpatched critical advisories (CVE-2026-45829, CVE-2026-45833), so
# users opt in explicitly with `pip install chromadb`. Importing it eagerly also made
# every entry point -- including `fact-reasoner --help` -- depend on it.


logger = logging.getLogger(__name__)
logger.setLevel(logging.ERROR)

DEFAULT_COLLECTION_NAME = "lit_agent_demo"
DEFAULT_DB_PATH = "/tmp/nasa_contrib/accelerated-discovery/chroma_db"

EMBEDDING_MODEL = "ibm-granite/granite-embedding-30m-english"

NEWLINES_RE = re.compile(r"\n{2,}")  # two or more "\n" characters

CHARACTER_SPLITTER = RecursiveCharacterTextSplitter(
    separators=["\n\n", "\n", ". ", " ", ""],
    # keep_separator=False,
    chunk_size=1000,
    chunk_overlap=0,
)

# Ranked passages (SourceRetriever(passage_mode="ranked")): the HTML blocks kept, in
# document order, and the containers dropped as boilerplate before they are read.
RANKED_BLOCKS = ("p", "li")
BOILERPLATE_TAGS = ("nav", "header", "footer", "aside", "form")
RANKED_PDF_PAGES = 20  # PDF pages read in ranked mode (the default mode reads only page 1)
PASSAGE_MODES = ("head", "ranked")
DOT_LEADER_RE = re.compile(r"(?:\s*\.){5,}")

MAX_RESPONSE_BYTES = 5 * 1024 * 1024  # 5 MB cap on fetched body size
DEFAULT_PER_URL_TIMEOUT = 60  # seconds, wall-clock cap per link fetch
DEFAULT_PER_ATOM_TIMEOUT = 180  # seconds, wall-clock cap per atom retrieval
# Extra hits fetched in each wave beyond the ones still needed, so a few invalid
# pages (paywalls, empty pages) do not each cost another round trip.
FETCH_PREFETCH = 2
MAX_RETRIEVAL_WORKERS = 32  # threads for per-item retrieval (I/O bound)

# Regex patterns to remove common inline citation forms
CITATION_PATTERNS = [
    r"\[\d+\]",  # [1], [23]
    r"\(\d+\)",  # (1), (23)
    r"\[\s*citation\s+needed\s*\]",  # [citation needed]
    r"\(\s*citation\s+needed\s*\)",  # (citation needed)
    r"\[\s*[A-Za-z]+(?:\s+[A-Za-z]+)*\s+\d{4}\s*\]",  # [Smith 2020], [Doe et al. 2019]
    r"\^\d+",  # ^1 (superscript-like)
]


def _clean_text(text: str) -> str:
    """Apply citation removal and whitespace normalization (single line)."""
    for pattern in CITATION_PATTERNS:
        text = re.sub(pattern, " ", text, flags=re.IGNORECASE)
    # Collapse all whitespace (including newlines/tabs) to a single space
    text = re.sub(r"\s+", " ", text).strip()
    return text


def _extract_html_paragraphs(soup: BeautifulSoup) -> str:
    """
    Extract only paragraph text (<p> tags) from HTML, removing common citation elements
    and returning a single-line string.
    """
    # Remove non-content tags globally (helps reduce clutter if nested inside <p>)
    for tag_name in ("script", "style", "noscript"):
        for tag in soup.find_all(tag_name):
            tag.decompose()

    # Remove typical citation nodes seen on many sites (e.g., Wikipedia)
    for el in soup.find_all(["sup", "span"], class_=lambda c: c and "reference" in c):
        el.decompose()
    for el in soup.select(".citation, .footnote, .ref, .references"):
        el.decompose()

    # Collect visible text only from <p> tags
    paragraphs = []
    for p in soup.find_all("p"):
        # Defensive: remove nested citation-like elements inside the paragraph
        for el in p.find_all(["sup", "span"], class_=lambda c: c and "reference" in c):
            el.decompose()
        for el in p.select(".citation, .footnote, .ref, .references"):
            el.decompose()

        para_text = p.get_text(separator=" ", strip=True)
        if para_text:
            paragraphs.append(para_text)

    # Join paragraphs into one line (no newlines), removing citations and normalizing whitespace
    text = " ".join(_clean_text(p) for p in paragraphs)
    return _clean_text(text)


def _extract_html_blocks(soup: BeautifulSoup, blocks: tuple[str, ...]) -> str:
    """
    Extract the text of the ``blocks`` elements (e.g. ``<p>`` and ``<li>``) in
    document order, one cleaned block per line.

    Unlike :func:`_extract_html_paragraphs`, lists are kept, boilerplate
    containers (navigation, header, footer, aside, forms) are dropped first, and
    the blocks stay on separate lines so a text splitter can cut between them. A
    block nested in another selected block (a ``<p>`` inside an ``<li>``) is read
    once, as part of the outer one.
    """
    for tag_name in ("script", "style", "noscript", *BOILERPLATE_TAGS):
        for tag in soup.find_all(tag_name):
            tag.decompose()
    for el in soup.find_all(["sup", "span"], class_=lambda c: c and "reference" in c):
        el.decompose()
    for el in soup.select(".citation, .footnote, .ref, .references"):
        el.decompose()

    lines = []
    for el in soup.find_all(list(blocks)):
        if el.find_parent(list(blocks)) is not None:
            continue
        text = _clean_text(el.get_text(separator=" ", strip=True))
        if text:
            lines.append(text)
    return "\n".join(lines)


def _extract_pdf_paragraphs(pdf_bytes: bytes, max_pages: int = 1) -> str:
    """
    Extract text from a PDF and return a single-line string.

    - If max_pages is provided, only the first max_pages pages are parsed.
    - Uses a simple heuristic to detect paragraphs (splitting on blank lines or multiple newlines).
    """
    reader = PdfReader(BytesIO(pdf_bytes))

    # Decide how many pages to read
    total_pages = len(reader.pages)
    pages_iter = (reader.pages[i] for i in range(total_pages))
    if max_pages is not None and max_pages > 0:
        pages_iter = islice(pages_iter, max_pages)

    pages_text = []
    for page in pages_iter:
        page_text = page.extract_text() or ""
        pages_text.append(page_text)

    full_text = "\n".join(pages_text)

    # Heuristic paragraph splitting: blank lines or >=2 newlines often separate paragraphs.
    raw_paragraphs = re.split(r"\n\s*\n|\r\n\s*\r\n|(?:\n{2,})", full_text)

    # Fallback: if no obvious paragraph boundaries, just use the whole text
    if not raw_paragraphs or len(raw_paragraphs) == 1:
        cleaned = _clean_text(full_text)
        return cleaned

    cleaned_paragraphs = [_clean_text(p) for p in raw_paragraphs if p and p.strip()]
    return _clean_text(" ".join(cleaned_paragraphs))


def _read_capped(response: requests.Response, max_bytes: int) -> bytes | None:
    """Stream the response body, aborting if it exceeds max_bytes. Returns None on overflow."""
    buf = bytearray()
    for chunk in response.iter_content(chunk_size=64 * 1024):
        if not chunk:
            continue
        buf.extend(chunk)
        if len(buf) > max_bytes:
            return None
    return bytes(buf)


def extract_text_from_url(
    url: str, max_pages: int = 1, blocks: tuple[str, ...] | None = None
) -> str:
    """
    Extract text from a given URL.

    - HTML: returns ONLY the text inside <p> tags; removes citations; single-line output.
      With ``blocks`` (e.g. ``("p", "li")``), returns the text of those elements
      instead, one block per line, boilerplate removed (:func:`_extract_html_blocks`).
    - PDF: uses a simple paragraph heuristic; single-line output.
    - Streams the body with a MAX_RESPONSE_BYTES cap; oversized payloads are rejected.
    - Uses a split connect/read timeout to bound connection and socket-read phases.

    Returns:
        str: Single-line cleaned text (paragraphs-only for HTML), or "" on any error.
    """
    headers = {
        "User-Agent": (
            "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 "
            "(KHTML, like Gecko) Chrome/122.0 Safari/537.36"
        )
    }

    response = None
    try:
        response = requests.get(url, stream=True, timeout=(5, 20), headers=headers)
        response.raise_for_status()
        content_type = (response.headers.get("Content-Type") or "").lower()

        body = _read_capped(response, MAX_RESPONSE_BYTES)
        if body is None:
            logger.warning(
                f"Response exceeded {MAX_RESPONSE_BYTES} bytes, skipping: {url}"
            )
            return ""

        # PDF branch
        if "pdf" in content_type or url.lower().endswith(".pdf"):
            return _extract_pdf_paragraphs(body, max_pages=max_pages)

        # HTML branch
        soup = BeautifulSoup(body, "html.parser")
        if blocks is not None:
            return _extract_html_blocks(soup, blocks)
        return _extract_html_paragraphs(soup)

    except Exception as e:  # noqa: BLE001
        logger.warning(f"Error extracting text from {url}: {e}")
        return ""

    finally:
        if response is not None:
            response.close()


def fetch_text_from_link(
    link: str, max_size=None, blocks: tuple[str, ...] | None = None, max_pages: int = 1
) -> str:
    logger.info(f"Fetching text from link: {link}")
    url_text = extract_text_from_url(url=link, max_pages=max_pages, blocks=blocks)
    if max_size is not None and len(url_text) > max_size:
        url_text = url_text[:max_size]
    return url_text


def get_title(text: str) -> str:
    """
    Get the title of the retrived document. By definition, the first line in the
    document is the title (we embedded them like that).
    """
    return text[: text.find("\n")]


def make_uniform(text: str) -> str:
    """
    Return a uniform representation of the text using the langchain textsplitter
    and tokensplitter tools.
    """

    character_split_texts = CHARACTER_SPLITTER.split_text(text)
    return " ".join(character_split_texts)


# A run of capitalised words (or numbers), with the lowercase connectives that
# appear inside names ("Bank of England", "Ludwig van Beethoven").
_NAME = r"(?:[A-Z][\w'’.-]*|\d+)(?:\s+(?:(?:of|the|de|del|da|von|van|der|du|la|le)\s+)?(?:[A-Z][\w'’.-]*|\d+))*"
_LEADING_CLAUSE = re.compile(r"^(?:In|On|By|During|After|Before|Since|At)\s+[^,]+,\s*")
_REPORTING = re.compile(r"^(?:Critics|Many|Most|Some|Experts|Reviewers|Historians|Sources)\b[^A-Z]*?(?=[A-Z])")
_POSSESSIVE = re.compile(r"['’]s$")
_NOT_A_SUBJECT = {
    "it", "he", "she", "they", "we", "this", "that", "these", "those", "there", "in", "the", "a", "an",
    # A reporting frame with no name after it ("Critics described him as ...").
    "critics", "many", "most", "some", "experts", "reviewers", "historians", "sources",
}


def claim_subject(text: str) -> str:
    """The claim's leading proper-noun phrase, for a looser search, or ``""``.

    Wikipedia's search requires every word of a query, so a full claim
    sentence often finds nothing ("X was born in Pensacola, Florida." gets no
    hits when X's page lacks one of those words) or only list pages that mention
    the subject in passing ("2024 in film"). Its subject alone ("X") finds the
    subject's own page. Heuristic: the first capitalised run, after an
    introductory clause ("In 1903, ...") or a reporting frame ("Critics
    described X as ..."); ``""`` when the claim starts with a pronoun or has no
    such run.
    """
    t = _LEADING_CLAUSE.sub("", (text or "").strip())
    t = _REPORTING.sub("", t)
    m = re.match(rf"(?:The\s+)?({_NAME})", t)
    if not m:
        return ""
    subject = _POSSESSIVE.sub("", m.group(1).rstrip(".,;:"))
    if subject.lower() in _NOT_A_SUBJECT or len(subject) < 3:
        return ""
    return subject


#: Wikipedia API requests in flight at once, across every thread. Parallel
#: retrieval (one worker per claim, each a search plus a page load per hit)
#: otherwise sends dozens at once, and Wikipedia answers HTTP 429.
WIKIPEDIA_MAX_CONCURRENT = 4
#: Retries of a request Wikipedia rate-limits (429), and the longest wait.
WIKIPEDIA_429_RETRIES = 3
WIKIPEDIA_MAX_RETRY_AFTER_S = 15.0

_wiki_slots = threading.BoundedSemaphore(WIKIPEDIA_MAX_CONCURRENT)
_wiki_patch_lock = threading.Lock()


def _install_wikipedia_rate_limiting() -> None:
    """Replace the ``wikipedia`` library's request function with a polite one.

    The library sends every API call (search, page load) through
    ``wikipedia.wikipedia._wiki_request``, which neither limits concurrency nor
    handles HTTP 429: Wikipedia's plain-text "too many requests" body is parsed
    as JSON and raises ``JSONDecodeError``, and langchain then drops all of the
    claim's pages. This version holds one of ``WIKIPEDIA_MAX_CONCURRENT``
    slots per request, and on a 429 waits for ``Retry-After`` (capped) and
    retries. Installed once; the module looks the function up per call.
    """
    import time

    import wikipedia.wikipedia as wiki_mod

    with _wiki_patch_lock:
        if getattr(wiki_mod._wiki_request, "_fact_reasoner", False):
            return

        def _wiki_request(params: dict) -> dict:
            params["format"] = "json"
            params.setdefault("action", "query")
            headers = {"User-Agent": wiki_mod.USER_AGENT}
            url = wiki_mod.API_URL.replace("http://", "https://", 1)
            for attempt in range(WIKIPEDIA_429_RETRIES + 1):
                with _wiki_slots:
                    r = requests.get(url, params=params, headers=headers, timeout=30)
                if r.status_code == 429 and attempt < WIKIPEDIA_429_RETRIES:
                    try:
                        wait = float(r.headers.get("Retry-After", "2"))
                    except ValueError:
                        wait = 2.0
                    wait = min(WIKIPEDIA_MAX_RETRY_AFTER_S, max(1.0, wait))
                    logger.info(f"Wikipedia rate limit (429): waiting {wait:.0f}s, retry {attempt + 1}")
                    telemetry.count_fallback("retriever", "wikipedia_rate_limited")
                    time.sleep(wait)
                    continue
                if r.status_code == 429:
                    raise requests.HTTPError(
                        f"Wikipedia API: still rate-limited after {WIKIPEDIA_429_RETRIES} retries", response=r
                    )
                if r.status_code != 200:
                    raise requests.HTTPError(f"Wikipedia API answered HTTP {r.status_code}", response=r)
                return r.json()
            raise AssertionError("unreachable")  # every iteration returns, raises or continues

        _wiki_request._fact_reasoner = True  # type: ignore[attr-defined]
        wiki_mod._wiki_request = _wiki_request


class _ResilientWikipedia:
    """The ``wikipedia`` module, as langchain's ``wiki_client``, with sturdier page loads.

    langchain's ``WikipediaAPIWrapper`` loads each search hit with
    ``wiki_client.page(...)`` and skips only ``PageError`` /
    ``DisambiguationError``. Any other error -- notably an intermittent
    ``JSONDecodeError`` when Wikipedia answers a request with a non-JSON body,
    seen under parallel retrieval -- escapes and fails the whole search, so the
    claim loses *every* page it found. Here a failed load is retried, and a load
    that still fails is reported as a ``PageError``, so only that one page is
    skipped. Everything else is the ``wikipedia`` module itself.
    """

    RETRIES = 2
    BACKOFF_S = 0.5

    def __getattr__(self, name: str) -> Any:
        return getattr(wikipedia, name)

    def page(self, *args: Any, **kwargs: Any) -> Any:
        import time

        skip = (wikipedia.exceptions.PageError, wikipedia.exceptions.DisambiguationError)
        for attempt in range(self.RETRIES + 1):
            try:
                return wikipedia.page(*args, **kwargs)
            except skip:
                raise
            except Exception as e:  # noqa: BLE001 - transient: retry, then skip the page
                if attempt == self.RETRIES:
                    title = kwargs.get("title", args[0] if args else "?")
                    logger.warning(f"Wikipedia page {title!r} failed to load ({type(e).__name__}); skipped")
                    telemetry.count_fallback("retriever", "wikipedia_page_error")
                    raise wikipedia.exceptions.PageError(title) from e
                time.sleep(self.BACKOFF_S * (attempt + 1))


class ChromaDBReader:
    def __init__(
        self,
        collection_name: str,
        persist_directory: str,
        embedding_model: str = EMBEDDING_MODEL,
    ):
        """
        Initialize the VectorDB.

        Args:
            collection_name: str
                The collection name in the vector database.
            persist_directory: str
                The directory used for persisting the vector database.
            embedding_model: str
                Sentence Transformers model used to embed queries. Must match
                whatever indexed the collection.
        """

        try:
            import chromadb
            from chromadb.config import Settings as ChromaSettings
            from chromadb.utils import embedding_functions
        except ImportError as exc:  # pragma: no cover - depends on a manual install
            raise ImportError(
                "The chromadb retrieval backend requires chromadb, which is "
                "deliberately not a dependency of fact_reasoner: every release up to "
                "and including 1.5.9 (the latest) carries unpatched critical "
                "advisories (CVE-2026-45829 pre-auth code injection, CVE-2026-45833 "
                "code injection). Install it explicitly to opt into that risk: "
                "pip install chromadb. The other backends "
                "(service_type='google' or 'wikipedia') need no extra install."
            ) from exc

        self.client = chromadb.PersistentClient(
            path=persist_directory, settings=ChromaSettings(anonymized_telemetry=False)
        )
        self.collection = self.client.get_collection(
            name=collection_name,
            embedding_function=embedding_functions.SentenceTransformerEmbeddingFunction(
                model_name=embedding_model
            ),
        )
        print(f"[ChromaDB] initialized with {self.collection.count()} items.")

    def is_empty(self):
        return self.collection.count() == 0

    def query(self, query_texts: str, n_results: int = 5):
        """
        Returns the closests vector to the question vector

        Args:
            query_texts: str
                The user query text.
            n_results: int
                The number of results to generate.

        Returns
            The closest result to the given question.
        """
        return self.collection.query(query_texts=query_texts, n_results=n_results)


class MilvusDBReader:
    """
    Reads a Milvus collection

    Assumes the collection is already indexed with text and metadata fields already populated.
    """

    def __init__(
        self,
        collection_name: str,
        persist_directory: str,
        embedding_model: str = EMBEDDING_MODEL,
    ):
        """
        Initialize the VectorDB.

        Args:
            collection_name: str
                The collection name in the vector database.
            persist_directory: str
                The Milvus connection URI (``http://localhost:19530``) or a local Milvus Lite file path.
            embedding_model: str
                Sentence Transformers model used to embed queries. It should match
                whatever model indexed the collection.
        """
        self.collection_name = collection_name
        self.client = MilvusClient(uri=persist_directory)
        self.client.load_collection(collection_name=collection_name)
        self.embedding_fn = SentenceTransformerEmbeddingFunction(
            model_name=embedding_model
        )

    def is_empty(self):
        # Fetch fresh stats to check count
        stats = self.client.get_collection_stats(collection_name=self.collection_name)
        return int(stats.get("row_count", 0)) == 0

    def query(self, query_texts: list[str], n_results: int = 5):
        embedded_question = self.embedding_fn.encode_queries(query_texts)
        search_results = self.client.search(
            collection_name=self.collection_name,
            data=embedded_question,
            limit=n_results,
            search_params={"metric_type": "IP", "params": {}},
            output_fields=["text", "title", "source", "url"],
        )
        search_results = search_results[0] if search_results else []
        documents = [hit["entity"]["text"] for hit in search_results]
        metadatas = [
            {
                "title": hit["entity"].get("title", ""),
                "source": hit["entity"].get("source", ""),
                "url": hit["entity"].get("url", ""),
            }
            for hit in search_results
        ]

        return {"documents": [documents], "metadatas": [metadatas]}


def is_content_valid(link: str, page_text: str) -> bool:
    """
    Checks if the scraped page text is likely to be valid content
    and not a restriction notice, boilerplate, or garbled/binary data.
    """
    # Initial check for empty or invalid input
    if not page_text or not isinstance(page_text, str):
        return False

    # --- Check 1: Look for specific "red flag" phrases ---
    restriction_phrases = [
        "please contact our support team",
        "cookies are used by this site",
        "copyright ©",
        "all rights are reserved",
        "ai training, and similar technologies",
        "enable javascript",
        "must have javascript enabled",
        "to continue, please verify you are a human",
        "access denied",
        "403 forbidden",
        "errors.edgesuite",
        "you do not have access to",
    ]

    text_lower = page_text.lower()
    for phrase in restriction_phrases:
        if phrase in text_lower:
            logger.warning(
                f"Redundant content detected for {link} due to restriction phrase: '{phrase}'"
            )
            return False

    # --- Check 2: Reject garbled/binary data via replacement-character ratio ---
    # A high proportion of U+FFFD replacement characters indicates a decoding
    # failure (binary or wrong-encoding content), regardless of length.
    replacement_char_count = page_text.count("�")
    if replacement_char_count:
        ratio = replacement_char_count / len(page_text)
        if ratio > 0.10:
            logger.warning(
                f"Redundant content detected for {link} due to high ratio of replacement characters: {ratio:.2%}"
            )
            return False

    # we consider the content as valid
    return True


class SourceRetriever:
    """
    The SourceRetriever component. It retrieves documents from a single backend
    source, selected by ``service_type``. We implement several versions of this
    component using a remote chromadb store (API exists), a local chromadb store,
    a langchain based wikipedia retriever, and possibly others.
    """

    def __init__(
        self,
        service_type: str = "chromadb",
        collection_name: str = "wikipedia_en",
        persist_dir: str = "/tmp/wiki_db",
        top_k: int = 1,
        cache_dir: str | None = None,
        fetch_text: bool = False,
        use_in_memory_vectorstore: bool = False,
        query_builder: QueryBuilder = None,
        num_workers: int = 4,
        per_url_timeout: int = DEFAULT_PER_URL_TIMEOUT,
        embedding_model: str | None = None,
        passage_mode: str = "head",
        passages_per_page: int = 2,
        passage_chunk_size: int = 1000,
        passage_chunk_overlap: int = 200,
        passage_embedding_model: str = EMBEDDING_MODEL,
    ):
        """
        Initialize the source retriever component.

        Args:
            service_type: str
                The type of the source retriever (chromadb, wikipedia, google, ntrs)
            collection_name: str
                Name of the collection of documents stored in the vectorstore
            persist_directory: str
                The dir name where the vectorstore is persisted
            top_k: int
                The top k most relevant contexts.
            cache_dir: str
                Path to the folder containing the cache (db, json).
            fetch_text: bool
                Flag to retrieve content from a link.
            use_in_memory_vectorstore: bool
                Deprecated alias for ``passage_mode="ranked"`` (Google retriever).
                It used to rank chunks in one vector store shared by every page
                and query, whose chunk ids restarted at 0 on each page, so a
                context could carry chunks of other pages.
            query_builder: QueryBuilder
                An instance of QueryBuilder to generate search queries.
            num_workers: int
                Number of threads for parallel link fetching (default: 4).
            per_url_timeout: int
                Wall-clock timeout (seconds) for each link fetch; hung fetches are
                dropped and recorded as empty text.
            embedding_model: str | None
                Sentence Transformers model used to embed queries for
                service_type in {chromadb, milvus}. Must match whatever
                indexed the target collection. Defaults to the reader's own
                default (EMBEDDING_MODEL) when None.
            passage_mode: str
                What a Google context holds. ``"head"`` (default): the page's
                ``<p>`` text cut to ``max_size`` characters (4000 by default).
                ``"ranked"``: the whole page (``<p>`` and ``<li>`` blocks,
                boilerplate removed; PDFs up to RANKED_PDF_PAGES pages) is split
                into overlapping chunks, the chunks are ranked by embedding
                similarity to the query, and the ``passages_per_page`` best ones
                are kept, overlaps merged, in page order (joined by " [...] ").
                Ranking is per page: a context only holds text from its own page.
            passages_per_page: int
                Chunks kept per page in ranked mode (default 2).
            passage_chunk_size, passage_chunk_overlap: int
                Chunk length and overlap in characters, ranked mode (1000, 200).
            passage_embedding_model: str
                Sentence Transformers model that ranks the chunks (ranked mode).
        """

        self.top_k = top_k
        self.num_workers = num_workers
        self.per_url_timeout = per_url_timeout
        self.service_type = service_type
        self.cache_dir = cache_dir
        self.persist_dir = persist_dir
        self.fetch_text = fetch_text
        if passage_mode not in PASSAGE_MODES:
            raise ValueError(
                f"Unknown passage_mode: {passage_mode!r} (expected one of {list(PASSAGE_MODES)})."
            )
        if use_in_memory_vectorstore:
            passage_mode = "ranked"
        if passages_per_page < 1:
            raise ValueError(f"passages_per_page must be at least 1, got {passages_per_page}.")
        self.use_in_memory_vectorstore = use_in_memory_vectorstore
        self.passage_mode = passage_mode
        self.passages_per_page = passages_per_page
        self.passage_embedding_model = passage_embedding_model
        self._passage_splitter = RecursiveCharacterTextSplitter(
            separators=["\n", ". ", " ", ""],
            chunk_size=passage_chunk_size,
            chunk_overlap=passage_chunk_overlap,
            add_start_index=True,
        )
        self._embedder = None
        self._embedder_lock = threading.Lock()
        # Chunk spans and embeddings by link: a page is retrieved for many atoms.
        self._chunk_cache: dict[str, tuple[list[tuple[int, int]], Any]] = {}
        self.query_builder = query_builder
        self.collection_name = collection_name

        self.vectordb_retriever = None
        self.langchain_retriever = None
        self.google_retriever = None
        self.ntrs_retriever = None

        # Page text by (link, max_size). Searches for different atoms of one
        # response return many of the same pages, so without this most fetches
        # repeat an earlier one. Each entry is a Future, so a second thread asking
        # for a page that is still downloading waits for it instead of fetching
        # it again.
        self._page_cache: dict[tuple[str, int | None], Future] = {}
        self._page_cache_lock = threading.Lock()

        assert self.service_type in ["chromadb", "milvus", "wikipedia", "google", "ntrs"]

        # shared across chromadb/milvus so both take the same override
        vectordb_kwargs = (
            {} if embedding_model is None else {"embedding_model": embedding_model}
        )

        if self.service_type == "chromadb":
            self.vectordb_retriever = ChromaDBReader(
                collection_name=self.collection_name,
                persist_directory=self.persist_dir,
                **vectordb_kwargs,
            )
        elif service_type == "milvus":
            self.vectordb_retriever = MilvusDBReader(
                collection_name=self.collection_name,
                persist_directory=self.persist_dir,
                **vectordb_kwargs,
            )

        elif self.service_type == "wikipedia":
            # Create the Wikipedia retriever. Note that page content is capped
            # at 4000 chars. The metadata has a `title` and a `summary` of the page.
            wikipedia.set_user_agent(
                "NASA IMPACT Accelerated Knowledge Discovery (AKD)/1.0 (leo@developmentseed.org)"
            )
            _install_wikipedia_rate_limiting()
            self.langchain_retriever = WikipediaRetriever(
                lang="en", top_k_results=top_k, wiki_client=wikipedia
            )
            # langchain's validator always sets wiki_client to the `wikipedia`
            # module, so the resilient client is installed after construction.
            object.__setattr__(self.langchain_retriever, "wiki_client", _ResilientWikipedia())
        elif self.service_type == "google":
            self.google_retriever = SearchAPI(cache_dir=self.cache_dir)
        elif self.service_type == "ntrs":
            # NTRS is a public API and does not require an API key or cache_dir.
            self.ntrs_retriever = NTRSAPI()
        else:
            raise ValueError(f"Unknown retriever service: {self.service_type}")

    def set_query_builder(self, query_builder: QueryBuilder = None):
        self.query_builder = query_builder

    def _fetch_page(self, link: str, max_size: int | None) -> str:
        """Fetch a page's text once, sharing the result with every later caller.

        A failed fetch is cached as its exception and re-raised to each caller,
        so a dead link costs one timeout per retriever rather than one per atom.
        """
        key = (link, max_size, self.passage_mode)
        with self._page_cache_lock:
            future = self._page_cache.get(key)
            owner = future is None
            if owner:
                future = Future()
                self._page_cache[key] = future
        if owner:
            try:
                if self.passage_mode == "ranked":
                    text = fetch_text_from_link(
                        link, max_size, blocks=RANKED_BLOCKS, max_pages=RANKED_PDF_PAGES
                    )
                else:
                    text = fetch_text_from_link(link, max_size)
                future.set_result(text)
            except BaseException as e:  # noqa: BLE001  hand it to every waiter
                future.set_exception(e)
        return future.result()

    @staticmethod
    def _page_usable(link: str, page_text: str | None) -> bool:
        """Whether a fetched page passes the checks the top_k selection applies.

        Must match the selection loop in :meth:`query`, which keeps a hit only
        if this holds for its page.
        """
        if not page_text:
            return False
        if not is_content_valid(link, page_text):
            return False
        doc = make_uniform(page_text)
        # Hugging Face dataset pages are dropped (they can hold benchmark labels).
        # Pages that merely mention ChatGPT or FActScore are kept: that filter
        # rejected ordinary pages, more so once ranked mode reads whole pages.
        return bool(doc) and "dataset viewer" not in doc.lower()

    def _embed(self, texts: list[str]) -> Any:
        """Unit-norm embeddings of ``texts`` (rows), with the passage model."""
        with self._embedder_lock:
            if self._embedder is None:
                self._embedder = HuggingFaceEmbeddings(
                    model_name=self.passage_embedding_model,
                    encode_kwargs={"normalize_embeddings": True},
                )
            return np.asarray(self._embedder.embed_documents(texts), dtype=float)

    def _page_chunks(self, link: str, page_text: str) -> tuple[list[tuple[int, int]], Any]:
        """The chunk spans of a page and their embeddings, computed once per link."""
        cached = self._chunk_cache.get(link)
        if cached is not None:
            return cached
        docs = self._passage_splitter.create_documents([page_text])
        spans = []
        for d in docs:
            start = d.metadata.get("start_index", -1)
            if start < 0:  # the splitter could not place it; find it ourselves
                start = max(page_text.find(d.page_content), 0)
            spans.append((start, start + len(d.page_content)))
        embs = (
            self._embed([page_text[a:b].replace("\n", " ") for a, b in spans])
            if spans
            else np.zeros((0, 0))
        )
        self._chunk_cache[link] = (spans, embs)
        return spans, embs

    def ranked_passages(self, link: str, page_text: str, query: str) -> str:
        """
        The ``passages_per_page`` chunks of ``page_text`` closest to ``query``.

        Chunks are ranked by cosine similarity of their embeddings to the
        query's; the chosen spans are merged where they overlap or touch, and
        returned in page order, cleaned, joined by " [...] ".
        """
        spans, embs = self._page_chunks(link, page_text)
        if not spans:
            return ""
        scores = embs @ self._embed([query])[0]
        best = sorted(np.argsort(-scores, kind="stable")[: self.passages_per_page].tolist())
        merged: list[list[int]] = []
        for i in best:
            a, b = spans[i]
            if merged and a <= merged[-1][1]:
                merged[-1][1] = max(merged[-1][1], b)
            else:
                merged.append([a, b])
        # Dot leaders (PDF tables of contents) carry no content.
        parts = (_clean_text(DOT_LEADER_RE.sub(" ", page_text[a:b])) for a, b in merged)
        return " [...] ".join(p for p in parts if p)

    def _fetch_wave(self, search_hits, indices, max_sz, fetched_texts) -> None:
        """Fetch the pages of ``indices`` in parallel into ``fetched_texts``.

        A page that fails, or is still loading when the wave's deadline passes,
        is stored as "" (unusable), as before.
        """
        # Workers run in parallel, so a wave's wall-clock budget is the per-URL
        # budget plus a small margin for scheduling.
        deadline = self.per_url_timeout + 5
        with ThreadPoolExecutor(max_workers=self.num_workers) as executor:
            futures = {
                executor.submit(self._fetch_page, search_hits[i]["link"], max_sz): i
                for i in indices
            }
            try:
                for future in as_completed(futures, timeout=deadline):
                    i = futures[future]
                    try:
                        fetched_texts[i] = future.result()
                    except Exception as e:  # noqa: BLE001
                        logger.warning(f"Fetch failed for {search_hits[i]['link']}: {e}")
                        fetched_texts[i] = ""
            except FuturesTimeoutError:
                # Threads cannot be killed from Python, but the wave proceeds.
                for future, i in futures.items():
                    if not future.done():
                        logger.warning(
                            f"Fetch timed out after {self.per_url_timeout}s: "
                            f"{search_hits[i]['link']}"
                        )
                        future.cancel()
                        fetched_texts[i] = ""

    def query(self, text: str, max_size: int = 4000) -> list[dict[str, Any]]:
        """
        Retrieve a number of contexts relevant to the input text.

        Args:
            text: str
                The input query text.

        Returns:
            List[Dict[str, Any]]:
                The list of retrieved contexts for the input reference. A context
                is a dict with 4 keys: title, text, snippet and link.
        """

        results = []
        if self.service_type in ["chromadb", "milvus"]:
            logger.info(
                f"Retrieving {self.top_k} relevant documents for query: {text} (service: {self.service_type})"
            )

            relevant_chunks = self.vectordb_retriever.query(
                query_texts=[text],
                n_results=self.top_k,
            )

            docs = relevant_chunks.get("documents", [[]])[0]
            metadatas = relevant_chunks.get("metadatas", [[]])[0]

            passages = []
            for doc_content, metadata in zip(docs, metadatas):
                cleaned = _clean_text(doc_content)
                first_sentence, _, _ = cleaned.partition(". ")
                snippet = (
                    (first_sentence + ".") if first_sentence and _ else cleaned[:200]
                )
                passage = {
                    "title": metadata.get("title", "No Title Provided"),
                    "text": make_uniform(cleaned),
                    "snippet": snippet,
                    # fall back to source if url not present
                    "link": metadata.get("url") or metadata.get("source", ""),
                }
                passages.append(passage)

            results.extend(passages)
        elif self.service_type == "wikipedia":
            logger.info(
                f"Retrieving {self.top_k} relevant documents for query: {text} (service: {self.service_type})"
            )

            passages = []

            # Get most relevant docs to the query
            try:
                rel_docs = self.langchain_retriever.invoke(text)
            except Exception as e:  # noqa: BLE001
                logger.warning(f"Wikipedia retrieval failed for query '{text}': {e}")
                return results
            # Wikipedia's search needs every word of the query, so a full claim
            # sentence often finds nothing, or only list pages that mention the
            # subject in passing ("2024 in film"). So also search the claim's
            # subject (see claim_subject): its own page goes first, then the
            # pages that matched the whole claim, then the subject's other hits.
            subject = claim_subject(text)
            if subject and subject != text.strip():
                try:
                    by_subject = self.langchain_retriever.invoke(subject)
                except Exception as e:  # noqa: BLE001
                    logger.warning(f"Wikipedia retrieval failed for query '{subject}': {e}")
                    by_subject = []
                own = [d for d in by_subject if d.metadata.get("title", "").lower() == subject.lower()]
                merged, seen = [], set()
                for d in own + list(rel_docs) + list(by_subject):
                    t = d.metadata.get("title")
                    if t not in seen:
                        seen.add(t)
                        merged.append(d)
                logger.info(
                    f"Wikipedia: {len(rel_docs)} page(s) for the claim, {len(by_subject)} "
                    f"for its subject '{subject}' ({'own page found' if own else 'no own page'})"
                )
                rel_docs = merged
            for doc in rel_docs:
                title = doc.metadata["title"]
                summary = doc.metadata["summary"]
                link = doc.metadata["source"]
                doc_content = make_uniform(doc.page_content)
                passages.append(
                    {
                        "title": title,
                        "text": doc_content,
                        "snippet": summary,
                        "link": link,
                    }
                )

            # Extract the top_k passages
            n = min(self.top_k, len(passages))
            for i in range(n):
                results.append(
                    passages[i]
                )  # a passage is a dict with title and text as keys

        elif self.service_type == "google":
            logger.info(
                f"Retrieving {self.top_k} search results for: {text} (service: {self.service_type})"
            )

            if not text:
                return results  # empty list

            # Generate the query text if there is a query builder
            if self.query_builder is not None:
                query_text = self.query_builder.run(text)
            else:
                query_text = text

            # Truncate the text if too long (for Google)
            query_text = query_text if len(query_text) < 2048 else query_text[:2048]
            logger.info(f"Using query text: {query_text}")
            passages = []

            # Get the search results
            search_results = self.google_retriever.get_snippets([query_text])

            n = len(search_results[query_text])

            # If no hits then relax query by removing specific '"' (if any)
            if n == 0:  # no hits
                query_text = query_text.replace('"', "")  # relax query text
                search_results = self.google_retriever.get_snippets([query_text])

            search_hits = search_results[query_text]
            n = len(search_hits)

            # --- Fetch pages in rank order, only as many as needed ---
            # Only the first top_k valid pages are kept, so fetching all ~15 hits
            # wastes most downloads and makes the atom wait for its slowest site.
            # Fetch in waves instead: each wave fetches the next hits still needed
            # (plus a small margin for pages that turn out invalid), and stops once
            # the first top_k valid hits are known. A hit's validity depends only
            # on its own page, so this selects exactly what fetching everything
            # would; only hits past the last one needed are never fetched.
            fetched_texts: list[str | None] = [None] * n
            if self.fetch_text:
                max_sz = None if self.passage_mode == "ranked" else max_size
                next_hit = 0
                while next_hit < n:
                    valid = sum(
                        1
                        for i in range(next_hit)
                        if self._page_usable(search_hits[i]["link"], fetched_texts[i])
                    )
                    if valid >= self.top_k:
                        break
                    wave = range(
                        next_hit,
                        min(n, next_hit + self.top_k - valid + FETCH_PREFETCH),
                    )
                    self._fetch_wave(search_hits, wave, max_sz, fetched_texts)
                    next_hit = wave.stop
            fetched_texts = [t if t is not None else "" for t in fetched_texts]

            # --- Select top_k valid results ---
            passages = []
            index_available = []
            count_content = 0

            for i, hit in enumerate(search_hits):
                if count_content >= self.top_k:
                    break

                title, snippet, link = hit["title"], hit["snippet"], hit["link"]
                raw_page_text = fetched_texts[i]

                if self.fetch_text:
                    # Same test the fetch loop above stops on.
                    if not self._page_usable(link, raw_page_text):
                        index_available.append(i)
                        continue
                    if self.passage_mode == "ranked":
                        doc_content = self.ranked_passages(link, raw_page_text, query_text)
                    else:
                        doc_content = make_uniform(raw_page_text)

                    count_content += 1
                else:
                    doc_content = ""
                    count_content += 1

                passages.append(
                    {
                        "title": title,
                        "text": doc_content,
                        "snippet": snippet,
                        "link": link,
                    }
                )

            # --- Fallback to empty-content entries ---
            if count_content < self.top_k:
                for i in index_available:
                    if count_content >= self.top_k:
                        break
                    hit = search_hits[i]
                    passages.append(
                        {
                            "title": hit["title"],
                            "text": "",
                            "snippet": hit["snippet"],
                            "link": hit["link"],
                        }
                    )
                    count_content += 1

            results.extend(passages)
            logger.info(f"Retrieved {len(results)} results for query.")
        elif self.service_type == "ntrs":
            logger.info(
                f"Retrieving {self.top_k} search results for: {text} (service: {self.service_type})"
            )

            if not text:
                return results  # empty list

            # Generate the query text if there is a query builder
            if self.query_builder is not None:
                query_text = self.query_builder.run(text)
            else:
                query_text = text

            # Truncate the text if too long
            query_text = query_text if len(query_text) < 2048 else query_text[:2048]
            logger.info(f"Using query text: {query_text}")

            # Get the search results. NTRS records without an abstract are
            # already filtered out by NTRSAPI.get_snippets, so no fallback
            # padding of empty-content entries is needed here.
            search_results = self.ntrs_retriever.get_snippets(
                [query_text], top_k=self.top_k
            )
            search_hits = search_results[query_text]

            passages = [
                {
                    "title": hit["title"],
                    "text": hit["snippet"],
                    "snippet": hit["snippet"],
                    "link": hit["link"],
                }
                for hit in search_hits[: self.top_k]
            ]

            results.extend(passages)
            logger.info(f"Retrieved {len(results)} results for query.")
        return results


class ContextRetriever:
    """
    Parallel context retriever that wraps a SourceRetriever and dispatches
    retrieval tasks across a thread pool.
    """

    def __init__(
        self,
        retriever: SourceRetriever,
        context_summarizer: ContextSummarizer | None = None,
        num_workers: int | None = None,
        per_atom_timeout: int = DEFAULT_PER_ATOM_TIMEOUT,
    ):
        """
        Args:
            retriever: SourceRetriever
                The source the items are searched in.
            context_summarizer: ContextSummarizer
                Summarizes each atom's contexts as soon as they are retrieved.
            num_workers: int
                Number of worker threads. None (default) runs one per item, up
                to ``MAX_RETRIEVAL_WORKERS``: workers spend their time waiting on
                the network (search, page fetches, LLM summaries), and the shared
                backend throttle, not this pool, bounds the LLM calls.
            per_atom_timeout: int
                Wall-clock cap (seconds) on the whole batch; items still running
                at the deadline are logged and skipped.
        """
        self.retriever = retriever
        self.context_summarizer = context_summarizer
        self.num_workers = num_workers
        self.per_atom_timeout = per_atom_timeout

    def _retrieve_for_item(
        self,
        text: str,
        atom: Atom | None = None,
        id_prefix: str = "c",
        stop: threading.Event | None = None,
    ) -> list[Context] | Exception:
        """Worker function: retrieve contexts (and optionally summarize) for one item.

        Args:
            stop: threading.Event
                Set by :meth:`retrieve_all` after a raise-mode summarizer error;
                a worker that sees it skips its own summarization.

        Returns:
            list[Context] | Exception: The contexts, or the summarizer's
            exception when the summarizer was created with ``raise_errors=True``
            (:meth:`retrieve_all` re-raises it).
        """
        retrieved = self.retriever.query(text=text)
        if stop is not None and stop.is_set():
            return []

        contexts = []
        for j, ctx in enumerate(retrieved):
            context = Context(
                id=f"{id_prefix}_{j}",
                atom=atom,
                text=ctx["text"],
                title=ctx["title"],
                link=ctx["link"],
                snippet=ctx["snippet"],
            )
            contexts.append(context)

        # Summarize in the same worker thread if summarizer is provided
        if (
            self.context_summarizer is not None
            and atom is not None
            and len(contexts) > 0
        ):
            try:
                results = self.context_summarizer.run(
                    [c.get_text() for c in contexts], atom.text
                )
            except Exception as e:  # noqa: BLE001
                # Hand a raise-mode summarizer error back as the result, so
                # retrieve_all re-raises it instead of logging it as a failed
                # retrieval. Anything else keeps the existing path.
                if getattr(self.context_summarizer, "raise_errors", False) is not True:
                    raise
                return e
            for context, result in zip(contexts, results):
                if result["summary"]:
                    context.set_synthetic_summary(result["summary"])
                    context.set_probability(
                        result["probability"] * context.get_probability()
                    )
            # Filter out irrelevant contexts (empty summary means not relevant)
            contexts = [c for c in contexts if c.get_summary()]

        return contexts

    def retrieve_all(
        self,
        atoms: dict[str, Atom],
        query: str | None = None,
    ) -> dict[str, Context]:
        """Retrieve contexts for all atoms (and optionally the query) in parallel.

        By default every item gets its own worker (see ``num_workers``), so
        searches and summaries for all items overlap. An item whose retrieval
        fails, or is still running ``per_atom_timeout`` seconds after the batch
        started, is logged and skipped. If the context summarizer was created with
        ``raise_errors=True``, the first summarizer error to complete is
        re-raised here instead, the items still queued are cancelled, and the
        ones still searching skip their summaries.
        """
        all_contexts: dict[str, Context] = {}
        futures = {}
        stop = threading.Event()

        items = [(atom.text, atom, f"c_{aid}", aid) for aid, atom in atoms.items()]
        if query:
            items.append((query, None, "c_q", "query"))
        if self.num_workers is not None:
            workers = self.num_workers
        else:
            workers = max(1, min(len(items), MAX_RETRIEVAL_WORKERS))

        executor = ThreadPoolExecutor(max_workers=workers)
        try:
            for text, atom, prefix, aid in items:
                future = executor.submit(
                    self._retrieve_for_item, text, atom, prefix, stop
                )
                futures[future] = (aid, atom)

            # Collect results with progress bar. The deadline is on the batch, so
            # one stuck item cannot stall the rest: whatever is still running when
            # it passes is skipped (as_completed alone never times out a task).
            done = set()
            bar = tqdm(total=len(futures), desc="Retrieving contexts")
            try:
                for future in as_completed(futures, timeout=self.per_atom_timeout):
                    done.add(future)
                    bar.update()
                    aid, atom = futures[future]
                    try:
                        contexts = future.result()
                    except Exception as e:  # noqa: BLE001
                        label = atom.text if atom is not None else "query"
                        logger.warning(
                            f"Retrieval failed for atom {aid!r} ({label[:120]!r}): {e}"
                        )
                        telemetry.count_fallback("retriever", "retrieval_error")
                        continue
                    if isinstance(contexts, Exception):
                        # Stop queued items from making more search and LLM calls,
                        # and running ones from starting their summaries.
                        stop.set()
                        executor.shutdown(wait=False, cancel_futures=True)
                        raise contexts
                    for ctx in contexts:
                        all_contexts[ctx.id] = ctx
                    if atom is not None:
                        atom.add_contexts(contexts)
            except FuturesTimeoutError:
                for future, (aid, atom) in futures.items():
                    if future in done:
                        continue
                    label = atom.text if atom is not None else "query"
                    logger.warning(
                        f"Retrieval timed out after {self.per_atom_timeout}s for atom "
                        f"{aid!r}: {label[:120]!r}"
                    )
                    telemetry.count_fallback("retriever", "timeout")
                    future.cancel()
            finally:
                bar.close()
        finally:
            # Do not block on items that timed out; their threads finish on their
            # own and their results are discarded.
            stop.set()
            executor.shutdown(wait=False, cancel_futures=True)

        return all_contexts
