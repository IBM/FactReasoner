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
from urllib.parse import urlparse

import requests
import wikipedia
from bs4 import BeautifulSoup
from langchain_community.retrievers import WikipediaRetriever
from langchain_community.vectorstores import InMemoryVectorStore
from langchain_core.documents import Document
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
from fact_reasoner.search_api import SearchAPI, SearchAPIError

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

MAX_RESPONSE_BYTES = 5 * 1024 * 1024  # 5 MB cap on fetched body size
DEFAULT_PER_URL_TIMEOUT = 60  # seconds, wall-clock cap per link fetch
DEFAULT_PER_ATOM_TIMEOUT = 180  # seconds, wall-clock cap per atom retrieval
# Extra hits fetched in each wave beyond the ones still needed, so a few invalid
# pages (paywalls, empty pages) do not each cost another round trip.
FETCH_PREFETCH = 2
MAX_RETRIEVAL_WORKERS = 32  # threads for per-item retrieval (I/O bound)

# Domains that are frequently a strong *semantic* match for a claim (people
# discuss science topics there) but carry no editorial or peer-review process,
# so they should not be treated as evidence of factual accuracy by default.
# Callers can pass this (or their own list) as `excluded_domains` to
# SourceRetriever.
SOCIAL_MEDIA_DOMAINS = [
    "facebook.com",
    "reddit.com",
    "quora.com",
    "pinterest.com",
    "tiktok.com",
    "instagram.com",
    "threads.net",
    "twitter.com",
    "x.com",
    "linkedin.com",
    "tumblr.com",
]


def _domain_matches(netloc: str, pattern: str) -> bool:
    """
    True if `netloc` (a URL's host, e.g. "www.facebook.com") is, or is a
    subdomain of, `pattern` (e.g. "facebook.com"). A pattern may also be a
    bare TLD/suffix like "gov" or "edu" to match any host ending in it.
    """
    netloc = netloc.lower()
    pattern = pattern.lower().lstrip(".")
    return netloc == pattern or netloc.endswith("." + pattern)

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


def extract_text_from_url(url: str, max_pages: int = 1) -> str:
    """
    Extract text from a given URL.

    - HTML: returns ONLY the text inside <p> tags; removes citations; single-line output.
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
        return _extract_html_paragraphs(soup)

    except Exception as e:  # noqa: BLE001
        logger.warning(f"Error extracting text from {url}: {e}")
        return ""

    finally:
        if response is not None:
            response.close()


def fetch_text_from_link(link: str, max_size=None) -> str:
    logger.info(f"Fetching text from link: {link}")
    url_text = extract_text_from_url(url=link)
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
        excluded_domains: list[str] | None = None,
        included_domains: list[str] | None = None,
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
                Flag to use an in memory vectorstore over chunks of retrieved texts when using Google retriever.
                Use in cases where the search results contain long documents so that they can be broken up
                into smaller chunks, which will be retrieved using the query text. When disbaled (default)
                the input will be truncated to a `max_size`.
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
            excluded_domains: list[str] | None
                Only used by the "google" service. Domains (or bare TLDs like
                "gov") whose results should be dropped, e.g. low-rigor sources
                like social media (see `SOCIAL_MEDIA_DOMAINS`). Applied both as
                `-site:` operators on the outgoing search query and as a filter
                on the returned hits (belt-and-suspenders: covers cached
                results and any host that ignores the operator).
            included_domains: list[str] | None
                Only used by the "google" service. If set, restricts results to
                only these domains (or bare TLDs like "edu"), e.g. for a strict
                "scientific sources only" mode. Applied both as an `OR`'d
                `site:` clause on the outgoing search query and as a filter on
                the returned hits. Takes precedence over `excluded_domains`
                when both are set.
        """

        self.top_k = top_k
        self.num_workers = num_workers
        self.per_url_timeout = per_url_timeout
        self.service_type = service_type
        self.cache_dir = cache_dir
        self.persist_dir = persist_dir
        self.fetch_text = fetch_text
        self.use_in_memory_vectorstore = use_in_memory_vectorstore
        self.query_builder = query_builder
        self.collection_name = collection_name
        self.excluded_domains = excluded_domains
        self.included_domains = included_domains

        self.vectordb_retriever = None
        self.langchain_retriever = None
        self.google_retriever = None
        self.ntrs_retriever = None
        self.in_memory_vectorstore = None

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
            self.langchain_retriever = WikipediaRetriever(
                lang="en", top_k_results=top_k, wiki_client=wikipedia
            )
        elif self.service_type == "google":
            self.google_retriever = SearchAPI(cache_dir=self.cache_dir)
            if self.use_in_memory_vectorstore:
                self.in_memory_vectorstore = InMemoryVectorStore(
                    HuggingFaceEmbeddings(model_name=EMBEDDING_MODEL)
                )
        elif self.service_type == "ntrs":
            # NTRS is a public API and does not require an API key or cache_dir.
            self.ntrs_retriever = NTRSAPI()
        else:
            raise ValueError(f"Unknown retriever service: {self.service_type}")

    def set_query_builder(self, query_builder: QueryBuilder = None):
        self.query_builder = query_builder

    def _filter_hits_by_domain(
        self, hits: list[dict[str, Any]]
    ) -> list[dict[str, Any]]:
        """
        Apply `self.included_domains`/`self.excluded_domains` to a list of
        Google search hits (each a dict with a "link" key), dropping any hit
        whose link's host doesn't pass. See `SourceRetriever.__init__`.
        """
        filtered = []
        for hit in hits:
            netloc = urlparse(hit.get("link", "")).netloc
            if self.included_domains and not any(
                _domain_matches(netloc, pattern) for pattern in self.included_domains
            ):
                continue
            if self.excluded_domains and any(
                _domain_matches(netloc, pattern) for pattern in self.excluded_domains
            ):
                continue
            filtered.append(hit)
        return filtered

    def _fetch_page(self, link: str, max_size: int | None) -> str:
        """Fetch a page's text once, sharing the result with every later caller.

        A failed fetch is cached as its exception and re-raised to each caller,
        so a dead link costs one timeout per retriever rather than one per atom.
        """
        key = (link, max_size)
        with self._page_cache_lock:
            future = self._page_cache.get(key)
            owner = future is None
            if owner:
                future = Future()
                self._page_cache[key] = future
        if owner:
            try:
                future.set_result(fetch_text_from_link(link, max_size))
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
        return bool(doc) and not any(
            kw in doc.lower() for kw in ("chatgpt", "factscore", "dataset viewer")
        )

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

            # Bias the search itself towards/away from certain domains, so
            # low-rigor sources don't consume result slots in the first place.
            # `included_domains` wins over `excluded_domains` if both are set,
            # matching the precedence of the post-fetch filter below.
            if self.included_domains:
                domain_clause = (
                    "(" + " OR ".join(f"site:{d}" for d in self.included_domains) + ")"
                )
            elif self.excluded_domains:
                domain_clause = " ".join(f"-site:{d}" for d in self.excluded_domains)
            else:
                domain_clause = ""

            # Truncate the base query if too long (for Google), leaving room
            # for the domain clause, then append it.
            max_base_len = 2048 - (len(domain_clause) + 1 if domain_clause else 0)
            query_text = (
                query_text if len(query_text) < max_base_len else query_text[:max_base_len]
            )
            if domain_clause:
                query_text = f"{query_text} {domain_clause}"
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

            # Safety-net filter: covers cached results (cached before a filter
            # was configured, or under a different config) and any host that
            # doesn't respect the site: operator.
            if self.excluded_domains or self.included_domains:
                search_hits = self._filter_hits_by_domain(search_hits)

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
                max_sz = None if self.use_in_memory_vectorstore else max_size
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
                    doc_content = make_uniform(raw_page_text)

                    if self.use_in_memory_vectorstore:
                        split_doc_content = CHARACTER_SPLITTER.split_text(doc_content)
                        documents = [
                            Document(
                                id=f"{doc_id}",
                                page_content=chunk,
                                metadata={"source": link},
                            )
                            for doc_id, chunk in enumerate(split_doc_content)
                        ]
                        self.in_memory_vectorstore.add_documents(documents=documents)
                        retriever = self.in_memory_vectorstore.as_retriever(
                            search_kwargs={"k": 3}
                        )
                        retrieved_docs = retriever.invoke(query_text)
                        doc_content = "\n\n".join(
                            [doc.page_content for doc in retrieved_docs]
                        )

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
        *,
        raise_errors: bool = False,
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
            raise_errors: bool
                If True, a ``SearchAPIError`` (the search service refused the
                request, e.g. an invalid key or no credits left) stops
                :meth:`retrieve_all`: the items still queued are cancelled and
                the error is re-raised. Default False: the item is logged and
                skipped, like any other retrieval error. Other retrieval errors
                (network failures, unreadable pages) are always skipped.
        """
        self.retriever = retriever
        self.context_summarizer = context_summarizer
        self.num_workers = num_workers
        self.per_atom_timeout = per_atom_timeout
        self.raise_errors = raise_errors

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
        ones still searching skip their summaries. The same happens for a
        ``SearchAPIError`` when this retriever was created with
        ``raise_errors=True``.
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
                        if self.raise_errors and isinstance(e, SearchAPIError):
                            # The search service refused the request; without
                            # raise mode this item would silently get no evidence.
                            stop.set()
                            executor.shutdown(wait=False, cancel_futures=True)
                            raise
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
