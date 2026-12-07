"""Lightweight academic paper search for evolution guidance.

Searches arXiv, Semantic Scholar, and the web for papers relevant to the
current evolution trajectory. Optional LLM analysis extracts insights
for the evolution wiki or standalone exploration directions.

Uses only stdlib (urllib, xml, json) — zero extra dependencies.

Public API
----------
- ``search_papers(query, max_papers, sources, s2_api_key)``
  → ``list[dict]`` of paper metadata
- ``async_search_papers(query, callback, ...)``
  → fires search in a background thread for the evolution runner
- ``analyse_papers_with_llm(papers, llm_query_fn, ...)``
  → ``list[dict]`` of paper analyses for the wiki
- ``extract_directions_from_papers(papers, meta_summary, task_description, llm_query_fn)``
  → ``list[str]`` of exploration directions
- ``async_search_and_extract(...)``
  → fires search in a background thread, returns a ``threading.Thread``
"""

from __future__ import annotations

import json
import logging
import re
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET
from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import Any, Callable, Dict, List, Optional, Sequence

from prompts import PAPER_ANALYSIS_SYSTEM_MSG, PAPER_ANALYSIS_USER_MSG

logger = logging.getLogger(__name__)

# ── Rate limiting ────────────────────────────────────────────────────
_ARXIV_RATE_LIMIT_SEC = 3.1
_S2_RATE_LIMIT_SEC = 1.5
_HTTP_TIMEOUT_SEC = 30
# Generous retries since web search runs in a background thread and
# does not block evolution.  Exponential back-off keeps total wait
# reasonable while giving rate-limited APIs time to recover.
_MAX_RETRIES = 5

# ── arXiv API ────────────────────────────────────────────────────────

_ARXIV_BASE_URL = "https://export.arxiv.org/api/query"
_ARXIV_NS = {"atom": "http://www.w3.org/2005/Atom"}


def _search_arxiv(query: str, limit: int = 5) -> List[Dict[str, Any]]:
    """Search arXiv for papers matching the query.

    Returns a list of dicts with keys: title, authors, year, abstract,
    arxiv_id, url, source.
    """
    params = urllib.parse.urlencode({
        "search_query": f"all:{query}",
        "start": 0,
        "max_results": min(limit, 20),
        "sortBy": "relevance",
        "sortOrder": "descending",
    })
    url = f"{_ARXIV_BASE_URL}?{params}"

    papers = []
    for attempt in range(_MAX_RETRIES + 1):
        try:
            req = urllib.request.Request(url)
            req.add_header("User-Agent", "ShinkaEvolve/1.0")
            with urllib.request.urlopen(req, timeout=_HTTP_TIMEOUT_SEC) as resp:
                xml_data = resp.read().decode("utf-8")

            root = ET.fromstring(xml_data)
            for entry in root.findall("atom:entry", _ARXIV_NS):
                title_el = entry.find("atom:title", _ARXIV_NS)
                summary_el = entry.find("atom:summary", _ARXIV_NS)
                published_el = entry.find("atom:published", _ARXIV_NS)
                arxiv_id_el = entry.find("atom:id", _ARXIV_NS)

                title = (title_el.text or "").strip().replace("\n", " ")
                abstract = (summary_el.text or "").strip().replace("\n", " ")
                arxiv_url = (arxiv_id_el.text or "").strip()

                # Extract arXiv ID from URL
                arxiv_id = ""
                if arxiv_url:
                    match = re.search(r"(\d{4}\.\d{4,5})(v\d+)?$", arxiv_url)
                    if match:
                        arxiv_id = match.group(1)

                # Extract year from published date
                year = 0
                if published_el is not None and published_el.text:
                    year_match = re.match(r"(\d{4})", published_el.text)
                    if year_match:
                        year = int(year_match.group(1))

                # Extract authors
                authors = []
                for author_el in entry.findall("atom:author", _ARXIV_NS):
                    name_el = author_el.find("atom:name", _ARXIV_NS)
                    if name_el is not None and name_el.text:
                        authors.append(name_el.text.strip())

                if title:
                    papers.append({
                        "title": title,
                        "authors": authors,
                        "year": year,
                        "abstract": abstract,
                        "arxiv_id": arxiv_id,
                        "url": arxiv_url,
                        "source": "arxiv",
                    })

            logger.info("arXiv returned %d papers for %r", len(papers), query)
            break

        except (urllib.error.URLError, urllib.error.HTTPError, ET.ParseError) as exc:
            if attempt < _MAX_RETRIES:
                # Exponential back-off: 5, 15, 30, 60, 90 seconds
                wait = min(5 * (2 ** attempt), 90)
                logger.warning(
                    "arXiv search attempt %d/%d failed (%s), retrying in %ds",
                    attempt + 1, _MAX_RETRIES + 1, exc, wait,
                )
                time.sleep(wait)
            else:
                logger.warning("arXiv search failed after %d attempts: %s", _MAX_RETRIES + 1, exc)

    return papers[:limit]


# ── Semantic Scholar API ─────────────────────────────────────────────

_S2_BASE_URL = "https://api.semanticscholar.org/graph/v1/paper/search"
_S2_FIELDS = "paperId,title,abstract,year,venue,citationCount,authors,url"


def _search_semantic_scholar(
    query: str,
    limit: int = 5,
    api_key: str = "",
) -> List[Dict[str, Any]]:
    """Search Semantic Scholar for papers matching the query.

    Returns a list of dicts with keys: title, authors, year, abstract,
    citation_count, url, source.
    """
    params = urllib.parse.urlencode({
        "query": query,
        "limit": min(limit, 20),
        "fields": _S2_FIELDS,
    })
    url = f"{_S2_BASE_URL}?{params}"

    papers = []
    for attempt in range(_MAX_RETRIES + 1):
        try:
            req = urllib.request.Request(url)
            req.add_header("User-Agent", "ShinkaEvolve/1.0")
            if api_key:
                req.add_header("x-api-key", api_key)

            with urllib.request.urlopen(req, timeout=_HTTP_TIMEOUT_SEC) as resp:
                data = json.loads(resp.read().decode("utf-8"))

            for item in data.get("data", []):
                title = (item.get("title") or "").strip()
                abstract = (item.get("abstract") or "").strip()
                authors = [
                    a.get("name", "")
                    for a in (item.get("authors") or [])
                    if a.get("name")
                ]

                if title:
                    papers.append({
                        "title": title,
                        "authors": authors,
                        "year": item.get("year", 0) or 0,
                        "abstract": abstract,
                        "citation_count": item.get("citationCount", 0) or 0,
                        "url": item.get("url", ""),
                        "source": "semantic_scholar",
                    })

            logger.info(
                "Semantic Scholar returned %d papers for %r",
                len(papers), query,
            )
            break

        except urllib.error.HTTPError as exc:
            if exc.code == 429:
                # Exponential back-off for rate limiting: 10, 20, 40, 60, 90s
                wait = min(10 * (2 ** attempt), 90)
                logger.warning(
                    "S2 rate limited (429), attempt %d/%d, retrying in %ds",
                    attempt + 1, _MAX_RETRIES + 1, wait,
                )
                time.sleep(wait)
            elif attempt < _MAX_RETRIES:
                wait = min(5 * (2 ** attempt), 90)
                logger.warning(
                    "S2 search attempt %d/%d failed (%s), retrying in %ds",
                    attempt + 1, _MAX_RETRIES + 1, exc, wait,
                )
                time.sleep(wait)
            else:
                logger.warning(
                    "S2 search failed after %d attempts: %s",
                    _MAX_RETRIES + 1, exc,
                )
        except (urllib.error.URLError, json.JSONDecodeError) as exc:
            if attempt < _MAX_RETRIES:
                wait = min(5 * (2 ** attempt), 90)
                logger.warning(
                    "S2 search attempt %d/%d failed (%s), retrying in %ds",
                    attempt + 1, _MAX_RETRIES + 1, exc, wait,
                )
                time.sleep(wait)
            else:
                logger.warning(
                    "S2 search failed after %d attempts: %s",
                    _MAX_RETRIES + 1, exc,
                )

    return papers[:limit]


# ── Web page content fetching ────────────────────────────────────────

_FULLTEXT_MAX_CHARS = 12000  # keep full text within LLM context budget

def _fetch_webpage_content(url: str) -> str:
    """Fetch a web page and extract readable text content.

    Uses a simple HTML tag stripping approach (stdlib only) to
    extract text from ``<p>``, ``<article>``, ``<section>``, ``<li>``,
    ``<h1>``–``<h6>`` tags.  Falls back to full tag-stripped text if
    structured extraction yields too little.

    Returns
    -------
    str
        Extracted text content, truncated to ``_FULLTEXT_MAX_CHARS``.
        Empty string on failure.
    """
    try:
        req = urllib.request.Request(url)
        req.add_header("User-Agent", "ShinkaEvolve/1.0 (research-bot)")
        req.add_header("Accept", "text/html,application/xhtml+xml")
        with urllib.request.urlopen(req, timeout=_HTTP_TIMEOUT_SEC) as resp:
            html = resp.read().decode("utf-8", errors="replace")
    except Exception as exc:
        logger.debug("Failed to fetch %s: %s", url[:80], exc)
        return ""

    return _extract_text_from_html(html)


def _extract_text_from_html(html: str) -> str:
    """Extract readable text from raw HTML using stdlib only."""
    # Remove script, style, nav, footer, header tags and content
    for tag in ("script", "style", "nav", "footer", "header", "noscript"):
        html = re.sub(
            rf"<{tag}[^>]*>.*?</{tag}>", "", html,
            flags=re.DOTALL | re.IGNORECASE,
        )

    # Try structured extraction: <p>, <article>, <section>, <li>, <h*>
    content_tags = re.findall(
        r"<(?:p|article|section|li|h[1-6]|dd|dt|blockquote)"
        r"[^>]*>(.*?)</(?:p|article|section|li|h[1-6]|dd|dt|blockquote)>",
        html,
        flags=re.DOTALL | re.IGNORECASE,
    )

    if content_tags:
        raw_text = "\n".join(content_tags)
    else:
        raw_text = html

    # Strip remaining HTML tags
    text = re.sub(r"<[^>]+>", " ", raw_text)
    # Collapse whitespace
    text = re.sub(r"\s+", " ", text).strip()
    # Decode common HTML entities
    for entity, char in (
        ("&amp;", "&"), ("&lt;", "<"), ("&gt;", ">"),
        ("&quot;", '"'), ("&nbsp;", " "), ("&#39;", "'"),
    ):
        text = text.replace(entity, char)

    return text[:_FULLTEXT_MAX_CHARS]


def _fetch_arxiv_fulltext(arxiv_id: str) -> str:
    """Fetch the HTML full text of an arXiv paper.

    arXiv provides HTML versions for papers since ~2023 at
    ``https://arxiv.org/html/{arxiv_id}``.  Falls back to the
    abstract page if HTML is unavailable.

    Parameters
    ----------
    arxiv_id : str
        arXiv paper ID (e.g. ``"2301.12345"``).

    Returns
    -------
    str
        Paper full text (truncated to ``_FULLTEXT_MAX_CHARS``),
        or empty string on failure.
    """
    if not arxiv_id:
        return ""

    # Try HTML version first (available for most recent papers)
    html_url = f"https://arxiv.org/html/{arxiv_id}"
    text = _fetch_webpage_content(html_url)

    if len(text) > 500:
        logger.info(
            "Fetched arXiv HTML full text for %s (%d chars)",
            arxiv_id, len(text),
        )
        return text

    # Fallback: abstract page (always available)
    abs_url = f"https://arxiv.org/abs/{arxiv_id}"
    text = _fetch_webpage_content(abs_url)
    if text:
        logger.info(
            "Fetched arXiv abstract page for %s (%d chars)",
            arxiv_id, len(text),
        )
    return text


def fetch_fulltext_for_papers(
    papers: List[Dict[str, Any]],
) -> List[Dict[str, Any]]:
    """Enrich paper dicts with a ``full_text`` field.

    For arXiv papers, fetches HTML full text via ``_fetch_arxiv_fulltext``.
    For papers with a URL, attempts generic web page extraction.
    Modifies papers in-place and returns the same list.

    A small delay is inserted between fetches to be polite to servers.
    """
    for paper in papers:
        arxiv_id = paper.get("arxiv_id", "")
        url = paper.get("url", "")

        full_text = ""
        if arxiv_id:
            full_text = _fetch_arxiv_fulltext(arxiv_id)
            time.sleep(_ARXIV_RATE_LIMIT_SEC)
        elif url and "arxiv.org" in url:
            # Extract arxiv_id from URL
            match = re.search(r"(\d{4}\.\d{4,5})", url)
            if match:
                full_text = _fetch_arxiv_fulltext(match.group(1))
                time.sleep(_ARXIV_RATE_LIMIT_SEC)
        elif url:
            full_text = _fetch_webpage_content(url)
            time.sleep(1.0)  # polite delay for generic URLs

        paper["full_text"] = full_text

    fetched_count = sum(
        1 for p in papers if len(p.get("full_text", "")) > 200
    )
    logger.info(
        "Full text fetched for %d/%d papers",
        fetched_count, len(papers),
    )
    return papers


# ── DuckDuckGo web search ────────────────────────────────────────────

_DDG_URL = "https://html.duckduckgo.com/html/"
_DDG_RATE_LIMIT_SEC = 2.0

def _search_duckduckgo(
    query: str, limit: int = 5
) -> List[Dict[str, Any]]:
    """Search DuckDuckGo for web pages (blogs, docs, etc.).

    Uses the DuckDuckGo HTML endpoint (no API key required).
    Returns results in the same dict format as paper searches
    for unified processing.

    Returns
    -------
    list[dict]
        Dicts with keys: title, url, abstract (snippet), source.
    """
    params = urllib.parse.urlencode({"q": query})
    url = f"{_DDG_URL}?{params}"

    results: List[Dict[str, Any]] = []
    for attempt in range(_MAX_RETRIES + 1):
        try:
            req = urllib.request.Request(url, method="GET")
            req.add_header(
                "User-Agent",
                "Mozilla/5.0 (compatible; ShinkaEvolve/1.0)",
            )
            with urllib.request.urlopen(
                req, timeout=_HTTP_TIMEOUT_SEC
            ) as resp:
                html = resp.read().decode("utf-8", errors="replace")

            # Parse DuckDuckGo HTML results
            # Each result is in <div class="result__body">
            result_blocks = re.findall(
                r'<a[^>]*class="result__a"[^>]*href="([^"]*)"[^>]*>'
                r"(.*?)</a>.*?"
                r'<a[^>]*class="result__snippet"[^>]*>(.*?)</a>',
                html,
                flags=re.DOTALL,
            )

            for href, raw_title, raw_snippet in result_blocks[:limit]:
                title = re.sub(r"<[^>]+>", "", raw_title).strip()
                snippet = re.sub(r"<[^>]+>", "", raw_snippet).strip()
                # DDG wraps URLs in a redirect; extract actual URL
                actual_url = href
                redirect_match = re.search(
                    r"uddg=([^&]+)", href
                )
                if redirect_match:
                    actual_url = urllib.parse.unquote(
                        redirect_match.group(1)
                    )

                if title and actual_url:
                    results.append({
                        "title": title,
                        "authors": [],
                        "year": 0,
                        "abstract": snippet,
                        "url": actual_url,
                        "source": "web",
                    })

            logger.info(
                "DuckDuckGo returned %d results for %r",
                len(results), query,
            )
            break

        except (urllib.error.URLError, urllib.error.HTTPError) as exc:
            if attempt < _MAX_RETRIES:
                wait = min(5 * (2 ** attempt), 60)
                logger.warning(
                    "DDG search attempt %d/%d failed (%s), "
                    "retrying in %ds",
                    attempt + 1, _MAX_RETRIES + 1, exc, wait,
                )
                time.sleep(wait)
            else:
                logger.warning(
                    "DDG search failed after %d attempts: %s",
                    _MAX_RETRIES + 1, exc,
                )

    return results[:limit]


# ── Unified search ───────────────────────────────────────────────────

def search_papers(
    query: str,
    max_papers: int = 5,
    sources: Sequence[str] = ("arxiv", "semantic_scholar"),
    s2_api_key: str = "",
    exclude_titles: Optional[List[str]] = None,
    fetch_fulltext: bool = True,
) -> List[Dict[str, Any]]:
    """Search multiple academic and web sources for papers/articles.

    Parameters
    ----------
    query : str
        Free-text search query.
    max_papers : int
        Maximum papers per source.
    sources : sequence of str
        Which backends to query.  Supported values:
        ``"arxiv"``, ``"semantic_scholar"`` (or ``"s2"``), ``"web"``.
    s2_api_key : str
        Optional Semantic Scholar API key.
    exclude_titles : list[str], optional
        Lowercase titles of papers already seen in previous searches.
        Papers matching these (by fuzzy title similarity > 0.8) will
        be excluded from the results.
    fetch_fulltext : bool
        If True (default), attempt to fetch full text content for
        each paper/article after search.

    Returns
    -------
    list[dict]
        Paper metadata dicts, deduplicated by title similarity.
        When ``fetch_fulltext`` is True, each dict includes a
        ``full_text`` key with the extracted content.
    """
    all_papers: List[Dict[str, Any]] = []
    previously_seen = [t.lower() for t in (exclude_titles or [])]

    def _run_source(src: str) -> List[Dict[str, Any]]:
        """Search a single source (runs in its own thread)."""
        src_lower = src.lower().replace("-", "_").replace(" ", "_")
        if src_lower == "arxiv":
            papers = _search_arxiv(query, limit=max_papers)
            time.sleep(_ARXIV_RATE_LIMIT_SEC)
            return papers
        elif src_lower in ("semantic_scholar", "s2"):
            papers = _search_semantic_scholar(
                query, limit=max_papers, api_key=s2_api_key,
            )
            time.sleep(_S2_RATE_LIMIT_SEC)
            return papers
        elif src_lower == "web":
            results = _search_duckduckgo(query, limit=max_papers)
            time.sleep(_DDG_RATE_LIMIT_SEC)
            return results
        else:
            logger.warning("Unknown search source: %s (skipped)", src)
            return []

    # Search all sources in parallel so a slow/failing source
    # (e.g. DuckDuckGo timing out) does not block the others.
    with ThreadPoolExecutor(max_workers=len(sources)) as executor:
        future_to_source = {
            executor.submit(_run_source, src): src for src in sources
        }
        for future in as_completed(future_to_source):
            src_name = future_to_source[future]
            try:
                papers = future.result()
                all_papers.extend(papers)
                logger.info(
                    "Search source %s returned %d results",
                    src_name, len(papers),
                )
            except Exception as exc:
                logger.warning("Search source %s failed: %s", src_name, exc)

    # Deduplicate by fuzzy title match (within this search AND
    # against previously seen papers from earlier searches)
    seen_titles: List[str] = list(previously_seen)
    unique_papers: List[Dict[str, Any]] = []
    excluded_count = 0
    for paper in all_papers:
        title_lower = paper["title"].lower()
        is_dup = any(
            _title_similarity(title_lower, seen) > 0.8
            for seen in seen_titles
        )
        if not is_dup:
            seen_titles.append(title_lower)
            unique_papers.append(paper)
        elif title_lower not in previously_seen:
            # Duplicate within this search (not cross-search)
            pass
        else:
            excluded_count += 1

    if excluded_count > 0:
        logger.info(
            "Web search: excluded %d papers already seen in previous searches",
            excluded_count,
        )
    logger.info(
        "Web search: %d unique papers from %d total across %s",
        len(unique_papers), len(all_papers), list(sources),
    )

    # Fetch full text content for each paper/article
    if fetch_fulltext and unique_papers:
        fetch_fulltext_for_papers(unique_papers)

    return unique_papers


def _title_similarity(title_a: str, title_b: str) -> float:
    """Compute word-level Jaccard similarity between two titles."""
    words_a = set(title_a.split())
    words_b = set(title_b.split())
    if not words_a or not words_b:
        return 0.0
    intersection = words_a & words_b
    union = words_a | words_b
    return len(intersection) / len(union)


# ── LLM-based direction extraction ──────────────────────────────────

def extract_directions_from_papers(
    papers: List[Dict[str, Any]],
    meta_summary: str,
    task_description: str,
    llm_query_fn: Callable[..., str],
) -> List[str]:
    """Use LLM to extract exploration directions from paper abstracts.

    Parameters
    ----------
    papers : list[dict]
        Paper metadata from ``search_papers``.
    meta_summary : str
        Current evolution trajectory summary (for context).
    task_description : str
        Description of the optimization task.
    llm_query_fn : callable
        Function with signature ``(msg, system_msg) -> str``.

    Returns
    -------
    list[str]
        Extracted exploration directions.
    """
    if not papers:
        return []

    paper_summaries = []
    for i, paper in enumerate(papers[:10], 1):
        authors_str = ", ".join(paper.get("authors", [])[:3])
        if len(paper.get("authors", [])) > 3:
            authors_str += " et al."
        paper_summaries.append(
            f"{i}. **{paper['title']}** ({paper.get('year', '?')}, "
            f"{authors_str})\n"
            f"   Abstract: {paper.get('abstract', 'N/A')}"
        )

    papers_text = "\n\n".join(paper_summaries)

    system_msg = (
        "You are a research advisor helping an automated algorithm "
        "evolution system discover new optimization directions by "
        "analyzing recent academic literature."
    )

    user_msg = (
        f"## Task Context\n"
        f"{task_description}\n\n"
        f"## Current Evolution Status\n"
        f"{meta_summary}\n\n"
        f"## Recent Relevant Papers\n"
        f"{papers_text}\n\n"
        f"## Instructions\n"
        f"Based on the papers above and the current evolution status, "
        f"propose 2-3 NEW exploration directions that:\n"
        f"1. Are inspired by techniques/ideas from the papers\n"
        f"2. Are applicable to the current optimization task\n"
        f"3. Have NOT been tried in the evolution so far\n"
        f"4. Are specific and actionable (not generic advice)\n\n"
        f"For each direction, start with a citation of the paper(s) that "
        f"inspired it in the format: [Paper Title (Year, First Author)]. "
        f"Then describe the direction in 2-3 sentences.\n\n"
        f"Format each direction as a single paragraph. "
        f"Separate directions with blank lines. Do NOT number them or "
        f"use bullet points — just plain paragraphs."
    )

    try:
        response = llm_query_fn(msg=user_msg, system_msg=system_msg)
        directions = _parse_directions(response)
        logger.info(
            "Extracted %d exploration directions from %d papers",
            len(directions), len(papers),
        )
        return directions
    except Exception as exc:
        logger.warning("Failed to extract directions from papers: %s", exc)
        return []


def _parse_directions(response: str) -> List[str]:
    """Parse LLM response into individual direction strings.

    Expects paragraphs separated by blank lines.
    """
    if not response:
        return []

    # Split by double newlines (paragraph breaks)
    paragraphs = re.split(r"\n\s*\n", response.strip())
    directions = []
    for paragraph in paragraphs:
        cleaned = paragraph.strip()
        # Skip very short or header-like lines
        if len(cleaned) < 30:
            continue
        # Remove leading numbering/bullets
        cleaned = re.sub(r"^\d+[\.\)]\s*", "", cleaned)
        cleaned = re.sub(r"^[-•*]\s*", "", cleaned)
        if len(cleaned) >= 30:
            directions.append(cleaned)

    return directions


# ── Async wrapper ────────────────────────────────────────────────────

def async_search_and_extract(
    query: str,
    meta_summary: str,
    task_description: str,
    llm_query_fn: Callable[..., str],
    callback: Callable[[List[str]], None],
    max_papers: int = 5,
    sources: Sequence[str] = ("arxiv", "semantic_scholar"),
    s2_api_key: str = "",
    exclude_titles: Optional[List[str]] = None,
) -> threading.Thread:
    """Run web search + direction extraction in a background thread.

    Parameters
    ----------
    query : str
        Search query for academic papers.
    meta_summary : str
        Current evolution trajectory summary.
    task_description : str
        Description of the optimization task.
    llm_query_fn : callable
        LLM query function.
    callback : callable
        Called with the list of extracted directions when done.
    max_papers : int
        Max papers per source.
    sources : sequence of str
        Search sources.
    s2_api_key : str
        Optional S2 API key.
    exclude_titles : list[str], optional
        Lowercase titles of papers already seen in previous searches.

    Returns
    -------
    threading.Thread
        The background thread (already started).
    """
    def _worker():
        try:
            papers = search_papers(
                query=query,
                max_papers=max_papers,
                sources=sources,
                s2_api_key=s2_api_key,
                exclude_titles=exclude_titles,
            )
            if papers:
                directions = extract_directions_from_papers(
                    papers=papers,
                    meta_summary=meta_summary,
                    task_description=task_description,
                    llm_query_fn=llm_query_fn,
                )
                callback(directions, papers)
            else:
                logger.info("Web search returned no papers — skipping direction extraction")
        except Exception as exc:
            logger.warning("Async web search failed: %s", exc)

    thread = threading.Thread(
        target=_worker,
        name="web-search-worker",
        daemon=True,
    )
    thread.start()
    logger.info("Started async web search thread for query: %r", query[:80])
    return thread


def async_search_papers(
    query: str,
    callback: Callable[[Optional[List[Dict[str, Any]]]], None],
    max_papers: int = 5,
    sources: Sequence[str] = ("arxiv", "semantic_scholar"),
    s2_api_key: str = "",
    exclude_titles: Optional[List[str]] = None,
) -> threading.Thread:
    """Search academic papers in a background thread (no LLM extraction).

    Unlike ``async_search_and_extract``, this function does NOT use an
    LLM to extract directions from papers.  The search query is already
    provided by the Exploration LLM, and papers are returned directly
    via the callback for wiki-ification.

    Parameters
    ----------
    query : str
        Academic search query (proposed by the Exploration LLM).
    callback : callable
        Called with the list of retrieved papers when done.
    max_papers : int
        Max papers per source.
    sources : sequence of str
        Search sources (e.g. ``["arxiv", "semantic_scholar"]``).
    s2_api_key : str
        Optional Semantic Scholar API key.
    exclude_titles : list[str], optional
        Lowercase titles of papers already seen in previous searches.

    Returns
    -------
    threading.Thread
        The background thread (already started).
    """
    def _worker():
        try:
            papers = search_papers(
                query=query,
                max_papers=max_papers,
                sources=sources,
                s2_api_key=s2_api_key,
                exclude_titles=exclude_titles,
            )
            if papers:
                logger.info(
                    "Web search found %d papers for query: %r",
                    len(papers), query[:80],
                )
                callback(papers)
            else:
                logger.info(
                    "Web search returned no papers for query: %r",
                    query[:80],
                )
        except Exception as exc:
            logger.warning("Async web search failed: %s", exc)

    thread = threading.Thread(
        target=_worker,
        name="web-search-papers-worker",
        daemon=True,
    )
    thread.start()
    logger.info(
        "Started async paper search thread for query: %r", query[:80],
    )
    return thread


# ── LLM-based deep paper analysis ───────────────────────────────────

def analyse_papers_with_llm(
    papers: List[Dict[str, Any]],
    llm_query_fn: Callable[..., str],
    current_algorithm_description: str = "",
) -> List[Dict[str, str]]:
    """Use LLM to produce a deep analysis of each retrieved paper.

    For each paper, the LLM analyses:
    - **Motivation**: What problem does the paper solve and why?
    - **Core Innovation**: What is the key technical contribution?
    - **Method**: How is the approach implemented (architecture,
      loss, training procedure)?
    - **Relevance**: How could this inform or improve the current
      autobidding algorithm design?

    Parameters
    ----------
    papers : list[dict]
        Paper metadata from ``search_papers`` (must include at least
        ``title`` and ``abstract``).
    llm_query_fn : callable
        Function with signature ``(msg, system_msg) -> str``.
    current_algorithm_description : str
        Description of the current best algorithm being evolved,
        so the LLM can judge relevance.

    Returns
    -------
    list[dict]
        One dict per paper with keys: ``title``, ``motivation``,
        ``core_innovation``, ``method``, ``relevance``,
        ``actionable_ideas``.  Papers that fail analysis are skipped.
    """
    if not papers:
        return []

    system_msg = PAPER_ANALYSIS_SYSTEM_MSG

    algorithm_context = ""
    if current_algorithm_description:
        algorithm_context = (
            f"\n## Current Algorithm Being Evolved\n"
            f"{current_algorithm_description}\n"
        )

    analyses: List[Dict[str, str]] = []

    for paper in papers[:10]:
        title = paper.get("title", "Unknown")
        abstract = paper.get("abstract", "")
        full_text = paper.get("full_text", "")
        authors = ", ".join(paper.get("authors", [])[:5])
        year = paper.get("year", "?")
        url = paper.get("url", "")

        if not abstract and not full_text:
            continue

        # Use full text when available, fallback to abstract
        if full_text and len(full_text) > 500:
            content_section = (
                f"**Full Text** (extracted from paper/webpage):\n"
                f"{full_text}\n"
            )
            content_note = (
                "You have access to the FULL TEXT of this paper. "
                "Extract only the most critical technical details — "
                "do NOT summarise background or related work."
            )
        else:
            content_section = f"**Abstract**:\n{abstract}\n"
            content_note = (
                "Only the abstract is available. Analyse what you "
                "can infer from it."
            )

        user_msg = (
            PAPER_ANALYSIS_USER_MSG
            .replace("{title}", title)
            .replace("{year}", str(year))
            .replace("{content_section}", content_section)
            .replace("{algorithm_context}", algorithm_context)
            .replace("{content_note}", content_note)
        )

        max_analysis_retries = 2
        for analysis_attempt in range(1, max_analysis_retries + 1):
            try:
                response = llm_query_fn(msg=user_msg, system_msg=system_msg)

                analysis = {
                    "title": title,
                    "authors": authors,
                    "year": str(year),
                    "url": url,
                    "motivation": _extract_section(
                        response, "MOTIVATION"
                    ),
                    "core_innovation": _extract_section(
                        response, "CORE_INNOVATION"
                    ),
                    "method": _extract_section(response, "METHOD"),
                    "relevance": _extract_section(
                        response, "RELEVANCE"
                    ),
                    "actionable_ideas": _extract_section(
                        response, "ACTIONABLE_IDEAS"
                    ),
                    "raw_abstract": abstract,
                }

                # Check if LLM returned a meaningful analysis — all
                # sections empty usually indicates a truncated or
                # degraded response (e.g. LLM resource contention).
                meaningful_sections = [
                    analysis["motivation"],
                    analysis["core_innovation"],
                    analysis["method"],
                    analysis["relevance"],
                ]
                if not any(meaningful_sections):
                    if analysis_attempt < max_analysis_retries:
                        import time
                        delay = 30 * analysis_attempt
                        logger.warning(
                            "Paper analysis returned empty for "
                            "'%s' (attempt %d/%d). "
                            "Retrying in %ds...",
                            title[:60], analysis_attempt,
                            max_analysis_retries, delay,
                        )
                        time.sleep(delay)
                        continue
                    else:
                        logger.warning(
                            "Paper analysis still empty for '%s' "
                            "after %d attempts — skipping",
                            title[:60], max_analysis_retries,
                        )
                        break

                analyses.append(analysis)
                logger.info("Analysed paper: %s", title[:80])
                break  # success

            except Exception as exc:
                if analysis_attempt < max_analysis_retries:
                    import time
                    delay = 30 * analysis_attempt
                    logger.warning(
                        "Failed to analyse paper '%s' "
                        "(attempt %d/%d): %s. Retrying in %ds...",
                        title[:60], analysis_attempt,
                        max_analysis_retries, exc, delay,
                    )
                    time.sleep(delay)
                else:
                    logger.warning(
                        "Failed to analyse paper '%s' after %d "
                        "attempts: %s",
                        title[:60], max_analysis_retries, exc,
                    )

    logger.info(
        "Deep analysis completed: %d/%d papers analysed",
        len(analyses), len(papers),
    )
    return analyses


def _extract_section(response: str, tag: str) -> str:
    """Extract content between <TAG> and </TAG> markers, or ## TAG headers.

    Supports both XML-style tags (<TAG>...</TAG>) and Markdown-style
    headers (## Tag) for robustness against LLM output format variations.
    """
    # Try XML-style tags first: <TAG>...</TAG>
    xml_pattern = rf"<{tag}>\s*(.*?)\s*</{tag}>"
    match = re.search(xml_pattern, response, re.DOTALL | re.IGNORECASE)
    if match:
        return match.group(1).strip()

    # Fallback to Markdown-style headers: ## Tag
    md_pattern = rf"##\s*{tag}\s*\n(.*?)(?=\n##\s|\Z)"
    match = re.search(md_pattern, response, re.DOTALL | re.IGNORECASE)
    if match:
        return match.group(1).strip()

    return ""
