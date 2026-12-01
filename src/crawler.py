"""Web crawling and content extraction.

Turns raw HTML (from a URL or a local file) into clean, structured text:
  * HTML parsing with BeautifulSoup
  * boilerplate removal (nav, footer, ads, cookie banners, scripts)
  * optional JavaScript-rendered page support through Playwright
"""
from __future__ import annotations

import json
import re
from dataclasses import dataclass, asdict
from pathlib import Path

from bs4 import BeautifulSoup

# Tags that never contain article content.
NOISE_TAGS = ["script", "style", "noscript", "nav", "footer", "header", "aside", "form", "iframe", "svg"]
# Class / id fragments that usually mark boilerplate.
NOISE_HINTS = re.compile(
    r"(cookie|banner|advert|ads?-|sponsor|sidebar|menu|newsletter|popup|modal|share|social|related|breadcrumb|promo)",
    re.I,
)


@dataclass
class Page:
    page_id: str
    url: str
    title: str
    text: str

    def to_dict(self) -> dict:
        return asdict(self)


def _is_noise(tag) -> bool:
    classes = tag.get("class") or []
    attrs = " ".join(classes) + " " + (tag.get("id") or "")
    return bool(NOISE_HINTS.search(attrs))


def clean_html(html: str) -> tuple[str, str]:
    """Return (title, clean_text) from raw HTML."""
    soup = BeautifulSoup(html, "html.parser")
    title = soup.title.get_text(strip=True) if soup.title else ""

    for tag in soup(NOISE_TAGS):
        tag.decompose()
    for tag in soup.find_all(True):
        if tag.attrs is not None and _is_noise(tag):
            tag.decompose()

    # Prefer the main content container when the page has one.
    container = soup.find("article") or soup.find("main") or soup.body or soup
    text = container.get_text(separator=" ")
    text = re.sub(r"\s+", " ", text).strip()
    return title, text


def fetch_html(url: str, js: bool = False, timeout: int = 15) -> str:
    """Download a page. Set js=True to render JavaScript with Playwright."""
    if js:
        try:
            from playwright.sync_api import sync_playwright
        except ImportError as exc:  # pragma: no cover
            raise RuntimeError("Install playwright: pip install playwright && playwright install chromium") from exc
        with sync_playwright() as p:
            browser = p.chromium.launch()
            page = browser.new_page()
            page.goto(url, timeout=timeout * 1000, wait_until="networkidle")
            html = page.content()
            browser.close()
        return html

    import requests

    headers = {"User-Agent": "Mozilla/5.0 (compatible; AdRelevanceBot/1.0)"}
    resp = requests.get(url, headers=headers, timeout=timeout)
    resp.raise_for_status()
    return resp.text


def crawl_url(url: str, js: bool = False) -> Page:
    html = fetch_html(url, js=js)
    title, text = clean_html(html)
    page_id = re.sub(r"[^a-z0-9]+", "-", url.lower()).strip("-")[:60]
    return Page(page_id=page_id, url=url, title=title, text=text)


def load_local_pages(folder: str | Path) -> list[Page]:
    """Load .html files (cleaned) or .json files previously saved by the crawler."""
    folder = Path(folder)
    pages: list[Page] = []
    for path in sorted(folder.glob("*")):
        if path.suffix == ".html":
            title, text = clean_html(path.read_text(encoding="utf-8"))
            pages.append(Page(path.stem, path.name, title, text))
        elif path.suffix == ".json":
            data = json.loads(path.read_text(encoding="utf-8"))
            pages.append(Page(**data))
    return pages


def save_pages(pages: list[Page], out_dir: str | Path) -> None:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    for page in pages:
        (out_dir / f"{page.page_id}.json").write_text(
            json.dumps(page.to_dict(), indent=2, ensure_ascii=False), encoding="utf-8"
        )
