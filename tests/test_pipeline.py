from pathlib import Path

from src.crawler import clean_html, load_local_pages
from src.matchers import BM25Matcher, KeywordMatcher, TfidfMatcher

DATA = Path(__file__).resolve().parent.parent / "data"


def test_boilerplate_removed():
    title, text = clean_html(
        "<html><head><title>T</title></head><body><nav>MENU</nav>"
        "<div class='cookie-banner'>COOKIES</div><article>Real content here</article>"
        "<footer>FOOT</footer></body></html>"
    )
    assert title == "T"
    assert text == "Real content here"


def test_matchers_rank_relevant_page_first():
    docs = ["Marathon running shoes with cushioning", "Apple pie recipe with cinnamon", "Cashback credit cards"]
    query = "lightweight running shoes for marathon"
    for matcher in (TfidfMatcher(), BM25Matcher(), KeywordMatcher()):
        assert matcher.score(query, docs).argmax() == 0


def test_fuzzy_keyword_tolerates_typos():
    scores = KeywordMatcher().score("x", ["I love the macbok laptop", "nothing relevant"], keywords=["macbook"])
    assert scores[0] > scores[1]


def test_sample_pages_load():
    pages = load_local_pages(DATA / "sample_pages")
    assert len(pages) == 16
    assert all("Copyright" not in p.text for p in pages)
