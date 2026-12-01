# AdRelevance: Web Content Relevance Matcher for Ad Campaigns

Crawl web pages, clean them into structured text, and measure **how relevant each page is to an
advertising campaign**. The project compares several relevance techniques side by side and
evaluates them on labelled data with precision, recall, F1 and ranking metrics, including a
failure analysis that shows where each approach goes wrong.

Built for a digital-advertising use case: deciding which web pages are a good contextual fit for a campaign.

## Features

| Area | What it does |
|------|--------------|
| Crawling | `requests` + BeautifulSoup HTML parsing, boilerplate removal (nav, footer, ads, cookie banners), optional JavaScript-rendered pages via Playwright |
| Lexical matching | TF-IDF cosine similarity and BM25 (implemented from scratch) |
| Keyword matching | Exact, multi-word and typo-tolerant fuzzy keyword/entity matching |
| Semantic matching | Sentence embeddings with cosine similarity (optional `sentence-transformers`) |
| Hybrid ranking | Weighted blend of min-max-normalised signals from all matchers |
| Evaluation | Precision@k, Recall@k, F1@k, MRR, MAP, nDCG@k, plus per-method failure analysis |

## Quick start

```bash
# 1. (optional) create a virtual environment
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate

# 2. install dependencies
pip install -r requirements.txt

# 3. benchmark every matcher on the bundled sample data (works offline)
python main.py evaluate --no-embeddings

# 4. rank pages for a bundled campaign
python main.py match --campaign c1 --top 5 --no-embeddings

# 5. try your own campaign text
python main.py match --text "Affordable cashback credit cards" --keywords "cashback,credit card" --no-embeddings
```

### Enable semantic embeddings (recommended)

```bash
pip install sentence-transformers
python main.py evaluate        # now also evaluates the embedding matcher
```

The first run downloads the `all-MiniLM-L6-v2` model (about 90 MB). The embedding matcher helps most on
paraphrased campaigns (c6 and c7 in the sample data), where lexical methods share almost no words with the right pages.

### Crawl live pages

```bash
python main.py crawl --urls https://en.wikipedia.org/wiki/Running https://en.wikipedia.org/wiki/Electric_car --out data/crawled
python main.py match --pages data/crawled --text "electric cars and charging" --keywords "electric car,charging" --top 5
```

Add `--js` for JavaScript-heavy sites (needs `pip install playwright && playwright install chromium`).
Respect each site's robots.txt and terms of service when crawling.

## Project structure

```
adrelevance/
├── main.py              # command line interface (evaluate / match / crawl)
├── requirements.txt
├── src/
│   ├── crawler.py       # fetching, HTML parsing, boilerplate removal
│   ├── matchers.py      # TF-IDF, BM25, keyword/fuzzy, embeddings, hybrid
│   ├── metrics.py       # precision, recall, F1, MRR, MAP, nDCG
│   └── evaluate.py      # benchmark runner and failure analysis
├── data/
│   ├── sample_pages/    # 16 HTML pages incl. deliberate traps (apple pie, jaguar the animal)
│   ├── campaigns.json   # 7 campaign descriptions + keywords
│   └── labels.json      # ground-truth relevant pages per campaign
└── tests/               # pytest unit tests
```

## Sample results (k=2, lexical matchers only)

Run `python main.py evaluate --no-embeddings` to reproduce. Your numbers should match these:

| Method | P@2 | R@2 | F1@2 | MRR | nDCG@2 |
|--------|-----|-----|------|-----|--------|
| TF-IDF | 0.857 | 0.929 | 0.881 | 0.929 | 0.892 |
| BM25 | 0.857 | 0.929 | 0.881 | 0.857 | 0.860 |
| Hybrid (TF-IDF + BM25 + keyword) | 0.857 | 0.929 | 0.881 | 0.857 | 0.860 |
| Keyword/fuzzy | 0.714 | 0.714 | 0.714 | 0.740 | 0.714 |

### Findings

- Lexical methods rank well when campaign and page share vocabulary (c1 to c5), even with traps such as an
  apple pie page for a MacBook campaign.
- **They fail on paraphrased campaigns.** For c6 ("zero emission cars"), the home EV charging page ranks 11th
  because it never uses those words. This is the case for semantic embeddings.
- Keyword matching is the weakest alone: short keywords match unrelated pages and it does not weigh term importance.
- With a larger labelled set, tune the hybrid weights (or train a learning-to-rank model or add a cross-encoder re-ranker).

## Run the tests

```bash
pytest -q
```

## Ideas to extend

- Add the embedding matcher results and a cross-encoder re-ranker (`cross-encoder/ms-marco-MiniLM-L-6-v2`)
- Use an LLM to judge relevance and compare its judgements with human labels
- Tune hybrid weights with a grid search on a held-out set of campaigns
- Add a Streamlit UI for entering a campaign and a list of URLs

## License

MIT
