"""AdRelevance: crawl web pages and match them to ad-campaign descriptions.

Usage
  python main.py evaluate                         # benchmark all matchers on the bundled sample data
  python main.py match --campaign c2 --top 5      # rank pages for a bundled campaign
  python main.py match --text "running shoes for marathons" --keywords "running shoes,marathon"
  python main.py crawl --urls https://example.com --out data/crawled      # download + clean live pages
  python main.py match --pages data/crawled --text "your campaign text"   # match crawled pages
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from src.crawler import crawl_url, load_local_pages, save_pages
from src.evaluate import evaluate, format_table, load_eval_data, rank_documents
from src.matchers import build_matchers

DATA = Path(__file__).parent / "data"


def cmd_evaluate(args):
    pages = load_local_pages(args.pages)
    campaigns, labels = load_eval_data(DATA)
    matchers = build_matchers(use_embeddings=not args.no_embeddings)
    summary, failures = evaluate(matchers, campaigns, labels, pages, k=args.k)

    print(f"\nEvaluated {len(matchers)} matchers on {len(pages)} pages and {len(campaigns)} campaigns (k={args.k})\n")
    print(format_table(summary, args.k))

    print("\nFailure analysis (where each approach goes wrong):")
    for name, items in failures.items():
        print(f"\n  [{name}] {len(items)} errors")
        for campaign_id, page_id, reason in items[:6]:
            print(f"    {campaign_id}: {page_id} -> {reason}")

    if args.save:
        out = Path("results")
        out.mkdir(exist_ok=True)
        (out / "evaluation.json").write_text(json.dumps({"summary": summary, "failures": failures}, indent=2))
        print("\nSaved results/evaluation.json")


def cmd_match(args):
    pages = load_local_pages(args.pages)
    matchers = build_matchers(use_embeddings=not args.no_embeddings)
    matcher = matchers.get(args.method)
    if matcher is None:
        raise SystemExit(f"Method '{args.method}' not available. Choose from: {', '.join(matchers)}")

    if args.campaign:
        campaigns, _ = load_eval_data(DATA)
        campaign = next((c for c in campaigns if c["id"] == args.campaign), None)
        if campaign is None:
            raise SystemExit("Unknown campaign id. See data/campaigns.json")
    else:
        if not args.text:
            raise SystemExit("Provide --campaign <id> or --text '<campaign description>'")
        keywords = [k.strip() for k in args.keywords.split(",")] if args.keywords else None
        campaign = {"id": "custom", "description": args.text, "keywords": keywords}

    print(f"Campaign: {campaign['description']}\nMethod: {args.method}\n")
    titles = {p.page_id: p.title for p in pages}
    for rank, (page_id, score) in enumerate(rank_documents(matcher, campaign, pages)[: args.top], start=1):
        print(f"{rank:>2}. {score:6.3f}  {titles[page_id]}  [{page_id}]")


def cmd_crawl(args):
    pages = []
    for url in args.urls:
        try:
            page = crawl_url(url, js=args.js)
            pages.append(page)
            print(f"OK   {url}  ({len(page.text.split())} words)")
        except Exception as exc:
            print(f"FAIL {url}  {exc}")
    save_pages(pages, args.out)
    print(f"Saved {len(pages)} pages to {args.out}")


def build_parser():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)

    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--pages", default=str(DATA / "sample_pages"), help="folder of .html or .json pages")
    common.add_argument("--no-embeddings", action="store_true", help="skip the sentence-transformers matcher")

    ev = sub.add_parser("evaluate", parents=[common], help="benchmark matchers on labelled data")
    ev.add_argument("--k", type=int, default=2)
    ev.add_argument("--save", action="store_true", help="write results/evaluation.json")
    ev.set_defaults(func=cmd_evaluate)

    mt = sub.add_parser("match", parents=[common], help="rank pages for a campaign")
    mt.add_argument("--campaign", help="campaign id from data/campaigns.json")
    mt.add_argument("--text", help="custom campaign description")
    mt.add_argument("--keywords", help="comma-separated campaign keywords")
    mt.add_argument("--method", default="hybrid")
    mt.add_argument("--top", type=int, default=5)
    mt.set_defaults(func=cmd_match)

    cr = sub.add_parser("crawl", help="download and clean live web pages")
    cr.add_argument("--urls", nargs="+", required=True)
    cr.add_argument("--out", default="data/crawled")
    cr.add_argument("--js", action="store_true", help="render JavaScript with Playwright")
    cr.set_defaults(func=cmd_crawl)
    return parser


if __name__ == "__main__":
    args = build_parser().parse_args()
    args.func(args)
