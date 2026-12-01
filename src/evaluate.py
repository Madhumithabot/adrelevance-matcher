"""Evaluate matchers on labelled data and analyse where each one fails."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from . import metrics


def rank_documents(matcher, campaign: dict, pages) -> list[tuple[str, float]]:
    docs = [p.title + ". " + p.text for p in pages]
    kwargs = {"keywords": campaign.get("keywords")} if matcher.name in ("keyword", "hybrid") else {}
    scores = matcher.score(campaign["description"], docs, **kwargs)
    order = np.argsort(-scores)
    return [(pages[i].page_id, float(scores[i])) for i in order]


def evaluate(matchers: dict, campaigns: list[dict], labels: dict[str, list[str]], pages, k: int = 3):
    """Return (summary_rows, failures). Metrics are averaged over campaigns."""
    summary, failures = [], {}
    for name, matcher in matchers.items():
        per_metric = {m: [] for m in ("P@k", "R@k", "F1@k", "MRR", "MAP", "nDCG@k")}
        failures[name] = []
        for campaign in campaigns:
            relevant = set(labels[campaign["id"]])
            ranked = [pid for pid, _ in rank_documents(matcher, campaign, pages)]
            per_metric["P@k"].append(metrics.precision_at_k(ranked, relevant, k))
            per_metric["R@k"].append(metrics.recall_at_k(ranked, relevant, k))
            per_metric["F1@k"].append(metrics.f1_at_k(ranked, relevant, k))
            per_metric["MRR"].append(metrics.reciprocal_rank(ranked, relevant))
            per_metric["MAP"].append(metrics.average_precision(ranked, relevant))
            per_metric["nDCG@k"].append(metrics.ndcg_at_k(ranked, relevant, k))
            for pid in ranked[:k]:
                if pid not in relevant:
                    failures[name].append((campaign["id"], pid, "false positive in top-k"))
            for pid in relevant:
                if pid not in ranked[:k]:
                    failures[name].append((campaign["id"], pid, f"missed (rank {ranked.index(pid) + 1})"))
        summary.append({"method": name, **{m: float(np.mean(v)) for m, v in per_metric.items()}})
    return summary, failures


def load_eval_data(data_dir: str | Path):
    data_dir = Path(data_dir)
    campaigns = json.loads((data_dir / "campaigns.json").read_text(encoding="utf-8"))
    labels = json.loads((data_dir / "labels.json").read_text(encoding="utf-8"))
    return campaigns, labels


def format_table(summary: list[dict], k: int) -> str:
    cols = ["P@k", "R@k", "F1@k", "MRR", "MAP", "nDCG@k"]
    header = f"{'method':<11}" + "".join(f"{c.replace('k', str(k)):>9}" for c in cols)
    lines = [header, "-" * len(header)]
    for row in sorted(summary, key=lambda r: -r["nDCG@k"]):
        lines.append(f"{row['method']:<11}" + "".join(f"{row[c]:>9.3f}" for c in cols))
    return "\n".join(lines)
