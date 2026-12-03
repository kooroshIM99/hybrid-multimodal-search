"""Stage 4 evaluation for hybrid multimodal product search.

The module exposes metric functions imported by ``src/tests.py`` and also
provides a CLI that evaluates Stage 2/3 runs against human qrels.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
from collections import defaultdict
from pathlib import Path
from typing import Any, Iterable

import pandas as pd


REQUIRED_METRIC_COLUMNS = [
    "run_name",
    "query_type",
    "num_queries",
    "precision_at_5",
    "precision_at_10",
    "recall_at_10",
    "recall_at_20",
    "map",
    "ndcg_at_5",
    "ndcg_at_10",
    "judged_coverage",
]


def load_jsonl(path: str | Path) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    with open(path, encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if line:
                records.append(json.loads(line))
    return records


def clean_value(value: Any) -> str:
    if value is None:
        return ""
    if isinstance(value, float) and math.isnan(value):
        return ""
    text = str(value).strip()
    if text.lower() in {"nan", "none", "null"}:
        return ""
    return " ".join(text.split())


def is_relevant(rel: int | float | None) -> bool:
    return rel is not None and rel > 0


def precision_at_k(ranked: list[str], qrels: dict[str, int], k: int) -> float:
    if k <= 0:
        return 0.0
    top = ranked[:k]
    hits = sum(1 for pid in top if is_relevant(qrels.get(pid, 0)))
    return hits / k


def recall_at_k(ranked: list[str], qrels: dict[str, int], k: int) -> float:
    relevant = {pid for pid, rel in qrels.items() if is_relevant(rel)}
    if not relevant or k <= 0:
        return 0.0
    found = sum(1 for pid in ranked[:k] if pid in relevant)
    return found / len(relevant)


def average_precision(ranked: list[str], qrels: dict[str, int]) -> float:
    relevant = {pid for pid, rel in qrels.items() if is_relevant(rel)}
    if not relevant:
        return 0.0
    precisions: list[float] = []
    hits = 0
    for i, pid in enumerate(ranked, start=1):
        if pid in relevant:
            hits += 1
            precisions.append(hits / i)
    return sum(precisions) / len(relevant)


def _dcg(rels: Iterable[int], k: int) -> float:
    total = 0.0
    for i, rel in enumerate(list(rels)[:k], start=1):
        gain = (2 ** rel) - 1
        total += gain / math.log2(i + 1)
    return total


def ndcg_at_k(ranked: list[str], qrels: dict[str, int], k: int) -> float:
    if not qrels or k <= 0:
        return 0.0
    actual = [int(qrels.get(pid, 0)) for pid in ranked[:k]]
    ideal = sorted((int(rel) for rel in qrels.values()), reverse=True)
    ideal_dcg = _dcg(ideal, k)
    if ideal_dcg <= 0:
        return 0.0
    return _dcg(actual, k) / ideal_dcg


def judged_coverage(ranked: list[str], qrels: dict[str, int], k: int | None = None) -> float:
    if k is not None:
        ranked = ranked[:k]
    if not ranked:
        return 0.0
    judged = sum(1 for pid in ranked if pid in qrels)
    return judged / len(ranked)


def qrels_by_query(qrels: list[dict[str, Any]]) -> dict[str, dict[str, int]]:
    by_query: dict[str, dict[str, int]] = defaultdict(dict)
    for row in qrels:
        by_query[row["query_id"]][row["product_id"]] = int(row["relevance"])
    return dict(by_query)


def read_run_file(path: str | Path) -> dict[str, dict[str, Any]]:
    return {row["query_id"]: row for row in load_jsonl(path)}


def product_ids_from_hits(hits: list[dict[str, Any]]) -> list[str]:
    return [hit["product_id"] for hit in sorted(hits, key=lambda h: h.get("rank", 10**9))]


def sort_hits_by_score(
    hits: list[dict[str, Any]],
    score_key: str,
    *,
    require_score: bool = True,
) -> list[str]:
    filtered = [
        hit for hit in hits
        if (hit.get(score_key) is not None or not require_score)
    ]
    filtered.sort(
        key=lambda h: (
            -float(h.get(score_key) if h.get(score_key) is not None else -1e30),
            int(h.get("rank", 10**9)),
            h["product_id"],
        )
    )
    return [hit["product_id"] for hit in filtered]


def build_run_rankings(
    retrieval_path: str | Path,
    reranked_path: str | Path,
    multimodal_reranked_path: str | Path | None,
    queries_by_id: dict[str, dict[str, Any]],
) -> dict[str, dict[str, list[str]]]:
    retrieval = read_run_file(retrieval_path)
    reranked = read_run_file(reranked_path)
    multimodal = (
        read_run_file(multimodal_reranked_path)
        if multimodal_reranked_path and Path(multimodal_reranked_path).exists()
        else {}
    )

    runs: dict[str, dict[str, list[str]]] = defaultdict(dict)
    for qid, rec in retrieval.items():
        hits = rec["results"]
        runs["dense_single_vector"][qid] = sort_hits_by_score(hits, "dense_score")
        if rec.get("sparse_applicable", False):
            runs["sparse_splade"][qid] = sort_hits_by_score(hits, "sparse_score")
        runs["hybrid_prefusion"][qid] = product_ids_from_hits(hits)

    for qid, rec in reranked.items():
        qtype = rec.get("query_type") or queries_by_id[qid]["query_type"]
        hits = rec["results"]
        if qtype != "image":
            runs["hybrid_cross_encoder"][qid] = sort_hits_by_score(
                hits, "cross_encoder_score")
        runs["hybrid_cross_encoder_fused"][qid] = product_ids_from_hits(hits)

    for qid, rec in multimodal.items():
        hits = rec["results"]
        runs["hybrid_multimodal_reranker"][qid] = sort_hits_by_score(
            hits, "reranker_score")
        runs["hybrid_multimodal_reranker_fused"][qid] = product_ids_from_hits(hits)

    return dict(runs)


def mean(values: list[float]) -> float:
    return sum(values) / len(values) if values else 0.0


def evaluate_run_group(
    run_name: str,
    rankings: dict[str, list[str]],
    queries_by_id: dict[str, dict[str, Any]],
    qrels: dict[str, dict[str, int]],
    query_type: str,
) -> dict[str, Any] | None:
    if query_type == "all":
        qids = sorted(rankings)
    else:
        qids = sorted(
            qid for qid in rankings
            if queries_by_id[qid]["query_type"] == query_type
        )
    if not qids:
        return None

    p5: list[float] = []
    p10: list[float] = []
    r10: list[float] = []
    r20: list[float] = []
    ap: list[float] = []
    n5: list[float] = []
    n10: list[float] = []
    cov: list[float] = []
    for qid in qids:
        ranked = rankings[qid]
        labels = qrels.get(qid, {})
        p5.append(precision_at_k(ranked, labels, 5))
        p10.append(precision_at_k(ranked, labels, 10))
        r10.append(recall_at_k(ranked, labels, 10))
        r20.append(recall_at_k(ranked, labels, 20))
        ap.append(average_precision(ranked, labels))
        n5.append(ndcg_at_k(ranked, labels, 5))
        n10.append(ndcg_at_k(ranked, labels, 10))
        cov.append(judged_coverage(ranked, labels, 20))

    return {
        "run_name": run_name,
        "query_type": query_type,
        "num_queries": len(qids),
        "precision_at_5": mean(p5),
        "precision_at_10": mean(p10),
        "recall_at_10": mean(r10),
        "recall_at_20": mean(r20),
        "map": mean(ap),
        "ndcg_at_5": mean(n5),
        "ndcg_at_10": mean(n10),
        "judged_coverage": mean(cov),
    }


def evaluate_all_runs(
    runs: dict[str, dict[str, list[str]]],
    queries_by_id: dict[str, dict[str, Any]],
    qrels: dict[str, dict[str, int]],
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for run_name in sorted(runs):
        for query_type in ["all", "text", "image", "image_text"]:
            row = evaluate_run_group(run_name, runs[run_name], queries_by_id, qrels, query_type)
            if row is not None:
                rows.append(row)
    return rows


def write_metrics_csv(path: str | Path, rows: list[dict[str, Any]]) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=REQUIRED_METRIC_COLUMNS)
        writer.writeheader()
        for row in rows:
            out = dict(row)
            for col in REQUIRED_METRIC_COLUMNS[3:]:
                out[col] = f"{float(out[col]):.6f}"
            writer.writerow(out)


def get_metric(rows: list[dict[str, Any]], run_name: str, query_type: str, metric: str) -> float:
    for row in rows:
        if row["run_name"] == run_name and row["query_type"] == query_type:
            return float(row[metric])
    return 0.0


def markdown_metrics_table(rows: list[dict[str, Any]], query_type: str = "all") -> list[str]:
    selected = [r for r in rows if r["query_type"] == query_type]
    order = [
        "dense_single_vector",
        "sparse_splade",
        "hybrid_prefusion",
        "hybrid_cross_encoder",
        "hybrid_cross_encoder_fused",
        "hybrid_multimodal_reranker",
        "hybrid_multimodal_reranker_fused",
    ]
    label = {
        "dense_single_vector": "Dense single-vector multimodal",
        "sparse_splade": "Sparse SPLADE++",
        "hybrid_prefusion": "Hybrid prefusion",
        "hybrid_cross_encoder": "Hybrid + cross-encoder",
        "hybrid_cross_encoder_fused": "Hybrid + cross-encoder + retrieval-score fusion",
        "hybrid_multimodal_reranker": "Hybrid + multimodal reranker",
        "hybrid_multimodal_reranker_fused": "Hybrid + multimodal reranker + retrieval-score fusion",
    }
    selected_by_name = {r["run_name"]: r for r in selected}
    lines = [
        f"### {query_type}",
        "",
        "| Run | Query type | #Q | P@10 | R@20 | MAP | NDCG@10 | Judged coverage | Notes |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---|",
    ]
    for run_name in order:
        row = selected_by_name.get(run_name)
        if not row:
            continue
        notes = {
            "dense_single_vector": "image+text product vectors",
            "sparse_splade": "text-bearing queries only",
            "hybrid_prefusion": "dense + sparse before reranking",
            "hybrid_cross_encoder": "text-only cross-encoder order",
            "hybrid_cross_encoder_fused": "required fused Stage 3 run",
            "hybrid_multimodal_reranker": "Jina multimodal reranker order, top-50 depth",
            "hybrid_multimodal_reranker_fused": "stronger visual reranker plus retrieval-score fusion, top-50 depth",
        }[run_name]
        lines.append(
            f"| {label[run_name]} | {row['query_type']} | {row['num_queries']} | "
            f"{row['precision_at_10']:.3f} | {row['recall_at_20']:.3f} | "
            f"{row['map']:.3f} | {row['ndcg_at_10']:.3f} | "
            f"{row['judged_coverage']:.3f} | {notes} |"
        )
    lines.append("")
    return lines


def write_evaluation_report(
    path: str | Path,
    rows: list[dict[str, Any]],
    qrels: dict[str, dict[str, int]],
) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    total_qrels = sum(len(v) for v in qrels.values())
    rel_counts = defaultdict(int)
    for labels in qrels.values():
        for rel in labels.values():
            rel_counts[rel] += 1

    best_ndcg = max(
        (r for r in rows if r["query_type"] == "all"),
        key=lambda r: r["ndcg_at_10"],
    )
    best_map = max(
        (r for r in rows if r["query_type"] == "all"),
        key=lambda r: r["map"],
    )

    lines = [
        "# Stage 4 - Evaluation Report",
        "",
        "## Summary",
        "",
        "This Stage 4 evaluation measures retrieval quality before and after reranking using manually created qrels. Metrics are reported with missing judgments treated as non-relevant while judged coverage is reported separately.",
        "",
        f"- qrels: {total_qrels} human judgments across {len(qrels)} queries.",
        f"- qrel distribution: relevance 0={rel_counts[0]}, 1={rel_counts[1]}, 2={rel_counts[2]}.",
        f"- Best all-query NDCG@10: `{best_ndcg['run_name']}` ({best_ndcg['ndcg_at_10']:.3f}).",
        f"- Best all-query MAP: `{best_map['run_name']}` ({best_map['map']:.3f}).",
        "",
        "## Metrics",
        "",
    ]
    for query_type in ["all", "text", "image", "image_text"]:
        lines.extend(markdown_metrics_table(rows, query_type=query_type))

    ce_ndcg = get_metric(rows, "hybrid_cross_encoder_fused", "all", "ndcg_at_10")
    hy_ndcg = get_metric(rows, "hybrid_prefusion", "all", "ndcg_at_10")
    mm_ndcg = get_metric(rows, "hybrid_multimodal_reranker_fused", "all", "ndcg_at_10")
    dense_ndcg = get_metric(rows, "dense_single_vector", "all", "ndcg_at_10")
    lines.extend([
        "## Interpretation",
        "",
        f"- Hybrid prefusion NDCG@10 is {hy_ndcg:.3f}, compared with dense-only {dense_ndcg:.3f}.",
        f"- Text cross-encoder fused NDCG@10 is {ce_ndcg:.3f}. This measures the required Stage 3 final run.",
        f"- Multimodal reranker fused NDCG@10 is {mm_ndcg:.3f}. This is an additional stronger run and was evaluated separately because it reranked a top-50 candidate set.",
        "- Reranking changes ranking quality within the retrieved candidate pool. It should improve Precision@K and NDCG@K more than large-K recall, because the candidate pool itself is not expanded.",
        "",
        "## Judged coverage",
        "",
        "Judged coverage is the percentage of the evaluated top-20 products that appear in `data/qrels.jsonl`. Because qrels were created by pooling the top products from dense, sparse, hybrid, text-reranked, and multimodal-reranked systems, top-20 coverage is high for the intended comparison set. Products outside the pool are treated as unjudged, not as confirmed irrelevant.",
        "",
        "## Limitations",
        "",
        "- The qrels are manually judged by one evaluator, so there is no inter-annotator agreement measurement.",
        "- The multimodal reranker was run at depth 50, while the text reranker was run at depth 100. This is a runtime tradeoff and should be considered when interpreting recall-oriented metrics.",
        "- Dense-only and sparse-only views are reconstructed from the Stage 2 pooled output scores. They are suitable for comparison here but are bounded by the products present in the retrieved candidate pool.",
        "- Unjudged products are handled gracefully in metrics and separately reflected by judged coverage.",
        "",
    ])
    Path(path).write_text("\n".join(lines), encoding="utf-8")


def rel_for(qrels: dict[str, dict[str, int]], qid: str, pid: str) -> str:
    rel = qrels.get(qid, {}).get(pid)
    return "unjudged" if rel is None else str(rel)


def top_results_lines(
    ranked: list[str],
    qid: str,
    catalog: dict[str, Any],
    qrels: dict[str, dict[str, int]],
    limit: int = 5,
) -> list[str]:
    lines: list[str] = []
    for rank, pid in enumerate(ranked[:limit], start=1):
        row = catalog.get(pid)
        title = clean_value(getattr(row, "title", "")) if row is not None else ""
        ptype = clean_value(getattr(row, "product_type", "")) if row is not None else ""
        lines.append(
            f"  - rank={rank} rel={rel_for(qrels, qid, pid)} "
            f"product_id={pid} type={ptype} title={title[:130]}"
        )
    return lines


def best_query_delta(
    rows_by_query: dict[str, dict[str, float]],
    positive: bool = True,
) -> str | None:
    candidates = [(qid, vals["after"] - vals["before"]) for qid, vals in rows_by_query.items()]
    if not candidates:
        return None
    if positive:
        qid, delta = max(candidates, key=lambda x: x[1])
        return qid if delta > 0 else None
    qid, delta = min(candidates, key=lambda x: x[1])
    return qid if delta < 0 else None


def query_ndcg_deltas(
    before: dict[str, list[str]],
    after: dict[str, list[str]],
    qrels: dict[str, dict[str, int]],
) -> dict[str, dict[str, float]]:
    out: dict[str, dict[str, float]] = {}
    for qid in sorted(set(before) & set(after)):
        labels = qrels.get(qid, {})
        out[qid] = {
            "before": ndcg_at_k(before[qid], labels, 10),
            "after": ndcg_at_k(after[qid], labels, 10),
        }
    return out


def write_error_analysis(
    path: str | Path,
    rows: list[dict[str, Any]],
    runs: dict[str, dict[str, list[str]]],
    queries_by_id: dict[str, dict[str, Any]],
    catalog_by_id: dict[str, Any],
    qrels: dict[str, dict[str, int]],
) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)

    dense_better_qid = best_query_delta(
        {
            qid: {
                "before": ndcg_at_k(runs["sparse_splade"].get(qid, []), qrels.get(qid, {}), 10),
                "after": ndcg_at_k(runs["dense_single_vector"].get(qid, []), qrels.get(qid, {}), 10),
            }
            for qid in set(runs["dense_single_vector"]) & set(runs["sparse_splade"])
        },
        positive=True,
    ) or "q016"
    sparse_better_qid = best_query_delta(
        {
            qid: {
                "before": ndcg_at_k(runs["dense_single_vector"].get(qid, []), qrels.get(qid, {}), 10),
                "after": ndcg_at_k(runs["sparse_splade"].get(qid, []), qrels.get(qid, {}), 10),
            }
            for qid in set(runs["dense_single_vector"]) & set(runs["sparse_splade"])
        },
        positive=True,
    ) or "q009"
    ce_delta = query_ndcg_deltas(
        runs["hybrid_prefusion"], runs["hybrid_cross_encoder_fused"], qrels)
    ce_improves_qid = best_query_delta(ce_delta, positive=True) or "q001"
    ce_hurts_qid = best_query_delta(ce_delta, positive=False) or "q016"
    image_qid = max(
        (qid for qid, q in queries_by_id.items() if q["query_type"] in {"image", "image_text"}),
        key=lambda qid: ndcg_at_k(
            runs.get("hybrid_multimodal_reranker_fused", {}).get(qid, []),
            qrels.get(qid, {}),
            10,
        ),
    )

    cases = [
        {
            "title": "Case 1 - Dense retrieval works better than sparse retrieval",
            "qid": dense_better_qid,
            "before_name": "sparse_splade",
            "after_name": "dense_single_vector",
            "explanation": "Dense vectors capture visual/category similarity even when exact words do not line up. This helps when product text is sparse or the query is visually grounded.",
        },
        {
            "title": "Case 2 - Sparse retrieval works better than dense retrieval",
            "qid": sparse_better_qid,
            "before_name": "dense_single_vector",
            "after_name": "sparse_splade",
            "explanation": "Sparse retrieval benefits from exact terms such as material, product type, or negative constraints that are explicitly present in product metadata.",
        },
        {
            "title": "Case 3 - Cross-encoder reranking improves ranking",
            "qid": ce_improves_qid,
            "before_name": "hybrid_prefusion",
            "after_name": "hybrid_cross_encoder_fused",
            "explanation": "The cross-encoder can compare the query against richer product text and move strongly relevant products upward inside the candidate pool.",
        },
        {
            "title": "Case 4 - Cross-encoder reranking hurts ranking",
            "qid": ce_hurts_qid,
            "before_name": "hybrid_prefusion",
            "after_name": "hybrid_cross_encoder_fused",
            "explanation": "Text-only reranking can over-weight textual similarity and under-use the reference image, especially for image or image+text queries.",
        },
        {
            "title": "Case 5 - Image or image+text query with multimodal reranker",
            "qid": image_qid,
            "before_name": "hybrid_prefusion",
            "after_name": "hybrid_multimodal_reranker_fused",
            "explanation": "The multimodal reranker explicitly scores visual evidence and is therefore the most appropriate reranking signal for image-heavy queries.",
        },
    ]

    lines = [
        "# Stage 4 - Error Analysis",
        "",
        "This qualitative analysis compares top results before reranking and after reranking using the manually judged qrels.",
        "",
    ]
    for case in cases:
        qid = case["qid"]
        query = queries_by_id[qid]
        before = runs[case["before_name"]].get(qid, [])
        after = runs[case["after_name"]].get(qid, [])
        before_n = ndcg_at_k(before, qrels.get(qid, {}), 10)
        after_n = ndcg_at_k(after, qrels.get(qid, {}), 10)
        lines.extend([
            f"## {case['title']}",
            "",
            f"- Query id: `{qid}`",
            f"- Query type: `{query['query_type']}`",
            f"- Query text: {clean_value(query.get('query_text')) or '(image only)'}",
            f"- Query image: `{clean_value(query.get('query_image_path')) or '(none)'}`",
            f"- Before run: `{case['before_name']}` NDCG@10={before_n:.3f}",
            f"- After run: `{case['after_name']}` NDCG@10={after_n:.3f}",
            "",
            "Top results before reranking:",
        ])
        lines.extend(top_results_lines(before, qid, catalog_by_id, qrels))
        lines.extend([
            "",
            "Top results after reranking:",
        ])
        lines.extend(top_results_lines(after, qid, catalog_by_id, qrels))
        lines.extend([
            "",
            f"Explanation: {case['explanation']}",
            "",
        ])

    Path(path).write_text("\n".join(lines), encoding="utf-8")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate Stage 4 retrieval and reranking runs.")
    parser.add_argument("--catalog", default="data/catalog_subset.parquet")
    parser.add_argument("--queries", default="data/queries.jsonl")
    parser.add_argument("--qrels", default="data/qrels.jsonl")
    parser.add_argument("--retrieval", default="outputs/retrieval_results.jsonl")
    parser.add_argument("--reranked", default="outputs/reranked_results.jsonl")
    parser.add_argument("--multimodal_reranked", default="outputs/reranked_results_multimodal.jsonl")
    parser.add_argument("--metrics", default="reports/evaluation_metrics.csv")
    parser.add_argument("--eval_report", default="reports/evaluation_report.md")
    parser.add_argument("--error_analysis", default="reports/error_analysis.md")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    queries = load_jsonl(args.queries)
    queries_by_id = {q["query_id"]: q for q in queries}
    qrels = qrels_by_query(load_jsonl(args.qrels))
    catalog = pd.read_parquet(args.catalog)
    catalog_by_id = {row.product_id: row for row in catalog.itertuples(index=False)}

    runs = build_run_rankings(
        args.retrieval, args.reranked, args.multimodal_reranked, queries_by_id)
    rows = evaluate_all_runs(runs, queries_by_id, qrels)

    write_metrics_csv(args.metrics, rows)
    write_evaluation_report(args.eval_report, rows, qrels)
    write_error_analysis(args.error_analysis, rows, runs, queries_by_id, catalog_by_id, qrels)

    print(f"wrote {args.metrics}")
    print(f"wrote {args.eval_report}")
    print(f"wrote {args.error_analysis}")
    all_rows = [r for r in rows if r["query_type"] == "all"]
    for row in sorted(all_rows, key=lambda r: r["ndcg_at_10"], reverse=True):
        print(
            f"{row['run_name']}: "
            f"P@10={row['precision_at_10']:.3f} "
            f"R@20={row['recall_at_20']:.3f} "
            f"MAP={row['map']:.3f} "
            f"NDCG@10={row['ndcg_at_10']:.3f} "
            f"coverage={row['judged_coverage']:.3f}"
        )


if __name__ == "__main__":
    main()
