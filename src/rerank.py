"""Stage 3 reranking with retrieval-score fusion.

The default backend is the lightweight text-only cross-encoder baseline.  A
separate Jina multimodal backend is also available for the stronger run; it
uses the reranker directly on text/image and image/image pairs while preserving
the same output schema expected by the project tests.
"""

from __future__ import annotations

import argparse
import json
import math
import time
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch


DEFAULT_RUN_NAME = "hybrid_cross_encoder_fusion"
DEFAULT_RERANKER_TYPE = "text_cross_encoder_with_visual_preserving_fusion"
DEFAULT_RERANKER = "cross-encoder/ms-marco-MiniLM-L-6-v2"
DEFAULT_MM_RERANKER = "jinaai/jina-reranker-m0"


TEXT_CE_FUSION_WEIGHTS = {
    "text": {"ce": 0.65, "dense": 0.20, "sparse": 0.15},
    "image": {"ce": 0.20, "dense": 0.80, "sparse": 0.00},
    "image_text": {"ce": 0.30, "dense": 0.55, "sparse": 0.15},
}


MM_RERANKER_FUSION_WEIGHTS = {
    "text": {"ce": 0.75, "dense": 0.15, "sparse": 0.10},
    "image": {"ce": 0.75, "dense": 0.25, "sparse": 0.00},
    "image_text": {"ce": 0.60, "dense": 0.30, "sparse": 0.10},
}


MM_COMPONENT_WEIGHTS = {
    "text": {"text_text": 0.70, "text_image": 0.30},
    "image": {"image_image": 0.85, "image_text": 0.15},
    "image_text": {
        "image_image": 0.35,
        "text_image": 0.35,
        "text_text": 0.25,
        "image_text": 0.05,
    },
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run Stage 3 reranking.")
    parser.add_argument("--catalog", default="data/catalog_subset.parquet")
    parser.add_argument("--queries", default="data/queries.jsonl")
    parser.add_argument("--retrieval", default="outputs/retrieval_results.jsonl")
    parser.add_argument("--out", default="outputs/reranked_results.jsonl")
    parser.add_argument("--summary", default="reports/reranking_summary.md")
    parser.add_argument("--reranker", default=DEFAULT_RERANKER)
    parser.add_argument(
        "--backend",
        choices=["text_cross_encoder", "jina_multimodal"],
        default="text_cross_encoder",
        help="Reranker backend. Use jina_multimodal for the stronger visual run.",
    )
    parser.add_argument("--run_name", default=None)
    parser.add_argument("--reranker_type", default=None)
    parser.add_argument("--rerank_top_n", type=int, default=100)
    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--max_product_chars", type=int, default=1200)
    parser.add_argument("--device", default=None)
    parser.add_argument(
        "--trust_remote_code",
        action="store_true",
        help="Required for models such as jinaai/jina-reranker-m0.",
    )
    return parser.parse_args()


def load_jsonl(path: str) -> list[dict[str, Any]]:
    records = []
    with open(path, encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if line:
                records.append(json.loads(line))
    return records


def write_jsonl(path: str, records: list[dict[str, Any]]) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as handle:
        for rec in records:
            handle.write(json.dumps(rec, ensure_ascii=False) + "\n")


def clean_value(value: Any) -> str:
    if value is None:
        return ""
    if isinstance(value, float) and math.isnan(value):
        return ""
    text = str(value).strip()
    if text.lower() in {"nan", "none", "null"}:
        return ""
    return " ".join(text.split())


def product_text(row: Any, max_chars: int) -> str:
    fields = [
        ("Title", getattr(row, "title", "")),
        ("Product type", getattr(row, "product_type", "")),
        ("Category", getattr(row, "category_path", "")),
        ("Brand", getattr(row, "brand", "")),
        ("Color", getattr(row, "color", "")),
        ("Material", getattr(row, "material", "")),
        ("Style", getattr(row, "style", "")),
        ("Dimensions", getattr(row, "dimensions", "")),
        ("Features", getattr(row, "bullet_points", "")),
        ("Description", getattr(row, "description", "")),
    ]
    parts = []
    for label, value in fields:
        text = clean_value(value)
        if text:
            parts.append(f"{label}: {text}")
    out = "\n".join(parts)
    return out[:max_chars]


def query_text(query: dict[str, Any]) -> str:
    qtype = query["query_type"]
    text = clean_value(query.get("query_text"))
    image_path = clean_value(query.get("query_image_path"))
    if qtype == "text":
        return text
    if qtype == "image":
        return (
            "A product search query was provided as a reference image. "
            "Prefer products visually similar to the reference image. "
            f"Reference image path: {image_path}"
        )
    if qtype == "image_text":
        return (
            f"{text}\n"
            "A reference image is also provided; preserve visual similarity "
            "using the dense multimodal retrieval evidence. "
            f"Reference image path: {image_path}"
        )
    raise ValueError(f"unsupported query_type: {qtype}")


def zscores(values: list[float | None]) -> list[float]:
    arr = np.asarray([0.0 if v is None else float(v) for v in values], dtype=np.float32)
    if len(arr) == 0:
        return []
    std = float(arr.std())
    if std < 1e-12:
        return [0.0 for _ in values]
    mean = float(arr.mean())
    return [float((v - mean) / std) for v in arr]


def load_cross_encoder(model_name: str, device: str,
                       trust_remote_code: bool = False) -> Any:
    from sentence_transformers import CrossEncoder

    return CrossEncoder(model_name, device=device, trust_remote_code=trust_remote_code)


def predict_scores(model: Any, pairs: list[tuple[str, str]], batch_size: int) -> list[float]:
    if not pairs:
        return []
    scores = model.predict(
        pairs,
        batch_size=batch_size,
        show_progress_bar=True,
        convert_to_numpy=True,
    )
    return [float(x) for x in np.asarray(scores).reshape(-1)]


def resolve_local_path(path: str, base_dir: Path) -> str:
    """Return a path string suitable for multimodal model inputs."""
    if not path:
        return ""
    candidate = Path(path)
    if candidate.is_absolute():
        return str(candidate)
    return str((base_dir / candidate).resolve())


def product_image_path(row: Any, base_dir: Path) -> str:
    return resolve_local_path(clean_value(getattr(row, "image_path", "")), base_dir)


def predict_mm_components(
    model: Any,
    query: dict[str, Any],
    hits: list[dict[str, Any]],
    catalog_by_id: dict[str, Any],
    args: argparse.Namespace,
    base_dir: Path,
) -> tuple[list[float], list[dict[str, float]]]:
    """Score candidate pairs with a multimodal reranker.

    jina-reranker-m0 supports text-to-text, text-to-image, image-to-text, and
    image-to-image scoring.  For image+text queries, combine those component
    scores so both the reference image and textual modification are seen by the
    reranker.
    """
    qtype = query["query_type"]
    text = clean_value(query.get("query_text"))
    image = resolve_local_path(clean_value(query.get("query_image_path")), base_dir)
    rows = [catalog_by_id[hit["product_id"]] for hit in hits]
    product_texts = [product_text(row, args.max_product_chars) for row in rows]
    product_images = [product_image_path(row, base_dir) for row in rows]

    component_scores: dict[str, list[float]] = {}
    component_weights = MM_COMPONENT_WEIGHTS[qtype]

    if qtype == "text":
        component_scores["text_text"] = predict_scores(
            model, [(text, doc) for doc in product_texts], args.batch_size)
        component_scores["text_image"] = predict_scores(
            model, [(text, doc) for doc in product_images], args.batch_size)
    elif qtype == "image":
        component_scores["image_image"] = predict_scores(
            model, [(image, doc) for doc in product_images], args.batch_size)
        component_scores["image_text"] = predict_scores(
            model, [(image, doc) for doc in product_texts], args.batch_size)
    elif qtype == "image_text":
        component_scores["image_image"] = predict_scores(
            model, [(image, doc) for doc in product_images], args.batch_size)
        component_scores["text_image"] = predict_scores(
            model, [(text, doc) for doc in product_images], args.batch_size)
        component_scores["text_text"] = predict_scores(
            model, [(text, doc) for doc in product_texts], args.batch_size)
        component_scores["image_text"] = predict_scores(
            model, [(image, doc) for doc in product_texts], args.batch_size)
    else:
        raise ValueError(f"unsupported query_type: {qtype}")

    combined = []
    per_hit_components = []
    for i in range(len(hits)):
        components = {name: float(scores[i]) for name, scores in component_scores.items()}
        score = sum(component_weights[name] * components[name]
                    for name in component_weights)
        combined.append(float(score))
        per_hit_components.append(components)
    return combined, per_hit_components


def fuse_scores(query_type: str, hits: list[dict[str, Any]],
                ce_scores: list[float],
                weights_by_type: dict[str, dict[str, float]],
                component_scores: list[dict[str, float]] | None = None) -> list[dict[str, Any]]:
    dense_z = zscores([h.get("dense_score") for h in hits])
    sparse_z = zscores([h.get("sparse_score") for h in hits])
    ce_z = zscores(ce_scores)
    weights = weights_by_type[query_type]

    if component_scores is None:
        component_scores = [{} for _ in hits]

    fused = []
    for hit, ce, comps, z_ce, z_dense, z_sparse in zip(
        hits, ce_scores, component_scores, ce_z, dense_z, sparse_z
    ):
        score = (
            weights["ce"] * z_ce
            + weights["dense"] * z_dense
            + weights["sparse"] * z_sparse
        )
        out = dict(hit)
        out["cross_encoder_score"] = float(ce)
        out["reranker_score"] = float(ce)
        if comps:
            out["reranker_component_scores"] = comps
        out["final_score"] = float(score)
        fused.append(out)
    fused.sort(key=lambda h: (-h["final_score"], -h["prefusion_score"], h["product_id"]))
    for rank, hit in enumerate(fused, start=1):
        hit["rank"] = rank
    return fused


def make_examples(retrieval_record: dict[str, Any], reranked_record: dict[str, Any],
                  catalog_by_id: dict[str, Any], query: dict[str, Any]) -> list[str]:
    lines = [
        f"### {query['query_id']} ({query['query_type']})",
        "",
        f"- Query text: {query.get('query_text')}",
        f"- Query image: {query.get('query_image_path')}",
        "- Top results before reranking:",
    ]
    for hit in retrieval_record["results"][:5]:
        row = catalog_by_id[hit["product_id"]]
        lines.append(
            f"  - rank={hit['rank']} product_id={hit['product_id']} "
            f"type={clean_value(getattr(row, 'product_type', ''))} "
            f"prefusion={hit['prefusion_score']:.4f} "
            f"title={clean_value(getattr(row, 'title', ''))[:120]}"
        )
    lines.append("- Top results after reranking:")
    for hit in reranked_record["results"][:5]:
        row = catalog_by_id[hit["product_id"]]
        lines.append(
            f"  - rank={hit['rank']} product_id={hit['product_id']} "
            f"type={clean_value(getattr(row, 'product_type', ''))} "
            f"ce={hit['cross_encoder_score']:.4f} final={hit['final_score']:.4f} "
            f"title={clean_value(getattr(row, 'title', ''))[:120]}"
        )
    lines.append("")
    return lines


def write_summary(path: str, args: argparse.Namespace,
                  retrieval: list[dict[str, Any]], reranked: list[dict[str, Any]],
                  queries_by_id: dict[str, dict[str, Any]], catalog_by_id: dict[str, Any],
                  elapsed: float, device_name: str, run_name: str,
                  reranker_type: str,
                  weights_by_type: dict[str, dict[str, float]]) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    counts = Counter(r["query_type"] for r in retrieval)
    before_after_changed = sum(
        1
        for before, after in zip(retrieval, reranked)
        if before["results"] and after["results"]
        and before["results"][0]["product_id"] != after["results"][0]["product_id"]
    )

    lines = [
        "# Stage 3 - Reranking Summary",
        "",
        f"- Run name: `{run_name}`",
        f"- Reranker model: `{args.reranker}`",
        f"- Reranker type: `{reranker_type}`",
        f"- Backend: `{args.backend}`",
        "- Reranker input format: text, image, and image+text queries are paired with compact product metadata and product images when the selected backend supports multimodal scoring; otherwise visual evidence is preserved through dense multimodal retrieval-score fusion.",
        f"- Reranking depth: {args.rerank_top_n}",
        "- Score normalization method: per-query z-score for cross-encoder, dense, and sparse scores.",
        f"- Fusion weights: {weights_by_type}",
        f"- Multimodal component weights: {MM_COMPONENT_WEIGHTS if args.backend == 'jina_multimodal' else 'not applicable'}",
        f"- Runtime environment: {device_name}",
        f"- Query counts: {dict(counts)}",
        f"- Top-1 changed after reranking for {before_after_changed} queries.",
        f"- Runtime seconds: {elapsed:.2f}",
        "",
        "## Notes",
        "",
        "- The reranker is applied only to the Stage 2 candidate pool, not to the full catalog.",
        "- For image-only queries, sparse evidence is absent.",
        "- For image+text queries, the final score combines textual constraints with visual evidence.",
        "",
        "## Before/After Examples",
        "",
    ]

    preferred_ids = ["q001", "q003", "q005", "q016"]
    added = set()
    by_qid = {r["query_id"]: r for r in retrieval}
    after_by_qid = {r["query_id"]: r for r in reranked}
    for qid in preferred_ids:
        if qid in by_qid and qid in after_by_qid:
            lines.extend(make_examples(by_qid[qid], after_by_qid[qid],
                                       catalog_by_id, queries_by_id[qid]))
            added.add(qid)
    for rec in retrieval:
        if len(added) >= 4:
            break
        qid = rec["query_id"]
        if qid not in added:
            lines.extend(make_examples(rec, after_by_qid[qid],
                                       catalog_by_id, queries_by_id[qid]))
            added.add(qid)
    lines.extend([
        "## Negation Example",
        "",
        "Queries such as q001 (`not leather`), q003 (`not a dining chair`), and q005 (`not a table lamp`) are included in the before/after examples above. The reranker can inspect product metadata for these constraints; visual evidence is still retained in the final fused score.",
        "",
        "## Image+Text Example",
        "",
        "Query q016 is included above as an image+text example. Its final score combines reranker evidence with dense multimodal visual evidence from Stage 2.",
        "",
    ])
    Path(path).write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    args = parse_args()
    t0 = time.time()
    device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    device_name = torch.cuda.get_device_name(0) if device == "cuda" else "cpu"
    base_dir = Path.cwd()

    if args.backend == "jina_multimodal" and args.reranker == DEFAULT_RERANKER:
        args.reranker = DEFAULT_MM_RERANKER
    run_name = args.run_name or (
        "hybrid_multimodal_reranker_fusion"
        if args.backend == "jina_multimodal"
        else DEFAULT_RUN_NAME
    )
    reranker_type = args.reranker_type or (
        "multimodal_reranker_with_dense_sparse_fusion"
        if args.backend == "jina_multimodal"
        else DEFAULT_RERANKER_TYPE
    )
    weights_by_type = (
        MM_RERANKER_FUSION_WEIGHTS
        if args.backend == "jina_multimodal"
        else TEXT_CE_FUSION_WEIGHTS
    )

    catalog = pd.read_parquet(args.catalog).reset_index(drop=True)
    catalog_by_id = {row.product_id: row for row in catalog.itertuples(index=False)}
    queries = load_jsonl(args.queries)
    queries_by_id = {q["query_id"]: q for q in queries}
    retrieval = load_jsonl(args.retrieval)

    model = load_cross_encoder(args.reranker, device, args.trust_remote_code)
    reranked_records: list[dict[str, Any]] = []

    for rec in retrieval:
        qid = rec["query_id"]
        query = queries_by_id[qid]
        candidates = rec["results"][:args.rerank_top_n]
        if args.backend == "jina_multimodal":
            ce_scores, component_scores = predict_mm_components(
                model, query, candidates, catalog_by_id, args, base_dir)
        else:
            qtext = query_text(query)
            pairs = []
            for hit in candidates:
                row = catalog_by_id[hit["product_id"]]
                pairs.append((qtext, product_text(row, args.max_product_chars)))
            ce_scores = predict_scores(model, pairs, args.batch_size)
            component_scores = None
        results = fuse_scores(
            rec["query_type"], candidates, ce_scores, weights_by_type, component_scores)
        reranked_records.append({
            "query_id": qid,
            "query_type": rec["query_type"],
            "run_name": run_name,
            "reranker_type": reranker_type,
            "results": results,
        })

    write_jsonl(args.out, reranked_records)
    write_summary(
        args.summary, args, retrieval, reranked_records,
        queries_by_id, catalog_by_id,
        elapsed=time.time() - t0,
        device_name=device_name,
        run_name=run_name,
        reranker_type=reranker_type,
        weights_by_type=weights_by_type,
    )
    print(f"wrote {args.out}")
    print(f"wrote {args.summary}")


if __name__ == "__main__":
    main()
