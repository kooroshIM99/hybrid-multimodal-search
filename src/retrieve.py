"""Stage 2 hybrid dense + sparse candidate retrieval."""

from __future__ import annotations

import argparse
import inspect
import json
import math
import time
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import scipy.sparse as sps
import torch


RUN_NAME = "hybrid_dense_sparse_prefusion"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run Stage 2 hybrid retrieval.")
    parser.add_argument("--catalog", default="data/catalog_subset.parquet")
    parser.add_argument("--queries", default="data/queries.jsonl")
    parser.add_argument("--index_dir", default="artifacts/index")
    parser.add_argument("--emb_dir", default="artifacts/embeddings")
    parser.add_argument("--out", default="outputs/retrieval_results.jsonl")
    parser.add_argument("--summary", default="reports/retrieval_summary.md")
    parser.add_argument("--top_k_dense", type=int, default=100)
    parser.add_argument("--top_k_sparse", type=int, default=100)
    parser.add_argument("--final_k", type=int, default=200)
    parser.add_argument("--rrf_k", type=int, default=60)
    parser.add_argument("--dense_batch_size", type=int, default=1)
    parser.add_argument("--sparse_max_len", type=int, default=None)
    parser.add_argument("--sparse_top_n", type=int, default=None)
    parser.add_argument("--device", default=None)
    parser.add_argument("--trust_remote_code", action="store_true")
    parser.add_argument("--dense_image_mode", choices=["path", "pil"], default="path")
    return parser.parse_args()


def load_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def load_queries(path: str) -> list[dict[str, Any]]:
    queries = []
    with open(path, encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if line:
                queries.append(json.loads(line))
    return queries


def l2_normalize(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, dtype=np.float32)
    if x.ndim == 1:
        x = x.reshape(1, -1)
    norms = np.linalg.norm(x, axis=1, keepdims=True)
    norms = np.maximum(norms, 1e-12)
    return (x / norms).astype(np.float32)


def load_dense_model(model_name: str, device: str, trust_remote_code: bool) -> Any:
    from sentence_transformers import SentenceTransformer

    attempts: list[dict[str, Any]] = [
        {
            "device": device,
            "trust_remote_code": trust_remote_code,
            "model_kwargs": {"torch_dtype": torch.float16},
        },
        {"device": device, "trust_remote_code": trust_remote_code},
        {"device": device},
    ]
    last_error: Exception | None = None
    for kwargs in attempts:
        try:
            return SentenceTransformer(model_name, **kwargs)
        except TypeError as exc:
            last_error = exc
            continue
        except Exception as exc:
            last_error = exc
            if "model_kwargs" in kwargs:
                continue
            raise
    raise RuntimeError(f"failed to load dense model: {last_error}")


def call_st_encoder(model: Any, inputs: list[Any], batch_size: int) -> np.ndarray:
    if hasattr(model, "encode_query"):
        method = model.encode_query
    elif hasattr(model, "encode"):
        method = model.encode
    else:
        raise AttributeError("dense model has neither encode_query nor encode")
    kwargs = {
        "batch_size": batch_size,
        "show_progress_bar": False,
        "convert_to_numpy": True,
        "normalize_embeddings": True,
    }
    sig = inspect.signature(method)
    kwargs = {key: val for key, val in kwargs.items() if key in sig.parameters}
    out = method(inputs, **kwargs)
    if isinstance(out, torch.Tensor):
        out = out.detach().cpu().numpy()
    return l2_normalize(np.asarray(out, dtype=np.float32))


def maybe_to_pil(path: str) -> Any:
    from PIL import Image

    return Image.open(path).convert("RGB")


def dense_query_input(query: dict[str, Any], dense_image_mode: str) -> Any:
    qtype = query["query_type"]
    qtext = query.get("query_text")
    qimage = query.get("query_image_path")
    if qtype == "text":
        return qtext
    if qtype == "image":
        return maybe_to_pil(qimage) if dense_image_mode == "pil" else qimage
    if qtype == "image_text":
        image: Any = maybe_to_pil(qimage) if dense_image_mode == "pil" else qimage
        return {"text": qtext, "image": image}
    raise ValueError(f"unsupported query_type: {qtype}")


def dense_search(dense_model: Any, dense_matrix: np.ndarray,
                 query: dict[str, Any], batch_size: int, top_k: int,
                 dense_image_mode: str) -> list[tuple[int, float]]:
    query_input = dense_query_input(query, dense_image_mode)
    qvec = call_st_encoder(dense_model, [query_input], batch_size=batch_size)[0]
    scores = dense_matrix @ qvec
    k = min(top_k, len(scores))
    idx = np.argpartition(-scores, np.arange(k))[:k]
    idx = idx[np.argsort(-scores[idx])]
    return [(int(i), float(scores[i])) for i in idx]


def load_sparse_model(model_name: str, device: str) -> tuple[Any, Any]:
    from transformers import AutoModelForMaskedLM, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModelForMaskedLM.from_pretrained(model_name).to(device).eval()
    return tokenizer, model


@torch.no_grad()
def splade_query_vector(text: str, tokenizer: Any, model: Any, device: str,
                        max_len: int, top_n: int, vocab_size: int) -> sps.csr_matrix:
    enc = tokenizer(
        [text],
        padding=True,
        truncation=True,
        max_length=max_len,
        return_tensors="pt",
    )
    enc = {key: val.to(device) for key, val in enc.items()}
    logits = model(**enc).logits
    weights = torch.log1p(torch.relu(logits))
    weights = weights * enc["attention_mask"].unsqueeze(-1)
    weights = torch.max(weights, dim=1).values[0]
    k = min(top_n, weights.shape[0])
    vals, idx = torch.topk(weights, k=k)
    vals = vals.detach().cpu().numpy().astype(np.float32)
    idx = idx.detach().cpu().numpy().astype(np.int32)
    mask = vals > 0
    vals = vals[mask]
    idx = idx[mask]
    return sps.csr_matrix((vals, ([0] * len(idx), idx)),
                          shape=(1, vocab_size), dtype=np.float32)


def sparse_search(query_text: str, product_sparse: sps.csr_matrix,
                  tokenizer: Any, model: Any, device: str,
                  max_len: int, top_n: int, top_k: int) -> list[tuple[int, float]]:
    qvec = splade_query_vector(
        query_text, tokenizer, model, device, max_len=max_len,
        top_n=top_n, vocab_size=product_sparse.shape[1],
    )
    scores_mat = product_sparse @ qvec.T
    scores = np.asarray(scores_mat.toarray()).reshape(-1)
    k = min(top_k, len(scores))
    idx = np.argpartition(-scores, np.arange(k))[:k]
    idx = idx[np.argsort(-scores[idx])]
    return [(int(i), float(scores[i])) for i in idx if float(scores[i]) > 0]


def minmax(values: dict[int, float]) -> dict[int, float]:
    if not values:
        return {}
    arr = np.asarray(list(values.values()), dtype=np.float32)
    lo = float(arr.min())
    hi = float(arr.max())
    if math.isclose(lo, hi):
        return {key: 1.0 for key in values}
    return {key: float((val - lo) / (hi - lo)) for key, val in values.items()}


def rrf(rank: int, k: int) -> float:
    return 1.0 / (k + rank)


def merge_results(dense_hits: list[tuple[int, float]],
                  sparse_hits: list[tuple[int, float]],
                  product_ids: list[str], final_k: int,
                  rrf_k: int) -> tuple[list[dict[str, Any]], int]:
    dense_scores = {row: score for row, score in dense_hits}
    sparse_scores = {row: score for row, score in sparse_hits}
    dense_norm = minmax(dense_scores)
    sparse_norm = minmax(sparse_scores)
    dense_rank = {row: rank for rank, (row, _) in enumerate(dense_hits, start=1)}
    sparse_rank = {row: rank for rank, (row, _) in enumerate(sparse_hits, start=1)}
    rows = sorted(set(dense_scores) | set(sparse_scores))
    both_count = sum(1 for row in rows if row in dense_scores and row in sparse_scores)

    merged = []
    for row in rows:
        source = []
        score = 0.0
        if row in dense_scores:
            source.append("dense")
            score += rrf(dense_rank[row], rrf_k)
            score += 0.55 * dense_norm.get(row, 0.0)
        if row in sparse_scores:
            source.append("sparse")
            score += rrf(sparse_rank[row], rrf_k)
            score += 0.45 * sparse_norm.get(row, 0.0)
        merged.append({
            "row": row,
            "product_id": product_ids[row],
            "dense_score": dense_scores.get(row),
            "sparse_score": sparse_scores.get(row),
            "prefusion_score": float(score),
            "source": source,
        })

    merged.sort(key=lambda rec: (-rec["prefusion_score"], rec["product_id"]))
    out = []
    for rank, rec in enumerate(merged[:final_k], start=1):
        rec.pop("row")
        rec["rank"] = rank
        out.append({
            "rank": rec["rank"],
            "product_id": rec["product_id"],
            "dense_score": rec["dense_score"],
            "sparse_score": rec["sparse_score"],
            "prefusion_score": rec["prefusion_score"],
            "source": rec["source"],
        })
    return out, both_count


def write_jsonl(path: str, records: list[dict[str, Any]]) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as handle:
        for rec in records:
            handle.write(json.dumps(rec, ensure_ascii=False) + "\n")


def write_summary(path: str, queries: list[dict[str, Any]],
                  records: list[dict[str, Any]], args: argparse.Namespace,
                  manifest: dict[str, Any], elapsed: float,
                  overlap_counts: list[int], catalog: pd.DataFrame) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    by_id = {row.product_id: row for row in catalog.itertuples(index=False)}
    counts = Counter(q["query_type"] for q in queries)
    avg_candidates = np.mean([len(r["results"]) for r in records]) if records else 0.0
    avg_overlap = np.mean(overlap_counts) if overlap_counts else 0.0
    lines = [
        "# Stage 2 - Retrieval Summary",
        "",
        f"- Run name: `{RUN_NAME}`",
        f"- Dense model: `{manifest.get('dense_model')}`",
        f"- Sparse model: `{manifest.get('sparse_model')}`",
        f"- Query counts: {dict(counts)}",
        f"- Dense top-K: {args.top_k_dense}",
        f"- Sparse top-K: {args.top_k_sparse}",
        f"- Final candidate cap: {args.final_k}",
        f"- Prefusion method: reciprocal rank fusion plus per-query min-max normalized dense/sparse scores",
        f"- Prefusion weights: dense=0.55, sparse=0.45; image-only uses dense evidence only",
        f"- RRF k: {args.rrf_k}",
        f"- Average unique candidates per query: {avg_candidates:.2f}",
        f"- Average dense/sparse overlap per query: {avg_overlap:.2f}",
        f"- Runtime seconds: {elapsed:.2f}",
        "",
        "## Examples",
        "",
    ]
    for rec in records[:3]:
        q = next(q for q in queries if q["query_id"] == rec["query_id"])
        lines.append(f"### {rec['query_id']} ({rec['query_type']})")
        lines.append("")
        lines.append(f"- Query text: {q.get('query_text')}")
        lines.append(f"- Query image: {q.get('query_image_path')}")
        for hit in rec["results"][:5]:
            product = by_id[hit["product_id"]]
            lines.append(
                f"- rank={hit['rank']} product_id={hit['product_id']} "
                f"type={getattr(product, 'product_type', None)} "
                f"source={hit['source']} prefusion={hit['prefusion_score']:.4f} "
                f"title={getattr(product, 'title', '')[:140]}"
            )
        lines.append("")
    Path(path).write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    args = parse_args()
    t0 = time.time()
    device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    catalog = pd.read_parquet(args.catalog).reset_index(drop=True)
    queries = load_queries(args.queries)
    manifest = load_json(Path(args.index_dir) / "index_manifest.json")
    dense = l2_normalize(np.load(Path(args.emb_dir) / "product_dense.npy"))
    product_ids = (Path(args.emb_dir) / "product_ids.txt").read_text().split()
    if product_ids != catalog["product_id"].astype(str).tolist():
        raise ValueError("product_ids.txt does not align with catalog rows")
    product_sparse = sps.load_npz(Path(args.index_dir) / "sparse_index.npz")

    sparse_max_len = args.sparse_max_len or int(manifest.get("sparse_max_len", 256))
    sparse_top_n = args.sparse_top_n or int(manifest.get("sparse_top_n", 128))

    dense_model = load_dense_model(
        manifest["dense_model"], device=device,
        trust_remote_code=args.trust_remote_code,
    )
    sparse_needed = any(q["query_type"] != "image" for q in queries)
    sp_tokenizer = sp_model = None
    if sparse_needed:
        sp_tokenizer, sp_model = load_sparse_model(manifest["sparse_model"], device)

    records: list[dict[str, Any]] = []
    overlap_counts: list[int] = []
    for query in queries:
        dense_hits = dense_search(
            dense_model, dense, query, args.dense_batch_size,
            args.top_k_dense, args.dense_image_mode,
        )
        sparse_applicable = query["query_type"] != "image"
        sparse_hits: list[tuple[int, float]] = []
        if sparse_applicable:
            sparse_hits = sparse_search(
                query["query_text"], product_sparse,
                sp_tokenizer, sp_model, device,
                max_len=sparse_max_len, top_n=sparse_top_n,
                top_k=args.top_k_sparse,
            )
        results, both = merge_results(
            dense_hits, sparse_hits, product_ids,
            final_k=args.final_k, rrf_k=args.rrf_k,
        )
        if not sparse_applicable:
            for hit in results:
                hit["sparse_score"] = None
        overlap_counts.append(both)
        records.append({
            "query_id": query["query_id"],
            "query_type": query["query_type"],
            "run_name": RUN_NAME,
            "sparse_applicable": sparse_applicable,
            "results": results,
        })

    write_jsonl(args.out, records)
    write_summary(
        args.summary, queries, records, args, manifest,
        elapsed=time.time() - t0,
        overlap_counts=overlap_counts,
        catalog=catalog,
    )
    print(f"wrote {args.out}")
    print(f"wrote {args.summary}")


if __name__ == "__main__":
    main()
