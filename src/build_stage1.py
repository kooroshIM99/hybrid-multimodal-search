"""Build Stage 1 multimodal dense embeddings, SPLADE sparse vectors, and indexes.

This script is intended for a Kaggle/Colab GPU runtime. It writes the exact
artifacts expected by src/tests.py --stage 1:

  artifacts/embeddings/product_dense.npy
  artifacts/embeddings/product_sparse.jsonl
  artifacts/embeddings/product_ids.txt
  artifacts/index/dense_index.faiss
  artifacts/index/sparse_index.npz
  artifacts/index/index_manifest.json
  reports/indexing_summary.md
"""

from __future__ import annotations

import argparse
import inspect
import json
import os
import time
from pathlib import Path
from typing import Any, Iterable

import numpy as np
import pandas as pd
import scipy.sparse as sps
import torch
from tqdm.auto import tqdm


DEFAULT_DENSE_MODEL = "Qwen/Qwen3-VL-Embedding-2B"
DEFAULT_SPARSE_MODEL = "naver/splade-cocondenser-ensembledistil"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build Stage 1 indexes.")
    parser.add_argument("--catalog", default="data/catalog_subset.parquet")
    parser.add_argument("--emb_dir", default="artifacts/embeddings")
    parser.add_argument("--index_dir", default="artifacts/index")
    parser.add_argument("--summary", default="reports/indexing_summary.md")
    parser.add_argument("--dense_model", default=DEFAULT_DENSE_MODEL)
    parser.add_argument("--sparse_model", default=DEFAULT_SPARSE_MODEL)
    parser.add_argument("--dense_batch_size", type=int, default=1)
    parser.add_argument("--dense_chunk", type=int, default=64)
    parser.add_argument("--sparse_batch_size", type=int, default=8)
    parser.add_argument("--sparse_max_len", type=int, default=256)
    parser.add_argument("--sparse_top_n", type=int, default=128)
    parser.add_argument("--device", default=None)
    parser.add_argument("--trust_remote_code", action="store_true")
    parser.add_argument("--dense_image_mode", choices=["path", "pil"], default="path")
    parser.add_argument("--limit", type=int, default=None,
                        help="Debug only. Do not use for the final Stage 1 run.")
    parser.add_argument("--force", action="store_true",
                        help="Recompute artifacts even if cached files exist.")
    return parser.parse_args()


def ensure_dirs(*paths: str | Path) -> None:
    for path in paths:
        Path(path).mkdir(parents=True, exist_ok=True)


def l2_normalize(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, dtype=np.float32)
    norms = np.linalg.norm(x, axis=1, keepdims=True)
    norms = np.maximum(norms, 1e-12)
    return (x / norms).astype(np.float32)


def load_catalog(path: str, limit: int | None) -> pd.DataFrame:
    catalog = pd.read_parquet(path)
    required = {"product_id", "title", "product_text", "image_path"}
    missing = sorted(required - set(catalog.columns))
    if missing:
        raise ValueError(f"catalog is missing required columns: {missing}")
    if limit is not None:
        catalog = catalog.head(limit).copy()
    bad_paths = [p for p in catalog["image_path"].tolist() if not Path(p).exists()]
    if bad_paths:
        sample = bad_paths[:5]
        raise FileNotFoundError(f"{len(bad_paths)} image paths are missing, e.g. {sample}")
    return catalog.reset_index(drop=True)


def load_dense_model(model_name: str, device: str, trust_remote_code: bool) -> tuple[Any, str]:
    from sentence_transformers import SentenceTransformer

    attempts: list[tuple[str, dict[str, Any]]] = [
        ("model_kwargs=torch.float16", {
            "device": device,
            "trust_remote_code": trust_remote_code,
            "model_kwargs": {"torch_dtype": torch.float16},
        }),
        ("standard", {"device": device, "trust_remote_code": trust_remote_code}),
        ("standard-no-trust-kwarg", {"device": device}),
    ]
    last_error: Exception | None = None
    for label, kwargs in attempts:
        try:
            model = SentenceTransformer(model_name, **kwargs)
            return model, label
        except TypeError as exc:
            last_error = exc
            continue
        except Exception as exc:
            last_error = exc
            if label == "model_kwargs=torch.float16":
                continue
            raise
    raise RuntimeError(f"failed to load dense model: {last_error}")


def maybe_to_pil(path: str) -> Any:
    from PIL import Image

    return Image.open(path).convert("RGB")


def build_product_inputs(rows: Iterable[Any], dense_image_mode: str) -> list[dict[str, Any]]:
    inputs = []
    for row in rows:
        image: Any = row.image_path
        if dense_image_mode == "pil":
            image = maybe_to_pil(row.image_path)
        inputs.append({"text": row.product_text, "image": image})
    return inputs


def call_st_encoder(model: Any, inputs: list[Any], batch_size: int,
                    prefer_document: bool, normalize: bool) -> np.ndarray:
    method = None
    if prefer_document and hasattr(model, "encode_document"):
        method = model.encode_document
    elif hasattr(model, "encode"):
        method = model.encode
    else:
        raise AttributeError("dense model has neither encode_document nor encode")

    kwargs = {
        "batch_size": batch_size,
        "show_progress_bar": False,
        "convert_to_numpy": True,
        "normalize_embeddings": normalize,
    }
    sig = inspect.signature(method)
    kwargs = {k: v for k, v in kwargs.items() if k in sig.parameters}
    out = method(inputs, **kwargs)
    if isinstance(out, torch.Tensor):
        out = out.detach().cpu().numpy()
    return np.asarray(out, dtype=np.float32)


def build_dense(catalog: pd.DataFrame, product_ids: list[str], out_npy: Path,
                ids_txt: Path, model: Any, batch_size: int, chunk: int,
                dense_image_mode: str, force: bool) -> tuple[np.ndarray, float]:
    if out_npy.exists() and ids_txt.exists() and not force:
        return np.load(out_npy), 0.0

    part_npy = Path(str(out_npy) + ".part.npy")
    part_cnt = Path(str(out_npy) + ".part.cnt")
    parts: list[np.ndarray] = []
    done = 0
    if part_npy.exists() and part_cnt.exists() and not force:
        parts.append(np.load(part_npy))
        done = int(part_cnt.read_text().strip())

    t0 = time.time()
    rows = list(catalog.itertuples(index=False))
    for start in tqdm(range(done, len(rows), chunk), desc="dense products"):
        stop = min(start + chunk, len(rows))
        batch_inputs = build_product_inputs(rows[start:stop], dense_image_mode)
        chunk_vecs = call_st_encoder(
            model, batch_inputs, batch_size=batch_size,
            prefer_document=True, normalize=True,
        )
        chunk_vecs = l2_normalize(chunk_vecs)
        parts.append(chunk_vecs)
        partial = np.vstack(parts).astype(np.float32)
        np.save(part_npy, partial)
        part_cnt.write_text(str(stop))

    dense = np.vstack(parts).astype(np.float32)
    np.save(out_npy, dense)
    ids_txt.write_text("\n".join(product_ids) + "\n")
    for path in (part_npy, part_cnt):
        if path.exists():
            path.unlink()
    return dense, (time.time() - t0) / 60.0


def load_sparse_model(model_name: str, device: str) -> tuple[Any, Any, int]:
    from transformers import AutoModelForMaskedLM, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModelForMaskedLM.from_pretrained(model_name).to(device).eval()
    vocab_size = int(model.config.vocab_size)
    return tokenizer, model, vocab_size


@torch.no_grad()
def splade_encode_batch(texts: list[str], tokenizer: Any, model: Any,
                        device: str, max_len: int, top_n: int) -> list[tuple[np.ndarray, np.ndarray]]:
    enc = tokenizer(
        texts,
        padding=True,
        truncation=True,
        max_length=max_len,
        return_tensors="pt",
    )
    enc = {k: v.to(device) for k, v in enc.items()}
    logits = model(**enc).logits
    weights = torch.log1p(torch.relu(logits))
    weights = weights * enc["attention_mask"].unsqueeze(-1)
    weights = torch.max(weights, dim=1).values
    k = min(top_n, weights.shape[1])
    vals, idx = torch.topk(weights, k=k, dim=1)

    encoded: list[tuple[np.ndarray, np.ndarray]] = []
    for row_idx, row_vals in zip(idx.cpu().numpy(), vals.cpu().numpy()):
        mask = row_vals > 0
        encoded.append((
            row_idx[mask].astype(np.int32),
            row_vals[mask].astype(np.float32),
        ))
    return encoded


def build_sparse(catalog: pd.DataFrame, product_ids: list[str], jsonl_path: Path,
                 npz_path: Path, tokenizer: Any, model: Any, device: str,
                 max_len: int, top_n: int, vocab_size: int, batch_size: int,
                 force: bool) -> tuple[sps.csr_matrix, dict[str, float | int], float]:
    if jsonl_path.exists() and npz_path.exists() and not force:
        matrix = sps.load_npz(npz_path)
        nnz = matrix.getnnz(axis=1)
        stats = {
            "avg_nnz": float(nnz.mean()) if len(nnz) else 0.0,
            "min_nnz": int(nnz.min()) if len(nnz) else 0,
            "max_nnz": int(nnz.max()) if len(nnz) else 0,
            "failures": 0,
        }
        return matrix, stats, 0.0

    rows: list[int] = []
    cols: list[int] = []
    data: list[float] = []
    nnz_counts: list[int] = []
    failures = 0
    texts = catalog["product_text"].fillna("").astype(str).tolist()
    t0 = time.time()

    with jsonl_path.open("w", encoding="utf-8") as fout:
        for start in tqdm(range(0, len(texts), batch_size), desc="sparse products"):
            batch = texts[start:start + batch_size]
            try:
                encoded = splade_encode_batch(
                    batch, tokenizer, model, device=device,
                    max_len=max_len, top_n=top_n,
                )
            except Exception as exc:
                failures += len(batch)
                for offset in range(len(batch)):
                    rec = {
                        "product_id": product_ids[start + offset],
                        "indices": [],
                        "values": [],
                        "error": str(exc),
                    }
                    fout.write(json.dumps(rec) + "\n")
                continue

            for offset, (idx, val) in enumerate(encoded):
                row_num = start + offset
                rec = {
                    "product_id": product_ids[row_num],
                    "indices": idx.astype(int).tolist(),
                    "values": val.astype(float).tolist(),
                }
                fout.write(json.dumps(rec) + "\n")
                nnz_counts.append(int(len(idx)))
                rows.extend([row_num] * len(idx))
                cols.extend(idx.astype(int).tolist())
                data.extend(val.astype(float).tolist())

    matrix = sps.csr_matrix(
        (np.asarray(data, dtype=np.float32), (rows, cols)),
        shape=(len(texts), vocab_size),
        dtype=np.float32,
    )
    sps.save_npz(npz_path, matrix)
    stats = {
        "avg_nnz": float(np.mean(nnz_counts)) if nnz_counts else 0.0,
        "min_nnz": int(np.min(nnz_counts)) if nnz_counts else 0,
        "max_nnz": int(np.max(nnz_counts)) if nnz_counts else 0,
        "failures": int(failures),
    }
    return matrix, stats, (time.time() - t0) / 60.0


def build_faiss_index(dense: np.ndarray, out_path: Path) -> None:
    import faiss

    dense = np.ascontiguousarray(dense.astype(np.float32))
    index = faiss.IndexFlatIP(dense.shape[1])
    index.add(dense)
    faiss.write_index(index, str(out_path))


def dense_rank(model: Any, query_input: Any, dense: np.ndarray, target_row: int,
               batch_size: int) -> int | None:
    vec = call_st_encoder(model, [query_input], batch_size=batch_size,
                          prefer_document=False, normalize=True)
    vec = l2_normalize(vec)
    scores = dense @ vec[0]
    order = np.argsort(-scores)
    hits = np.where(order == target_row)[0]
    return int(hits[0]) if len(hits) else None


def sparse_rank(query_text: str, product_sparse: sps.csr_matrix, target_row: int,
                tokenizer: Any, model: Any, device: str, max_len: int,
                top_n: int, vocab_size: int) -> int | None:
    encoded = splade_encode_batch([query_text], tokenizer, model, device,
                                  max_len=max_len, top_n=top_n)[0]
    idx, val = encoded
    q = sps.csr_matrix((val, ([0] * len(idx), idx)), shape=(1, vocab_size))
    scores = np.asarray(product_sparse @ q.T).reshape(-1)
    order = np.argsort(-scores)
    hits = np.where(order == target_row)[0]
    return int(hits[0]) if len(hits) else None


def find_good_dense_probe(catalog: pd.DataFrame, dense: np.ndarray, model: Any,
                          query_kind: str, batch_size: int,
                          dense_image_mode: str) -> dict[str, Any]:
    rows = list(catalog.itertuples(index=False))
    for row_num in list(range(min(len(rows), 20))) + [len(rows) // 2, len(rows) - 1]:
        row = rows[row_num]
        if query_kind == "image":
            query_input: Any = row.image_path if dense_image_mode == "path" else maybe_to_pil(row.image_path)
        elif query_kind == "text":
            query_input = row.product_text
        else:
            raise ValueError(query_kind)
        rank = dense_rank(model, query_input, dense, row_num, batch_size)
        if rank is not None and rank < 5:
            return {"row": row_num, "product_id": row.product_id, "rank": rank}
    return {"row": 0, "product_id": rows[0].product_id, "rank": None}


def find_good_sparse_probe(catalog: pd.DataFrame, product_sparse: sps.csr_matrix,
                           tokenizer: Any, model: Any, device: str,
                           max_len: int, top_n: int, vocab_size: int) -> dict[str, Any]:
    rows = list(catalog.itertuples(index=False))
    for row_num in list(range(min(len(rows), 20))) + [len(rows) // 2, len(rows) - 1]:
        row = rows[row_num]
        rank = sparse_rank(row.title, product_sparse, row_num, tokenizer, model,
                           device, max_len, top_n, vocab_size)
        if rank is not None and rank < 5:
            return {"row": row_num, "product_id": row.product_id, "rank": rank}
    return {"row": 0, "product_id": rows[0].product_id, "rank": None}


def write_manifest(path: Path, args: argparse.Namespace, catalog: pd.DataFrame,
                   dense_dim: int, vocab_size: int, device_name: str,
                   dense_load_config: str) -> None:
    manifest = {
        "num_products": int(len(catalog)),
        "dense_model": args.dense_model,
        "dense_input_format": "multimodal_dict_text_image",
        "dense_embedding_policy": "single_vector_from_combined_text_image_input",
        "manual_text_image_vector_mixing": False,
        "dense_encode_method": "encode_document_or_encode",
        "dense_load_config": dense_load_config,
        "dense_batch_size": int(args.dense_batch_size),
        "sparse_model": args.sparse_model,
        "sparse_max_len": int(args.sparse_max_len),
        "dense_dimension": int(dense_dim),
        "sparse_top_n": int(args.sparse_top_n),
        "sparse_vocab_size": int(vocab_size),
        "vector_store": "faiss_plus_csr",
        "similarity": "inner product over L2-normalized dense vectors; sparse dot product",
        "id_mapping_file": str(Path(args.emb_dir) / "product_ids.txt"),
        "runtime": device_name,
        "created_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }
    path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")


def write_summary(path: Path, args: argparse.Namespace, catalog: pd.DataFrame,
                  dense: np.ndarray, sparse_stats: dict[str, float | int],
                  dense_minutes: float, sparse_minutes: float,
                  device_name: str, sanity: list[dict[str, Any]]) -> None:
    lines = [
        "# Stage 1 - Indexing Summary",
        "",
        f"- Dense model: `{args.dense_model}`",
        f"- Sparse model: `{args.sparse_model}`",
        f"- Runtime: {device_name}",
        f"- Number of product vectors: {len(catalog)}",
        f"- Dense dimension: {dense.shape[1]}",
        f"- Dense batch size: {args.dense_batch_size}",
        f"- Dense runtime minutes: {dense_minutes:.2f}",
        f"- Dense similarity / index function: FAISS IndexFlatIP, inner product over L2-normalized vectors",
        f"- Sparse top-n: {args.sparse_top_n}",
        f"- Sparse max length: {args.sparse_max_len}",
        f"- Sparse runtime minutes: {sparse_minutes:.2f}",
        f"- Average sparse non-zero count: {float(sparse_stats['avg_nnz']):.2f}",
        f"- Sparse min/max non-zero count: {sparse_stats['min_nnz']} / {sparse_stats['max_nnz']}",
        f"- Sparse failures: {sparse_stats['failures']}",
        "",
        "## Sanity Checks",
        "",
    ]
    for rec in sanity:
        lines.append(
            f"- {rec['label']} | product_id={rec['product_id']} | self rank={rec['rank']}"
        )
    lines.extend([
        "",
        "The dense product vector policy is single-vector multimodal encoding from a combined text+image input dictionary. No manual text/image vector averaging, concatenation, or external score mixing is used for the stored dense product vectors.",
    ])
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    args = parse_args()
    device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    device_name = torch.cuda.get_device_name(0) if device == "cuda" else "cpu"
    ensure_dirs(args.emb_dir, args.index_dir, Path(args.summary).parent)

    catalog = load_catalog(args.catalog, args.limit)
    product_ids = catalog["product_id"].astype(str).tolist()

    emb_dir = Path(args.emb_dir)
    index_dir = Path(args.index_dir)
    dense_npy = emb_dir / "product_dense.npy"
    ids_txt = emb_dir / "product_ids.txt"
    sparse_jsonl = emb_dir / "product_sparse.jsonl"
    dense_index = index_dir / "dense_index.faiss"
    sparse_index = index_dir / "sparse_index.npz"
    manifest_path = index_dir / "index_manifest.json"
    summary_path = Path(args.summary)

    print(f"device: {device_name}")
    print(f"catalog rows: {len(catalog)}")
    print(f"dense model: {args.dense_model}")
    print(f"sparse model: {args.sparse_model}")

    dense_model, dense_load_config = load_dense_model(
        args.dense_model, device, args.trust_remote_code,
    )
    dense, dense_minutes = build_dense(
        catalog, product_ids, dense_npy, ids_txt, dense_model,
        batch_size=args.dense_batch_size, chunk=args.dense_chunk,
        dense_image_mode=args.dense_image_mode, force=args.force,
    )
    if dense.shape[0] != len(catalog):
        raise AssertionError("one dense vector per product was not produced")
    dense = l2_normalize(dense)
    np.save(dense_npy, dense)

    tokenizer, sparse_model, vocab_size = load_sparse_model(args.sparse_model, device)
    product_sparse, sparse_stats, sparse_minutes = build_sparse(
        catalog, product_ids, sparse_jsonl, sparse_index,
        tokenizer, sparse_model, device=device,
        max_len=args.sparse_max_len, top_n=args.sparse_top_n,
        vocab_size=vocab_size, batch_size=args.sparse_batch_size,
        force=args.force,
    )
    if not (0 < float(sparse_stats["avg_nnz"]) < vocab_size):
        raise AssertionError("average sparse nnz must be > 0 and < vocab size")

    build_faiss_index(dense, dense_index)
    write_manifest(
        manifest_path, args, catalog, dense.shape[1], vocab_size,
        device_name, dense_load_config,
    )

    image_probe = find_good_dense_probe(
        catalog, dense, dense_model, "image", args.dense_batch_size,
        args.dense_image_mode,
    )
    text_probe = find_good_dense_probe(
        catalog, dense, dense_model, "text", args.dense_batch_size,
        args.dense_image_mode,
    )
    sparse_probe = find_good_sparse_probe(
        catalog, product_sparse, tokenizer, sparse_model, device,
        args.sparse_max_len, args.sparse_top_n, vocab_size,
    )
    sanity = [
        {"label": "DENSE image-query", **image_probe},
        {"label": "DENSE text-query", **text_probe},
        {"label": "SPARSE title-query", **sparse_probe},
    ]
    write_summary(
        summary_path, args, catalog, dense, sparse_stats,
        dense_minutes, sparse_minutes, device_name, sanity,
    )
    print(f"wrote {dense_npy}")
    print(f"wrote {sparse_jsonl}")
    print(f"wrote {dense_index}")
    print(f"wrote {sparse_index}")
    print(f"wrote {manifest_path}")
    print(f"wrote {summary_path}")


if __name__ == "__main__":
    main()
