![Hybrid Multimodal Search: architecture overview](docs/assets/overview.svg)

# Hybrid Multimodal Search

**Search products with text, an image, or both—and measure what reranking changes.**

Python · Qwen VL Embeddings · SPLADE · FAISS · Reranking · LangGraph

A complete information-retrieval project over 2,000 Amazon product records. Each product receives a **single multimodal dense vector** from its text and image, alongside a sparse neural representation for lexical matching. Candidate retrieval, fusion, reranking, evaluation, and structured answer generation are separate stages with explicit file contracts.

## Pipeline

```mermaid
flowchart TD
  Catalog[Product text and local images] --> Dense[Joint multimodal embedding]
  Catalog --> Sparse[SPLADE sparse vectors]
  Dense --> Index[FAISS dense index]
  Sparse --> CSR[Sparse matrix index]
  Query[Text, image, or combined query] --> Retrieval[Candidate retrieval and fusion]
  Index --> Retrieval
  CSR --> Retrieval
  Retrieval --> Rerank[Text or multimodal reranker]
  Rerank --> Metrics[Qrels and retrieval metrics]
  Rerank --> Answer[Validated structured LLM answer]
```

## Measured results

The saved evaluation uses **20 queries**: 10 text, 5 image, and 5 image-plus-text. Its pooled relevance set contains **249 manual judgments**. Unjudged results are treated as non-relevant in scoring, with judged coverage reported separately.

| Saved run | MAP | NDCG@10 |
| --- | ---: | ---: |
| Dense multimodal retrieval | 0.766 | **0.796** |
| Hybrid retrieval before reranking | 0.752 | 0.751 |
| Hybrid + text reranker + fusion | 0.642 | 0.643 |
| Hybrid + multimodal reranker + fusion | **0.771** | 0.776 |

The multimodal fusion run has the best MAP; dense-only retrieval has the best NDCG@10. **Adding a reranker did not improve every metric or query type.** The small query set, incomplete judgment coverage, and different reranking depths limit generalization.

Full results: [evaluation report](reports/evaluation_report.md), [metrics](reports/evaluation_metrics.csv), [error analysis](reports/error_analysis.md), and [final report](reports/final_report.md).

## Inspect the saved artifacts first

Requires Python 3.10–3.12. This path validates existing outputs and does not regenerate embeddings or call a model.

```bash
uv sync --extra index-checks
uv run python src/tests.py --stage 0
uv run python src/tests.py --stage 1
uv run python src/tests.py --stage 2
uv run python src/tests.py --stage 3 \
  --reranked outputs/reranked_results_multimodal.jsonl
uv run python src/tests.py --stage 4
uv run python src/tests.py --stage 5 \
  --reranked outputs/reranked_results_multimodal.jsonl
```

These commands require the catalog, images, indexes, saved results, and reports at the paths used in the project. They are not a substitute for obtaining those data artifacts.

## Rebuild or extend an experiment

| Stage | Implementation | Run guide |
| --- | --- | --- |
| Embeddings and indexes | [build_stage1.py](src/build_stage1.py) | [Stage 1](STAGE1_KAGGLE.md) |
| Candidate retrieval | [retrieve.py](src/retrieve.py) | [Stage 2](STAGE2_KAGGLE.md) |
| Reranking and fusion | [rerank.py](src/rerank.py) | [Stage 3](STAGE3_KAGGLE.md) |
| Judgment pool and evaluation | [evaluate.py](src/evaluate.py) | [Qrels](STAGE4_QRELS_LABELING.md) |
| Structured answer layer | [generate_answer.py](src/generate_answer.py) | [Submission notes](SUBMISSION_NOTES.md) |

The source specifies `numpy<2` and `faiss-cpu<1.11` for its validation environment. Model generation has additional GPU and provider dependencies. The Stage 5 endpoint is configured through `LLM_API_KEY`, `LLM_BASE_URL`, and `LLM_MODEL_NAME`.

## Verification and scope

**Recorded local audit — 2026-12-03:** saved-artifact acceptance checks for stages 0–5 passed. Stage 1 recorded 47 successful checks and one skipped FAISS self-probe because the audit's existing environment had a NumPy/FAISS binary mismatch. Thousands of row-level assertions are artifact checks, not thousands of independent unit tests. Embedding generation, reranking inference, and paid LLM generation were not rerun.

This is a coursework-derived research implementation. The contribution is the implemented retrieval and evaluation pipeline; the source models and Amazon product data retain their respective attribution and distribution terms.
