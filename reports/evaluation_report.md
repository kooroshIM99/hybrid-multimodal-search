# Stage 4 - Evaluation Report

## Summary

This Stage 4 evaluation measures retrieval quality before and after reranking using manually created qrels. Metrics are reported with missing judgments treated as non-relevant while judged coverage is reported separately.

- qrels: 249 human judgments across 20 queries.
- qrel distribution: relevance 0=114, 1=75, 2=60.
- Best all-query NDCG@10: `dense_single_vector` (0.796).
- Best all-query MAP: `hybrid_multimodal_reranker_fused` (0.771).

## Metrics

### all

| Run | Query type | #Q | P@10 | R@20 | MAP | NDCG@10 | Judged coverage | Notes |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| Dense single-vector multimodal | all | 20 | 0.530 | 0.911 | 0.766 | 0.796 | 0.465 | image+text product vectors |
| Sparse SPLADE++ | all | 15 | 0.340 | 0.563 | 0.433 | 0.432 | 0.417 | text-bearing queries only |
| Hybrid prefusion | all | 20 | 0.540 | 0.920 | 0.752 | 0.751 | 0.530 | dense + sparse before reranking |
| Hybrid + cross-encoder | all | 15 | 0.333 | 0.588 | 0.435 | 0.426 | 0.410 | text-only cross-encoder order |
| Hybrid + cross-encoder + retrieval-score fusion | all | 20 | 0.480 | 0.889 | 0.642 | 0.643 | 0.530 | required fused Stage 3 run |
| Hybrid + multimodal reranker | all | 20 | 0.485 | 0.878 | 0.694 | 0.680 | 0.483 | Jina multimodal reranker order, top-50 depth |
| Hybrid + multimodal reranker + retrieval-score fusion | all | 20 | 0.540 | 0.906 | 0.771 | 0.776 | 0.505 | stronger visual reranker plus retrieval-score fusion, top-50 depth |

### text

| Run | Query type | #Q | P@10 | R@20 | MAP | NDCG@10 | Judged coverage | Notes |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| Dense single-vector multimodal | text | 10 | 0.560 | 0.906 | 0.765 | 0.840 | 0.455 | image+text product vectors |
| Sparse SPLADE++ | text | 10 | 0.510 | 0.844 | 0.649 | 0.648 | 0.530 | text-bearing queries only |
| Hybrid prefusion | text | 10 | 0.600 | 0.975 | 0.781 | 0.792 | 0.535 | dense + sparse before reranking |
| Hybrid + cross-encoder | text | 10 | 0.500 | 0.883 | 0.630 | 0.639 | 0.510 | text-only cross-encoder order |
| Hybrid + cross-encoder + retrieval-score fusion | text | 10 | 0.530 | 0.916 | 0.678 | 0.674 | 0.525 | required fused Stage 3 run |
| Hybrid + multimodal reranker | text | 10 | 0.630 | 0.992 | 0.891 | 0.880 | 0.510 | Jina multimodal reranker order, top-50 depth |
| Hybrid + multimodal reranker + retrieval-score fusion | text | 10 | 0.650 | 0.983 | 0.912 | 0.904 | 0.510 | stronger visual reranker plus retrieval-score fusion, top-50 depth |

### image

| Run | Query type | #Q | P@10 | R@20 | MAP | NDCG@10 | Judged coverage | Notes |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| Dense single-vector multimodal | image | 5 | 0.540 | 1.000 | 0.845 | 0.837 | 0.550 | image+text product vectors |
| Hybrid prefusion | image | 5 | 0.540 | 1.000 | 0.845 | 0.837 | 0.550 | dense + sparse before reranking |
| Hybrid + cross-encoder + retrieval-score fusion | image | 5 | 0.540 | 0.982 | 0.846 | 0.831 | 0.570 | required fused Stage 3 run |
| Hybrid + multimodal reranker | image | 5 | 0.360 | 0.699 | 0.534 | 0.467 | 0.450 | Jina multimodal reranker order, top-50 depth |
| Hybrid + multimodal reranker + retrieval-score fusion | image | 5 | 0.460 | 0.782 | 0.651 | 0.562 | 0.550 | stronger visual reranker plus retrieval-score fusion, top-50 depth |

### image_text

| Run | Query type | #Q | P@10 | R@20 | MAP | NDCG@10 | Judged coverage | Notes |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| Dense single-vector multimodal | image_text | 5 | 0.460 | 0.831 | 0.689 | 0.665 | 0.400 | image+text product vectors |
| Sparse SPLADE++ | image_text | 5 | 0.000 | 0.000 | 0.000 | 0.000 | 0.190 | text-bearing queries only |
| Hybrid prefusion | image_text | 5 | 0.420 | 0.729 | 0.602 | 0.583 | 0.500 | dense + sparse before reranking |
| Hybrid + cross-encoder | image_text | 5 | 0.000 | 0.000 | 0.044 | 0.000 | 0.210 | text-only cross-encoder order |
| Hybrid + cross-encoder + retrieval-score fusion | image_text | 5 | 0.320 | 0.742 | 0.367 | 0.393 | 0.500 | required fused Stage 3 run |
| Hybrid + multimodal reranker | image_text | 5 | 0.320 | 0.831 | 0.458 | 0.493 | 0.460 | Jina multimodal reranker order, top-50 depth |
| Hybrid + multimodal reranker + retrieval-score fusion | image_text | 5 | 0.400 | 0.876 | 0.611 | 0.734 | 0.450 | stronger visual reranker plus retrieval-score fusion, top-50 depth |

## Interpretation

- Hybrid prefusion NDCG@10 is 0.751, compared with dense-only 0.796.
- Text cross-encoder fused NDCG@10 is 0.643. This measures the required Stage 3 final run.
- Multimodal reranker fused NDCG@10 is 0.776. This is an additional stronger run and was evaluated separately because it reranked a top-50 candidate set.
- Reranking changes ranking quality within the retrieved candidate pool. It should improve Precision@K and NDCG@K more than large-K recall, because the candidate pool itself is not expanded.

## Judged coverage

Judged coverage is the percentage of the evaluated top-20 products that appear in `data/qrels.jsonl`. Because qrels were created by pooling the top products from dense, sparse, hybrid, text-reranked, and multimodal-reranked systems, top-20 coverage is high for the intended comparison set. Products outside the pool are treated as unjudged, not as confirmed irrelevant.

## Limitations

- The qrels are manually judged by one evaluator, so there is no inter-annotator agreement measurement.
- The multimodal reranker was run at depth 50, while the text reranker was run at depth 100. This is a runtime tradeoff and should be considered when interpreting recall-oriented metrics.
- Dense-only and sparse-only views are reconstructed from the Stage 2 pooled output scores. They are suitable for comparison here but are bounded by the products present in the retrieved candidate pool.
- Unjudged products are handled gracefully in metrics and separately reflected by judged coverage.
