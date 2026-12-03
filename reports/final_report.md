# MIR Phase 3 Final Report - Hybrid Multimodal Product Search

## 1. Executive summary

This project implements a hybrid multimodal product search system over an Amazon product subset.  The system supports three query modes: text-only, image-only, and image+text.  It builds a single dense multimodal vector per product, SPLADE++ sparse vectors for lexical matching, a hybrid candidate retriever, a text cross-encoder reranker, an additional multimodal reranker, a manually judged qrels set, standard IR evaluation, and a LangGraph-based structured LLM answer layer.

The strongest evaluated retrieval/reranking run is `hybrid_multimodal_reranker_fused`, with all-query MAP `0.771` and NDCG@10 `0.776`.  Stage 5 therefore uses `outputs/reranked_results_multimodal.jsonl` as the candidate source for the structured answer generator.

## 2. Dataset subset construction

The dataset was prepared from an Amazon product catalog and filtered to a manageable home/furniture/household subset with valid local product images.

Filtering steps:

1. keep products with English titles;
2. require a main image id;
3. keep home/furniture/household-oriented categories;
4. deduplicate by item id;
5. join image metadata;
6. remove placeholder images;
7. keep only products whose local small image exists;
8. sample with a per-product-type cap to avoid one dominant category.

The image archive is stored as `data/AIR_Phase3_stage1_images.zip`; extracted images are under `data/raw/images/small/`.

## 3. Final catalog statistics and product-type distribution

Final catalog: `data/catalog_subset.parquet`.

| Statistic | Value |
|---|---:|
| Products | 2,000 |
| Unique product types | 177 |
| Missing title rate | 0.0 |
| Missing local image rate | 0.0 |
| Average product text length | 690.47 chars |
| Median product text length | 690.5 chars |

Top product types:

| Product type | Count |
|---|---:|
| BED | 30 |
| DESK | 30 |
| CABINET | 30 |
| CHAIR | 30 |
| DRINKING_CUP | 29 |
| STORAGE_HOOK | 29 |
| BENCH | 29 |
| FOOD_SERVICE_SUPPLY | 29 |
| HOME_LIGHTING_AND_LAMPS | 29 |
| SWATCH | 29 |
| DRESSER | 29 |
| BED_FRAME | 29 |
| JANITORIAL_SUPPLY | 29 |
| VASE | 29 |
| BASKET | 29 |

The final catalog includes `product_id`, `title`, `brand`, `product_type`, `category_path`, `color`, `material`, `style`, `dimensions`, `description`, `bullet_points`, `image_path`, and a consolidated `product_text` field.

## 4. Dense model and input format

Dense model: `Qwen/Qwen3-VL-Embedding-2B`.

The dense product representation uses the required single-vector multimodal policy:

```json
{
  "dense_input_format": "multimodal_dict_text_image",
  "dense_embedding_policy": "single_vector_from_combined_text_image_input",
  "manual_text_image_vector_mixing": false
}
```

Each product is encoded once from a combined text+image input.  The stored product vector is not created by manually averaging or concatenating separate text and image vectors.  Dense vectors are L2-normalized and searched by inner product, equivalent to cosine similarity after normalization.

Dense artifacts:

- `artifacts/embeddings/product_dense.npy`
- `artifacts/embeddings/product_ids.txt`
- `artifacts/index/dense_index.faiss`
- `artifacts/index/index_manifest.json`

Dense dimension: `2048`.

## 5. Sparse model and sparse-vector format

Sparse model: `naver/splade-cocondenser-ensembledistil`.

The sparse representation uses SPLADE++-style neural lexical weights.  For each product, token weights are stored as sparse `indices` and `values` in JSONL form, then also materialized as a SciPy sparse matrix for efficient dot-product search.

Sparse settings:

| Setting | Value |
|---|---:|
| Sparse max length | 256 |
| Sparse top-n terms per product | 128 |
| Average non-zero terms | 123.81 |
| Min / max non-zero terms | 57 / 128 |
| Sparse failures | 0 |

Sparse artifacts:

- `artifacts/embeddings/product_sparse.jsonl`
- `artifacts/index/sparse_index.npz`

Sparse evidence is used for text-bearing queries and skipped for image-only queries.

## 6. Vector database / index design

The project uses local indexes rather than an external hosted vector database:

- dense index: FAISS `IndexFlatIP` over normalized dense product vectors;
- sparse index: SciPy CSR matrix loaded from `sparse_index.npz`;
- id mapping: `product_ids.txt` maps row positions back to catalog `product_id`.

This design is reproducible and avoids external service dependencies during grading.  The index manifest records model names, dimensions, vector policy, top-n sparse settings, runtime, and vector-store details.

## 7. Query set design

The final query file is `data/queries.jsonl` and contains 20 evaluation queries:

| Query type | Count |
|---|---:|
| text | 10 |
| image | 5 |
| image_text | 5 |

The text and image+text queries include realistic shopping constraints such as category, color, material, use case, and negative constraints.  Examples include:

- `gray fabric sofa for a small living room, not leather`
- `black office chair with armrests, not a dining chair`
- `floor lamp for living room, not a table lamp`
- `similar style, but in black and not for dining`
- `same shape but wooden, not metal`

Image-only queries use local product images as reference images.  Image+text queries combine a reference image with an additional textual constraint.

## 8. Retrieval method

Stage 2 retrieves a candidate pool using dense and sparse evidence:

- dense top-K: 100;
- sparse top-K: 100 when sparse is applicable;
- final candidate cap: 200;
- fusion: reciprocal rank fusion plus per-query min-max normalized dense/sparse scores;
- weights: dense `0.55`, sparse `0.45`;
- image-only queries use dense evidence only.

The output file is `outputs/retrieval_results.jsonl`.  Each query has at least 100 candidates and up to 200 candidates.

This stage is the recall-oriented stage: it should retrieve a broad candidate set that later rerankers can reorder.

## 9. Cross-encoder reranking and fusion method

The required Stage 3 reranker is the text cross-encoder:

- model: `cross-encoder/ms-marco-MiniLM-L-6-v2`;
- input: query text paired with compact product metadata text;
- reranking depth: 100;
- score normalization: per-query z-score;
- final fusion includes cross-encoder, dense, and sparse scores.

Fusion weights:

| Query type | Cross-encoder | Dense | Sparse |
|---|---:|---:|---:|
| text | 0.65 | 0.20 | 0.15 |
| image | 0.20 | 0.80 | 0.00 |
| image_text | 0.30 | 0.55 | 0.15 |

The required text-reranked output is `outputs/reranked_results.jsonl`.

An additional stronger multimodal reranker was also implemented:

- model: `jinaai/jina-reranker-m0`;
- output: `outputs/reranked_results_multimodal.jsonl`;
- reranking depth: 50;
- input: text, image, and image+text evidence when supported;
- final fusion combines reranker score with dense and sparse evidence.

The multimodal reranker is not a replacement for the required text cross-encoder.  It is an additional run used for analysis and for the Stage 5 answer layer because it performed better overall.

## 10. Evaluation setup and qrels

Stage 4 uses manually judged qrels:

- qrels file: `data/qrels.jsonl`;
- qrels pool review file: `data/qrels_pool.csv`;
- total judgments: 249;
- queries covered: 20/20;
- labels per query: 10 to 15;
- label scale: `0` irrelevant, `1` partial/substitute, `2` strong/exact.

Label distribution:

| Relevance | Count |
|---|---:|
| 0 | 114 |
| 1 | 75 |
| 2 | 60 |

The judgment pool was formed from the top candidates of dense, sparse, hybrid, text-reranked, and multimodal-reranked systems.  Missing judgments are treated as non-relevant in metrics, and judged coverage is reported separately.

## 11. Evaluation metrics table

The metrics file is `reports/evaluation_metrics.csv`; the human-readable report is `reports/evaluation_report.md`.

All-query results:

| Run | P@10 | R@20 | MAP | NDCG@10 | Judged coverage |
|---|---:|---:|---:|---:|---:|
| Dense single-vector multimodal | 0.530 | 0.911 | 0.766 | 0.796 | 0.465 |
| Sparse SPLADE++ | 0.340 | 0.563 | 0.433 | 0.432 | 0.417 |
| Hybrid prefusion | 0.540 | 0.920 | 0.752 | 0.751 | 0.530 |
| Hybrid + cross-encoder | 0.333 | 0.588 | 0.435 | 0.426 | 0.410 |
| Hybrid + cross-encoder + retrieval-score fusion | 0.480 | 0.889 | 0.642 | 0.643 | 0.530 |
| Hybrid + multimodal reranker | 0.485 | 0.878 | 0.694 | 0.680 | 0.483 |
| Hybrid + multimodal reranker + retrieval-score fusion | 0.540 | 0.906 | 0.771 | 0.776 | 0.505 |

Best all-query NDCG@10 is `dense_single_vector` at `0.796`.  Best all-query MAP is `hybrid_multimodal_reranker_fused` at `0.771`.  For the image+text subset, the multimodal reranker fused run is strongest, with MAP `0.611` and NDCG@10 `0.734`.

## 12. Error analysis

The full qualitative analysis is in `reports/error_analysis.md`.  Main findings:

1. Dense retrieval is strong when category or visual similarity matters and exact words are insufficient.
2. Sparse SPLADE++ helps when exact material/category terms and negative constraints are explicit in product metadata.
3. Text cross-encoder reranking can improve ordering for text queries, but it is weaker for image-heavy queries because it does not directly inspect product pixels.
4. Retrieval-score fusion is important; pure reranker order can overfit a narrow signal.
5. The multimodal reranker is most useful on image+text queries, where both reference image similarity and textual constraints matter.

Example: for `q016` (`similar style, but in black and not for dining`), the multimodal reranker fused run improves NDCG@10 from `0.849` for hybrid prefusion to `0.914`.

## 13. Structured LLM output

Stage 5 generates grounded structured answers from reranked products.

Implementation:

- script: `src/generate_answer.py`;
- workflow: LangGraph nodes `prepare_prompt -> call_llm -> validate_output -> retry/fallback`;
- configured model: `gpt-4.1-mini`;
- base URL: `https://api.gapgpt.app/v1`;
- candidate source: `outputs/reranked_results_multimodal.jsonl`;
- top products per query: 8.

The LLM does not search the catalog directly.  Retrieval and reranking choose the candidate products.  The LLM adds an interpretation and decision layer:

- interprets the query need;
- separates positive preferences, negative constraints, visual preferences, and uncertain fields;
- assigns product roles: `exact`, `substitute`, or `irrelevant`;
- records grounded evidence and constraint violations;
- returns an allowed decision label;
- writes a user-facing response.

Validation result:

| Item | Value |
|---|---:|
| Final answers | 20 |
| Initial JSON-valid outputs | 8/20 |
| Initial schema-valid outputs | 8/20 |
| Final JSON-valid outputs | 20/20 |
| Final schema-valid outputs | 20/20 |
| Repaired outputs | 12 |
| Fallback outputs | 9 |

The final answer UI is `reports/stage5_answer_ui.html`.  It shows the original multimodal reranker order beside the LLM recommendation order so the reader can see what the LLM added.

## 14. Example structured JSON answer

Abbreviated example for `q001`:

```json
{
  "query_id": "q001",
  "interpreted_need": {
    "category": "SOFA",
    "use_case": "small living room seating",
    "positive_preferences": ["gray color", "fabric material"],
    "negative_constraints": ["not leather"],
    "visual_preferences": ["gray fabric sofa"],
    "uncertain_fields": ["exact size constraints for small living room"]
  },
  "product_judgements": [
    {
      "product_id": "B086B5MRFB|amazon.in",
      "role": "exact",
      "evidence": ["Category: SOFA", "Color: Grey", "Material: Fabric"],
      "constraint_violations": [],
      "reason": "Matches gray fabric sofa requirement, suitable size for small living room, not leather."
    }
  ],
  "decision": "recommend_exact",
  "customer_response": "The Solimo 3 Seater Sofa Cum Bed in grey fabric fits your need for a gray fabric sofa suitable for a small living room and is not leather."
}
```

The complete 20 answers are in `outputs/final_answers.jsonl`.

## 15. Limitations and possible improvements

Limitations:

- The qrels were judged by one evaluator, so inter-annotator agreement is unavailable.
- The multimodal reranker was run at depth 50, while the text reranker was run at depth 100, due to runtime constraints.
- The LLM sees product metadata and image paths, not rendered product pixels; visual grounding mostly comes from the multimodal retriever/reranker.
- Missing product metadata can cause uncertain or conservative LLM judgments.
- Some dense-only and sparse-only evaluation views are reconstructed from the pooled Stage 2 output and therefore remain bounded by that candidate pool.

Possible improvements:

- collect qrels from multiple annotators;
- increase multimodal reranking depth from 50 toward 100+;
- train or adapt a reranker on the project qrels;
- tune dense/sparse/reranker fusion weights on a validation split;
- add a vision-capable LLM call in Stage 5 so the answer layer can inspect images directly;
- add ablation tables for each score component and query type.

## 16. Reproducibility commands

```bash
python src/tests.py --stage 0 --catalog data/catalog_subset.parquet

python src/tests.py --stage 1 \
  --catalog data/catalog_subset.parquet \
  --emb_dir artifacts/embeddings \
  --index_dir artifacts/index \
  --summary reports/indexing_summary.md

python src/tests.py --stage 2 \
  --catalog data/catalog_subset.parquet \
  --queries data/queries.jsonl \
  --retrieval outputs/retrieval_results.jsonl

python src/tests.py --stage 3 \
  --catalog data/catalog_subset.parquet \
  --queries data/queries.jsonl \
  --retrieval outputs/retrieval_results.jsonl \
  --reranked outputs/reranked_results.jsonl

python src/tests.py --stage 3 \
  --catalog data/catalog_subset.parquet \
  --queries data/queries.jsonl \
  --retrieval outputs/retrieval_results.jsonl \
  --reranked outputs/reranked_results_multimodal.jsonl

python src/tests.py --stage 4 \
  --catalog data/catalog_subset.parquet \
  --queries data/queries.jsonl \
  --qrels data/qrels.jsonl \
  --metrics reports/evaluation_metrics.csv \
  --eval_report reports/evaluation_report.md \
  --error_analysis reports/error_analysis.md

python src/tests.py --stage 5 \
  --catalog data/catalog_subset.parquet \
  --queries data/queries.jsonl \
  --reranked outputs/reranked_results_multimodal.jsonl \
  --answers outputs/final_answers.jsonl \
  --llm_summary reports/llm_output_summary.md \
  --top_k 8
```

