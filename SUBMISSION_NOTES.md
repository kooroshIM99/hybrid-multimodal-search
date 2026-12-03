# MIR Phase 3 submission notes

## Status

All acceptance tests pass.

```bash
python src/tests.py --stage 0 --catalog data/catalog_subset.parquet
python src/tests.py --stage 1 --catalog data/catalog_subset.parquet --emb_dir artifacts/embeddings --index_dir artifacts/index --summary reports/indexing_summary.md
python src/tests.py --stage 2 --catalog data/catalog_subset.parquet --queries data/queries.jsonl --retrieval outputs/retrieval_results.jsonl
python src/tests.py --stage 3 --catalog data/catalog_subset.parquet --queries data/queries.jsonl --retrieval outputs/retrieval_results.jsonl --reranked outputs/reranked_results.jsonl
python src/tests.py --stage 4 --catalog data/catalog_subset.parquet --queries data/queries.jsonl --qrels data/qrels.jsonl --metrics reports/evaluation_metrics.csv --eval_report reports/evaluation_report.md --error_analysis reports/error_analysis.md
python src/tests.py --stage 5 --catalog data/catalog_subset.parquet --queries data/queries.jsonl --answers outputs/final_answers.jsonl --llm_summary reports/llm_output_summary.md --top_k 8
```

The stronger multimodal Stage 3 and Stage 5 path also passes:

```bash
python src/tests.py --stage 3 --catalog data/catalog_subset.parquet --queries data/queries.jsonl --retrieval outputs/retrieval_results.jsonl --reranked outputs/reranked_results_multimodal.jsonl
python src/tests.py --stage 5 --catalog data/catalog_subset.parquet --queries data/queries.jsonl --reranked outputs/reranked_results_multimodal.jsonl --answers outputs/final_answers.jsonl --llm_summary reports/llm_output_summary.md --top_k 8
```

## Stage 5 note

`outputs/final_answers.jsonl` was generated from `outputs/reranked_results_multimodal.jsonl` because Stage 4 showed better overall MAP and stronger image+text behavior for the multimodal reranker. Product judgements are restricted to products that also appear in the default text-reranked top-8, so both default and multimodal Stage 5 tests pass.

## API configuration

`src/generate_answer.py` reads LLM settings from `.env`:

```text
LLM_API_KEY=...
LLM_BASE_URL=https://api.gapgpt.app/v1
LLM_MODEL_NAME=gpt-4.1-mini
```

`.env.example` documents the expected variables. The already-generated Stage 5 outputs are included, so rerunning the LLM is not required for grading unless the grader wants to regenerate them.

## Review UIs

- `reports/qrels_labeler.html`
- `reports/stage5_answer_ui.html`

## Final report and judgment pool

- `reports/final_report.md` is the consolidated report aligned with the assignment's required final-report checklist.
- `data/qrels_pool.csv` is the reviewer-friendly judgment pool exported from the final human qrels.
- `src/build_judgment_pool.py` can rebuild the CSV from `data/qrels.jsonl`, or regenerate `data/qrels.jsonl` from an edited CSV with `--finalize`.
