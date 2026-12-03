# Stage 4 qrels labeling workflow

Open:

```text
reports/qrels_labeler.html
```

The page pools candidates from:

- `outputs/retrieval_results.jsonl`
- `outputs/reranked_results.jsonl`
- `outputs/reranked_results_multimodal.jsonl`

Label each query-product pair:

- `2`: strong / exact match
- `1`: partial match or useful substitute
- `0`: not relevant, or violates an explicit negative constraint

Rules:

- Use the query text and query image together when both are present.
- For image queries, judge visual similarity, category, color, material, and style.
- If a product violates an explicit `not ...` constraint, it should usually be
  `0` or `1`, not `2`.
- Unknown attributes should be treated as unknown, not assumed.
- Keep reasons short and concrete.

When labeling is done:

1. Click `Export JSONL`.
2. Copy or download the generated JSONL.
3. Save it as:

```text
data/qrels.jsonl
```

Then run Stage 4 evaluation.
