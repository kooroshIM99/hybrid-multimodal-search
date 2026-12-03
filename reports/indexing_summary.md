# Stage 1 - Indexing Summary

- Dense model: `Qwen/Qwen3-VL-Embedding-2B`
- Sparse model: `naver/splade-cocondenser-ensembledistil`
- Runtime: Tesla T4
- Number of product vectors: 2000
- Dense dimension: 2048
- Dense batch size: 1
- Dense runtime minutes: 3.62
- Dense similarity / index function: FAISS IndexFlatIP, inner product over L2-normalized vectors
- Sparse top-n: 128
- Sparse max length: 256
- Sparse runtime minutes: 0.67
- Average sparse non-zero count: 123.81
- Sparse min/max non-zero count: 57 / 128
- Sparse failures: 0

## Sanity Checks

- DENSE image-query | product_id=B07B51H7B1|amazon.com | self rank=1
- DENSE text-query | product_id=B07B51H7B1|amazon.com | self rank=0
- SPARSE title-query | product_id=B07B51H7B1|amazon.com | self rank=0

The dense product vector policy is single-vector multimodal encoding from a combined text+image input dictionary. No manual text/image vector averaging, concatenation, or external score mixing is used for the stored dense product vectors.
