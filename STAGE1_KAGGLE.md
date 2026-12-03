# Stage 1 Kaggle Run Guide

This guide builds the Stage 1 artifacts:

- `artifacts/embeddings/product_dense.npy`
- `artifacts/embeddings/product_sparse.jsonl`
- `artifacts/embeddings/product_ids.txt`
- `artifacts/index/dense_index.faiss`
- `artifacts/index/sparse_index.npz`
- `artifacts/index/index_manifest.json`
- `reports/indexing_summary.md`

## What to upload

Upload the whole `project` folder as a Kaggle Dataset, or upload a zip that
contains at least:

- `pyproject.toml`
- `src/build_stage1.py`
- `src/tests.py`
- `data/catalog_subset.parquet`
- `data/AIR_Phase3_stage1_images.zip`
- `data/queries.jsonl`
- `reports/data_preparation_summary.md`

The extracted `data/raw/images/small` folder is optional. If it is not uploaded,
extract the image zip in Kaggle before running Stage 1.

## Kaggle setup

Use a GPU notebook. T4 or P100 is acceptable; larger GPUs are faster.
Enable Internet if the Hugging Face models are not already cached.

In a Kaggle notebook cell:

```bash
%cd /kaggle/working
cp -r /kaggle/input/<YOUR_DATASET_SLUG>/project .
%cd /kaggle/working/project
```

If your Kaggle Dataset contains files directly instead of a nested `project`
folder, use:

```bash
%cd /kaggle/working
mkdir -p project
cp -r /kaggle/input/<YOUR_DATASET_SLUG>/* project/
%cd /kaggle/working/project
```

Install dependencies:

```bash
pip install -q "numpy<2" pandas pyarrow scipy "faiss-cpu<1.11" pillow tqdm
pip install -q "torch" "transformers>=4.51" "sentence-transformers[image]>=5.4" accelerate
```

Extract images if needed:

```bash
test -d data/raw/images/small || unzip -q data/AIR_Phase3_stage1_images.zip -d .
```

Run Stage 0 sanity check:

```bash
python src/tests.py --stage 0 --catalog data/catalog_subset.parquet
```

Run Stage 1:

```bash
python src/build_stage1.py \
  --catalog data/catalog_subset.parquet \
  --dense_model Qwen/Qwen3-VL-Embedding-2B \
  --sparse_model naver/splade-cocondenser-ensembledistil \
  --dense_batch_size 1 \
  --dense_chunk 32 \
  --sparse_batch_size 8 \
  --sparse_max_len 256 \
  --sparse_top_n 128 \
  --trust_remote_code
```

If the dense model rejects image paths, rerun with PIL image inputs:

```bash
python src/build_stage1.py \
  --catalog data/catalog_subset.parquet \
  --dense_model Qwen/Qwen3-VL-Embedding-2B \
  --sparse_model naver/splade-cocondenser-ensembledistil \
  --dense_batch_size 1 \
  --dense_chunk 32 \
  --sparse_batch_size 8 \
  --sparse_max_len 256 \
  --sparse_top_n 128 \
  --trust_remote_code \
  --dense_image_mode pil \
  --force
```

Validate Stage 1:

```bash
python src/tests.py \
  --stage 1 \
  --catalog data/catalog_subset.parquet \
  --emb_dir artifacts/embeddings \
  --index_dir artifacts/index \
  --summary reports/indexing_summary.md
```

Download these folders back to the local project after the run:

- `artifacts/embeddings`
- `artifacts/index`
- `reports/indexing_summary.md`

You will need them for Stage 2 retrieval.
