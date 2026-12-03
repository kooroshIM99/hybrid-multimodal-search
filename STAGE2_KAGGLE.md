# Stage 2 Kaggle Run Guide

Stage 2 uses the Stage 1 artifacts to retrieve candidates for each query.

Required inputs:

- `data/catalog_subset.parquet`
- `data/queries.jsonl`
- `data/raw/images/small`
- `artifacts/embeddings/product_dense.npy`
- `artifacts/embeddings/product_ids.txt`
- `artifacts/index/sparse_index.npz`
- `artifacts/index/index_manifest.json`

Required outputs:

- `outputs/retrieval_results.jsonl`
- `reports/retrieval_summary.md`

## Run on Kaggle

Use a GPU notebook with Internet on. If the current Kaggle session still has
the Stage 1 files in `/kaggle/working/project`, you can run this directly:

```bash
%%bash
set -e

cd /kaggle/working/project

python -m pip install -q 'numpy<2' pandas pyarrow scipy 'faiss-cpu<1.11' pillow tqdm
python -m pip install -q 'transformers>=4.51' 'sentence-transformers[image]>=5.4' accelerate

python src/retrieve.py \
  --catalog data/catalog_subset.parquet \
  --queries data/queries.jsonl \
  --index_dir artifacts/index \
  --emb_dir artifacts/embeddings \
  --top_k_dense 100 \
  --top_k_sparse 100 \
  --final_k 200 \
  --out outputs/retrieval_results.jsonl \
  --summary reports/retrieval_summary.md \
  --trust_remote_code

python src/tests.py \
  --stage 2 \
  --catalog data/catalog_subset.parquet \
  --queries data/queries.jsonl \
  --retrieval outputs/retrieval_results.jsonl
```

If the session was reset, upload/copy the local `project` folder again. It must
include the Stage 1 artifacts. Then run:

```bash
%%bash
set -e

cd /kaggle/working
rm -rf project
cp -r /kaggle/input/datasets/kooroshimani/stage1/project ./project
cd /kaggle/working/project

mkdir -p data/raw/images
if [ ! -d data/raw/images/small ]; then
  cp -r /kaggle/input/datasets/kooroshimani/stage1/project/data/AIR_Phase3_stage1_images/data/raw/images/small data/raw/images/small
fi

python -m pip install -q 'numpy<2' pandas pyarrow scipy 'faiss-cpu<1.11' pillow tqdm
python -m pip install -q 'transformers>=4.51' 'sentence-transformers[image]>=5.4' accelerate

python src/retrieve.py \
  --catalog data/catalog_subset.parquet \
  --queries data/queries.jsonl \
  --index_dir artifacts/index \
  --emb_dir artifacts/embeddings \
  --top_k_dense 100 \
  --top_k_sparse 100 \
  --final_k 200 \
  --out outputs/retrieval_results.jsonl \
  --summary reports/retrieval_summary.md \
  --trust_remote_code

python src/tests.py \
  --stage 2 \
  --catalog data/catalog_subset.parquet \
  --queries data/queries.jsonl \
  --retrieval outputs/retrieval_results.jsonl
```

Package the Stage 2 outputs:

```bash
%%bash
set -e

cd /kaggle/working/project
zip -qr /kaggle/working/stage2_outputs.zip \
  outputs/retrieval_results.jsonl \
  reports/retrieval_summary.md

ls -lh /kaggle/working/stage2_outputs.zip
```
