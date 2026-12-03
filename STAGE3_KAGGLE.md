# Stage 3 Kaggle Run Guide

Stage 3 reranks the Stage 2 candidate pool. It does not search the full
catalog and does not need the Stage 1 dense/sparse index artifacts.

Required inputs:

- `data/catalog_subset.parquet`
- `data/queries.jsonl`
- `outputs/retrieval_results.jsonl`
- `src/rerank.py`
- `src/tests.py`

Required outputs:

- `outputs/reranked_results.jsonl`
- `reports/reranking_summary.md`
- Optional stronger multimodal run:
  - `outputs/reranked_results_multimodal.jsonl`
  - `reports/reranking_summary_multimodal.md`

## Run on Kaggle

Upload `mir_phase3_stage3_kaggle_upload.zip` as a Kaggle Dataset, attach it to a
GPU notebook, then run:

```bash
%%bash
set -e

cd /kaggle/working

PROJECT_INPUT="$(find /kaggle/input -type f -path '*/src/rerank.py' -print -quit | sed 's#/src/rerank.py##')"

if [ -z "$PROJECT_INPUT" ]; then
  echo "Could not find project with src/rerank.py"
  find /kaggle/input -maxdepth 6 -print | sort
  exit 1
fi

echo "Found project input:"
echo "$PROJECT_INPUT"

rm -rf project
cp -r "$PROJECT_INPUT" ./project
cd /kaggle/working/project

python -m pip install -q 'numpy<2' pandas pyarrow scipy tqdm
python -m pip install -q 'torch' 'transformers>=4.51' 'sentence-transformers>=5.4' accelerate

python src/rerank.py \
  --catalog data/catalog_subset.parquet \
  --queries data/queries.jsonl \
  --retrieval outputs/retrieval_results.jsonl \
  --reranker cross-encoder/ms-marco-MiniLM-L-6-v2 \
  --rerank_top_n 100 \
  --batch_size 32 \
  --out outputs/reranked_results.jsonl \
  --summary reports/reranking_summary.md

python src/tests.py \
  --stage 3 \
  --catalog data/catalog_subset.parquet \
  --queries data/queries.jsonl \
  --retrieval outputs/retrieval_results.jsonl \
  --reranked outputs/reranked_results.jsonl
```

Package the outputs:

```bash
%%bash
set -e

cd /kaggle/working/project
zip -qr /kaggle/working/stage3_outputs.zip \
  outputs/reranked_results.jsonl \
  reports/reranking_summary.md

ls -lh /kaggle/working/stage3_outputs.zip
```

## Optional stronger multimodal reranker run

The baseline above uses a text-only cross-encoder and preserves visual evidence
through dense-score fusion. For the stronger project run, use
`jinaai/jina-reranker-m0`, which can score text-image, image-text, and
image-image pairs. This run is slower and heavier, so start with
`--rerank_top_n 50 --batch_size 1` on a Kaggle T4 session. If it runs
comfortably, increase `--rerank_top_n` to `100`.

```bash
%%bash
set -e

cd /kaggle/working

PROJECT_INPUT="$(find /kaggle/input -type f -path '*/src/rerank.py' -print -quit | sed 's#/src/rerank.py##')"

if [ -z "$PROJECT_INPUT" ]; then
  echo "Could not find project with src/rerank.py"
  find /kaggle/input -maxdepth 6 -print | sort
  exit 1
fi

echo "Found project input:"
echo "$PROJECT_INPUT"

rm -rf project
cp -r "$PROJECT_INPUT" ./project
cd /kaggle/working/project

python -m pip install -q 'numpy<2' pandas pyarrow scipy tqdm pillow
python -m pip install -q 'torch' 'transformers>=4.51' 'sentence-transformers[image]>=5.4' accelerate

python src/rerank.py \
  --backend jina_multimodal \
  --catalog data/catalog_subset.parquet \
  --queries data/queries.jsonl \
  --retrieval outputs/retrieval_results.jsonl \
  --reranker jinaai/jina-reranker-m0 \
  --trust_remote_code \
  --rerank_top_n 50 \
  --batch_size 1 \
  --out outputs/reranked_results_multimodal.jsonl \
  --summary reports/reranking_summary_multimodal.md

python src/tests.py \
  --stage 3 \
  --catalog data/catalog_subset.parquet \
  --queries data/queries.jsonl \
  --retrieval outputs/retrieval_results.jsonl \
  --reranked outputs/reranked_results_multimodal.jsonl
```

Package the multimodal outputs:

```bash
%%bash
set -e

cd /kaggle/working/project
zip -qr /kaggle/working/stage3_multimodal_outputs.zip \
  outputs/reranked_results_multimodal.jsonl \
  reports/reranking_summary_multimodal.md

ls -lh /kaggle/working/stage3_multimodal_outputs.zip
```
