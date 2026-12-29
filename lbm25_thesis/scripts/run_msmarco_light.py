"""Ultra-lightweight MS MARCO runner (full 8.84M passages, low RAM).

Uses:
  - `MmapInvertedIndex` (128-shard external build, memory-mapped postings, <500 MB RAM)
  - `min_df >= 5` vocabulary filter and `float16` matrix V (per thesis spec)
  - Frozen hyperparameters from SciFact TRAIN (`results/frozen_lbm25_params.json`)
  - Chunked resumable encoding for V so progress is never lost
"""

from __future__ import annotations

import argparse
import gc
import json
import os
import sys
import time
from pathlib import Path
from typing import List

import numpy as np
import pandas as pd
import psutil
from tqdm import tqdm

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from lbm25.bm25 import BM25Retriever
from lbm25.config import load_config, set_seed
from lbm25.data import load_qrels, load_queries
from lbm25.metrics import evaluate_run
from lbm25.mmap_index import MmapInvertedIndex
from lbm25.preprocessing import SparsePreprocessor
from lbm25.stats import paired_significance


def rss_mb() -> float:
    return psutil.Process(os.getpid()).memory_info().rss / (1024.0 * 1024.0)


def build_or_load_mmap_index(
    dataset_dir: Path,
    index_dir: Path,
    preprocessor: SparsePreprocessor,
    num_shards: int = 128,
) -> MmapInvertedIndex:
    if (index_dir / "meta.json").exists():
        print(f"Loading cached mmap index from {index_dir} ...")
        idx = MmapInvertedIndex(index_dir)
        print(
            f"Loaded mmap index | N={idx.N:,} | vocab={idx.num_terms:,} | "
            f"postings={idx.total_postings:,} | avgdl={idx.avgdl:.2f} | RSS={rss_mb():.1f} MB"
        )
        return idx

    print(
        f"Building lightweight {num_shards}-shard mmap index from {dataset_dir / 'corpus.jsonl'} ..."
    )
    t0 = time.perf_counter()
    idx = MmapInvertedIndex.build_from_jsonl(
        corpus_jsonl=dataset_dir / "corpus.jsonl",
        output_dir=index_dir,
        preprocessor=preprocessor,
        num_shards=num_shards,
        flush_bytes=512 * 1024,
        show_progress=True,
    )
    print(
        f"Built mmap index in {time.perf_counter() - t0:.1f}s | N={idx.N:,} | "
        f"vocab={idx.num_terms:,} | postings={idx.total_postings:,} | "
        f"avgdl={idx.avgdl:.2f} | RSS={rss_mb():.1f} MB"
    )
    gc.collect()
    return idx


def encode_vocab_fp16_resumable(
    terms: List[str],
    cache_dir: Path,
    model_name: str,
    min_df: int = 5,
    batch_size: int = 256,
    chunk_size: int = 25000,
):
    """Encode vocabulary terms into a float16 .npy matrix with chunked progress."""
    from lbm25.vocab_embeddings import SentenceTransformerEncoder, VocabularyMatrix, l2_normalize_rows

    model_slug = model_name.replace("/", "_")
    prefix = cache_dir / f"msmarco_vocab_{model_slug}_mindf{min_df}_fp16"
    npy_path = Path(f"{prefix}.npy")
    meta_path = Path(f"{prefix}.json")
    ckpt_path = Path(f"{prefix}.progress.json")

    encoder = SentenceTransformerEncoder(model_name=model_name, device="cpu")
    if npy_path.exists() and meta_path.exists() and not ckpt_path.exists():
        print(f"Loading cached float16 vocabulary matrix V from {npy_path} ...")
        vm = VocabularyMatrix.load(prefix)
        print(f"Loaded V | shape={vm.shape} | dtype={vm.dtype} | RSS={rss_mb():.1f} MB")
        return encoder, vm

    dim = 384
    n = len(terms)
    cache_dir.mkdir(parents=True, exist_ok=True)
    start_idx = 0

    if ckpt_path.exists() and npy_path.exists():
        ckpt = json.loads(ckpt_path.read_text(encoding="utf-8"))
        if ckpt.get("total") == n:
            start_idx = int(ckpt.get("done", 0))
            print(f"Resuming V encoding at {start_idx:,}/{n:,} ...")

    if start_idx == 0:
        mm = np.lib.format.open_memmap(
            npy_path, mode="w+", dtype=np.float16, shape=(n, dim)
        )
    else:
        mm = np.lib.format.open_memmap(npy_path, mode="r+")

    t0 = time.perf_counter()
    for pos in tqdm(range(start_idx, n, chunk_size), desc="Encoding vocab (fp16)", unit="chunk"):
        end = min(pos + chunk_size, n)
        embs = encoder.encode(terms[pos:end], batch_size=batch_size, show_progress_bar=False)
        embs = l2_normalize_rows(embs).astype(np.float16)
        mm[pos:end] = embs
        mm.flush()
        ckpt_path.write_text(json.dumps({"done": end, "total": n}), encoding="utf-8")

    del mm
    meta_path.write_text(
        json.dumps({"model_name": model_name, "terms": terms}), encoding="utf-8"
    )
    ckpt_path.unlink(missing_ok=True)
    print(f"Encoded & cached float16 V ({n:,} x {dim}) in {time.perf_counter() - t0:.1f}s")
    gc.collect()
    vm = VocabularyMatrix.load(prefix)
    return encoder, vm


def main() -> None:
    parser = argparse.ArgumentParser(description="Lightweight MS MARCO Stage 4 runner.")
    parser.add_argument("--split", type=str, default="test", choices=("test", "dev"))
    parser.add_argument("--skip-lbm25", action="store_true", help="Only build index & run BM25.")
    parser.add_argument("--index-only", action="store_true", help="Only build the mmap index.")
    parser.add_argument("--shards", type=int, default=128)
    parser.add_argument("--max-queries", type=int, default=0, help="Optional cap for smoke test (0=all).")
    args = parser.parse_args()

    cfg = load_config(PROJECT_ROOT / "config.yaml")
    set_seed(cfg["seed"])

    data_dir = PROJECT_ROOT / cfg["paths"]["data_dir"] / "msmarco"
    cache_dir = PROJECT_ROOT / cfg["paths"]["cache_dir"]
    results_dir = PROJECT_ROOT / cfg["paths"]["results_dir"]
    results_dir.mkdir(parents=True, exist_ok=True)
    index_dir = cache_dir / "msmarco_mmap_index"

    preprocessor = SparsePreprocessor()
    index = build_or_load_mmap_index(
        dataset_dir=data_dir,
        index_dir=index_dir,
        preprocessor=preprocessor,
        num_shards=args.shards,
    )
    if args.index_only:
        return

    all_queries = load_queries(data_dir)
    qrels = load_qrels(data_dir, split=args.split)
    split_queries = {qid: all_queries[qid] for qid in qrels.keys() if qid in all_queries}
    split_qrels = {qid: qrels[qid] for qid in split_queries.keys()}
    if args.max_queries > 0:
        keep = list(split_queries.keys())[: args.max_queries]
        split_queries = {qid: split_queries[qid] for qid in keep}
        split_qrels = {qid: split_qrels[qid] for qid in keep}

    top_k = int(cfg["evaluation"]["top_k_retrieve"])
    k1 = float(cfg["bm25"]["k1"])
    b = float(cfg["bm25"]["b"])
    bm25 = BM25Retriever(index=index, preprocessor=preprocessor, k1=k1, b=b)

    print(f"\n--- Running BM25 on MS MARCO ({args.split}, {len(split_queries)} queries) ---")
    bm25_run = {}
    bm25_lats = []
    for qid, qtext in tqdm(split_queries.items(), desc="BM25 search", unit="q"):
        t0 = time.perf_counter()
        bm25_run[qid] = bm25.search(qtext, top_k=top_k)
        bm25_lats.append((time.perf_counter() - t0) * 1000.0)

    bm25_mem = rss_mb()
    bm25_summary, bm25_per_q = evaluate_run(bm25_run, split_qrels)
    bm25_lat = float(np.mean(bm25_lats))
    print(
        f"[BM25 ] NDCG@10={bm25_summary['ndcg@10']:.4f} | "
        f"Recall@10={bm25_summary['recall@10']:.4f} | "
        f"Recall@100={bm25_summary['recall@100']:.4f} | "
        f"MRR={bm25_summary['mrr']:.4f} | "
        f"Latency={bm25_lat:.2f} ms/q | RSS={bm25_mem:.1f} MB"
    )

    summary_rows = [
        {
            "dataset": "msmarco",
            "split": args.split,
            "method": "BM25",
            "num_queries": len(bm25_per_q),
            **bm25_summary,
            "mean_latency_ms": bm25_lat,
            "memory_mb": bm25_mem,
        }
    ]
    pd.DataFrame(summary_rows).to_csv(
        results_dir / f"stage4_msmarco_{args.split}_summary.csv", index=False
    )
    bm25_pq_df = pd.DataFrame.from_dict(bm25_per_q, orient="index")
    bm25_pq_df.index.name = "query_id"
    bm25_pq_df.to_csv(results_dir / f"stage4_msmarco_{args.split}_bm25_per_query.csv")

    if args.skip_lbm25:
        return

    # Load frozen params from SciFact TRAIN
    frozen = json.loads((results_dir / "frozen_lbm25_params.json").read_text(encoding="utf-8"))
    tau = float(frozen["tau"])
    k = int(frozen["k"])
    lam = float(frozen.get("lambda", cfg["lbm25"]["lambda_weight"]))
    min_df = int(cfg["lbm25"]["msmarco_min_df"])
    model_name = str(cfg["lbm25"]["model_name"])

    vocab_terms = index.vocab_with_min_df(min_df)
    print(f"\nMS MARCO vocab with df >= {min_df}: {len(vocab_terms):,} / {index.num_terms:,}")

    encoder, vocab_matrix = encode_vocab_fp16_resumable(
        terms=vocab_terms,
        cache_dir=cache_dir,
        model_name=model_name,
        min_df=min_df,
    )

    from lbm25.lbm25 import LBM25Retriever

    lbm25 = LBM25Retriever(
        bm25=bm25,
        vocab_matrix=vocab_matrix,
        encoder=encoder,
        tau=tau,
        k=k,
        lambda_weight=lam,
    )

    print(
        f"\n--- Running LBM25 on MS MARCO ({args.split}, {len(split_queries)} queries, "
        f"tau={tau}, k={k}, L={lam}) ---"
    )
    lbm25_run = {}
    lbm25_lats = []
    for qid, qtext in tqdm(split_queries.items(), desc="LBM25 search", unit="q"):
        t0 = time.perf_counter()
        lbm25_run[qid] = lbm25.search(qtext, top_k=top_k)
        lbm25_lats.append((time.perf_counter() - t0) * 1000.0)

    lbm25_mem = rss_mb()
    lbm25_summary, lbm25_per_q = evaluate_run(lbm25_run, split_qrels)
    lbm25_lat = float(np.mean(lbm25_lats))
    print(
        f"[LBM25] NDCG@10={lbm25_summary['ndcg@10']:.4f} | "
        f"Recall@10={lbm25_summary['recall@10']:.4f} | "
        f"Recall@100={lbm25_summary['recall@100']:.4f} | "
        f"MRR={lbm25_summary['mrr']:.4f} | "
        f"Latency={lbm25_lat:.2f} ms/q | RSS={lbm25_mem:.1f} MB"
    )

    summary_rows.append(
        {
            "dataset": "msmarco",
            "split": args.split,
            "method": "LBM25",
            "num_queries": len(lbm25_per_q),
            **lbm25_summary,
            "mean_latency_ms": lbm25_lat,
            "memory_mb": lbm25_mem,
        }
    )
    pd.DataFrame(summary_rows).to_csv(
        results_dir / f"stage4_msmarco_{args.split}_summary.csv", index=False
    )
    lbm25_pq_df = pd.DataFrame.from_dict(lbm25_per_q, orient="index")
    lbm25_pq_df.index.name = "query_id"
    lbm25_pq_df.to_csv(results_dir / f"stage4_msmarco_{args.split}_lbm25_per_query.csv")

    # Significance tests & drift
    qids = list(bm25_pq_df.index)
    alpha = float(cfg["evaluation"]["alpha"])
    sig_rows = []
    for metric in ("ndcg@10", "recall@10", "recall@100", "mrr"):
        sig = paired_significance(
            lbm25_pq_df.loc[qids, metric].to_numpy(),
            bm25_pq_df.loc[qids, metric].to_numpy(),
            alpha=alpha,
        )
        sig_rows.append(
            {
                "dataset": "msmarco",
                "split": args.split,
                "method_a": "LBM25",
                "method_b": "BM25",
                "metric": metric,
                **sig,
            }
        )
    pd.DataFrame(sig_rows).to_csv(
        results_dir / f"stage4_msmarco_{args.split}_significance.csv", index=False
    )

    # Drift CSV
    drift_rows = []
    for qid in qids:
        b_val = float(bm25_pq_df.loc[qid, "ndcg@10"])
        l_val = float(lbm25_pq_df.loc[qid, "ndcg@10"])
        diff = l_val - b_val
        outcome = "win" if diff > 1e-12 else ("loss" if diff < -1e-12 else "tie")
        drift_rows.append(
            {
                "query_id": qid,
                "query_text": split_queries.get(qid, ""),
                "bm25_ndcg@10": b_val,
                "lbm25_ndcg@10": l_val,
                "diff_ndcg@10": diff,
                "outcome": outcome,
                "bm25_recall@10": float(bm25_pq_df.loc[qid, "recall@10"]),
                "lbm25_recall@10": float(lbm25_pq_df.loc[qid, "recall@10"]),
                "bm25_mrr": float(bm25_pq_df.loc[qid, "mrr"]),
                "lbm25_mrr": float(lbm25_pq_df.loc[qid, "mrr"]),
            }
        )
    pd.DataFrame(drift_rows).sort_values("diff_ndcg@10", ascending=False).to_csv(
        results_dir / f"stage4_msmarco_{args.split}_lbm25_query_drift.csv", index=False
    )

    s_ndcg = sig_rows[0]
    print(
        f"\nLBM25 vs BM25 (NDCG@10): diff={s_ndcg['mean_diff']:+.4f} | "
        f"t={s_ndcg['t_stat']:.3f} (p={s_ndcg['t_pvalue']:.4f}) | "
        f"Wilcoxon p={s_ndcg['wilcoxon_pvalue']:.4f} | "
        f"W/L/T={s_ndcg['wins']}/{s_ndcg['losses']}/{s_ndcg['ties']}"
    )


if __name__ == "__main__":
    main()
