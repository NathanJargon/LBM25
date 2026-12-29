"""Resumable low-RAM Dense-HNSW runner for TREC-COVID (171,332 documents).

Encodes document texts with `all-MiniLM-L6-v2` into a float32 memmap with chunked
progress checkpoints so encoding can safely resume after interruption. Then builds
a FAISS `IndexHNSWFlat` index (cosine via inner product on L2-normalized vectors),
evaluates the 50 TREC-COVID test queries, and merges the result into Stage 4 CSVs.
"""

from __future__ import annotations

import argparse
import gc
import json
import os
import sys
import time
from pathlib import Path

import faiss
import numpy as np
import pandas as pd
import psutil
from tqdm import tqdm

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from lbm25.config import load_config, set_seed
from lbm25.data import load_corpus, load_qrels, load_queries
from lbm25.metrics import evaluate_run
from lbm25.stats import paired_significance
from lbm25.vocab_embeddings import SentenceTransformerEncoder, l2_normalize_rows

METHOD_ORDER = ["BM25", "BM25L", "BM25+", "BM25F", "BM25+RM3", "Dense-HNSW", "LBM25"]


def rss_mb() -> float:
    return psutil.Process(os.getpid()).memory_info().rss / (1024.0 * 1024.0)


def main() -> None:
    parser = argparse.ArgumentParser(description="Resumable Dense-HNSW runner for TREC-COVID.")
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--chunk-size", type=int, default=2048)
    parser.add_argument("--bench-chunks", type=int, default=0, help="Benchmark N chunks and exit.")
    args = parser.parse_args()

    cfg = load_config(PROJECT_ROOT / "config.yaml")
    set_seed(cfg["seed"])

    data_dir = PROJECT_ROOT / cfg["paths"]["data_dir"] / "trec-covid"
    cache_dir = PROJECT_ROOT / cfg["paths"]["cache_dir"]
    results_dir = PROJECT_ROOT / cfg["paths"]["results_dir"]
    runs_dir = results_dir / "stage4_trec-covid_test_runs"
    cache_dir.mkdir(parents=True, exist_ok=True)
    runs_dir.mkdir(parents=True, exist_ok=True)

    model_name = str(cfg["dense"]["model_name"])
    model_slug = model_name.replace("/", "_")
    m = int(cfg["dense"]["hnsw_m"])
    ef_c = int(cfg["dense"]["hnsw_ef_construction"])
    ef_s = int(cfg["dense"]["hnsw_ef_search"])
    top_k = int(cfg["evaluation"]["top_k_retrieve"])
    alpha = float(cfg["evaluation"]["alpha"])

    emb_path = cache_dir / f"trec-covid_doc_embs_{model_slug}.npy"
    ids_path = cache_dir / f"trec-covid_doc_ids_{model_slug}.json"
    ckpt_path = cache_dir / f"trec-covid_doc_embs_{model_slug}.progress.json"
    hnsw_path = cache_dir / f"trec-covid_faiss_hnsw_{model_slug}_m{m}_ef{ef_c}.index"

    t_setup_start = time.perf_counter()
    print("Loading TREC-COVID corpus ...")
    corpus = load_corpus(data_dir)
    doc_ids = list(corpus.keys())
    n = len(doc_ids)
    dim = 384

    encoder = SentenceTransformerEncoder(model_name=model_name, device="cpu")

    # Build/resume document embeddings
    if hnsw_path.exists() and ids_path.exists():
        cached_ids = json.loads(ids_path.read_text(encoding="utf-8"))
        if cached_ids == doc_ids:
            print(f"Loading cached FAISS HNSW index from {hnsw_path} ...")
            index = faiss.read_index(str(hnsw_path))
        else:
            index = None
    else:
        index = None

    if index is None:
        if not (emb_path.exists() and ids_path.exists() and not ckpt_path.exists()):
            start_idx = 0
            if ckpt_path.exists() and emb_path.exists():
                ckpt = json.loads(ckpt_path.read_text(encoding="utf-8"))
                if ckpt.get("total") == n:
                    start_idx = int(ckpt.get("done", 0))
                    print(f"Resuming TREC-COVID embedding encoding at {start_idx:,}/{n:,} ...")

            if start_idx == 0:
                mm = np.lib.format.open_memmap(
                    emb_path, mode="w+", dtype=np.float32, shape=(n, dim)
                )
                ids_path.write_text(json.dumps(doc_ids), encoding="utf-8")
            else:
                mm = np.lib.format.open_memmap(emb_path, mode="r+")

            t0 = time.perf_counter()
            chunks_done = 0
            for pos in tqdm(
                range(start_idx, n, args.chunk_size),
                desc="Encoding TREC-COVID docs",
                unit="chunk",
            ):
                end = min(pos + args.chunk_size, n)
                texts = []
                for did in doc_ids[pos:end]:
                    doc = corpus[did]
                    title = (doc.get("title") or "").strip()
                    text = (doc.get("text") or "").strip()
                    texts.append(f"{title} {text}".strip() if title else text)
                embs = encoder.encode(texts, batch_size=args.batch_size, show_progress_bar=False)
                embs = l2_normalize_rows(embs).astype(np.float32)
                mm[pos:end] = embs
                mm.flush()
                ckpt_path.write_text(json.dumps({"done": end, "total": n}), encoding="utf-8")
                chunks_done += 1

                if args.bench_chunks > 0 and chunks_done >= args.bench_chunks:
                    elapsed = time.perf_counter() - t0
                    encoded = end - start_idx
                    rate = encoded / max(elapsed, 1e-6)
                    eta_min = ((n - end) / max(rate, 1e-6)) / 60.0
                    print(
                        f"Bench: {encoded} docs in {elapsed:.1f}s ({rate:.1f} docs/s) | "
                        f"Est. remaining: {eta_min:.1f} min | RSS={rss_mb():.1f} MB"
                    )
                    del mm
                    return

            del mm
            ckpt_path.unlink(missing_ok=True)
            print(f"Finished encoding {n:,} TREC-COVID docs in {(time.perf_counter()-t0)/60:.1f} min.")

        # Free corpus text RAM before building HNSW graph
        del corpus
        gc.collect()

        print("Building FAISS IndexHNSWFlat ...")
        doc_embs = np.ascontiguousarray(np.load(emb_path), dtype=np.float32)
        index = faiss.IndexHNSWFlat(dim, m, faiss.METRIC_INNER_PRODUCT)
        index.hnsw.efConstruction = ef_c
        index.add(doc_embs)
        faiss.write_index(index, str(hnsw_path))
        del doc_embs
        gc.collect()
        print(f"Saved HNSW index to {hnsw_path} | RSS={rss_mb():.1f} MB")
    else:
        del corpus
        gc.collect()

    setup_time = time.perf_counter() - t_setup_start
    index.hnsw.efSearch = max(ef_s, top_k)

    queries = load_queries(data_dir)
    qrels = load_qrels(data_dir, split="test")
    test_queries = {qid: queries[qid] for qid in qrels.keys() if qid in queries}
    test_qrels = {qid: qrels[qid] for qid in test_queries.keys()}

    run = {}
    lats = []
    for qid, qtext in tqdm(test_queries.items(), desc="Dense-HNSW search", unit="q"):
        t0 = time.perf_counter()
        v_q = encoder.encode([qtext], batch_size=1, show_progress_bar=False)
        v_q = np.ascontiguousarray(l2_normalize_rows(v_q), dtype=np.float32)
        sims, labels = index.search(v_q, min(top_k, n))
        res = [
            (doc_ids[int(idx)], float(sim))
            for idx, sim in zip(labels[0], sims[0])
            if int(idx) >= 0
        ]
        res.sort(key=lambda pair: (-pair[1], pair[0]))
        run[qid] = res
        lats.append((time.perf_counter() - t0) * 1000.0)

    mem_mb = rss_mb()
    summary, per_q = evaluate_run(run, test_qrels)
    mean_lat = float(np.mean(lats))
    print(
        f"[Dense-HNSW] NDCG@10={summary['ndcg@10']:.4f} | "
        f"Recall@10={summary['recall@10']:.4f} | "
        f"Recall@100={summary['recall@100']:.4f} | "
        f"MRR={summary['mrr']:.4f} | "
        f"Latency={mean_lat:.2f} ms/q | RSS={mem_mb:.1f} MB"
    )

    # Save per-query CSV and summary JSON matching Stage 4 convention
    pq_path = runs_dir / "densehnsw_per_query.csv"
    pq_df = pd.DataFrame.from_dict(per_q, orient="index")
    pq_df.index.name = "query_id"
    pq_df.to_csv(pq_path)

    # Merge into stage4_trec-covid_summary.csv
    sum_path = results_dir / "stage4_trec-covid_summary.csv"
    new_row = {
        "dataset": "trec-covid",
        "split": "test",
        "method": "Dense-HNSW",
        "num_queries": len(per_q),
        **summary,
        "mean_latency_ms": mean_lat,
        "memory_mb": mem_mb,
        "setup_time_s": setup_time,
    }
    (runs_dir / "densehnsw_summary.json").write_text(
        json.dumps(new_row, indent=2), encoding="utf-8"
    )
    if sum_path.exists():
        df = pd.read_csv(sum_path)
        df = df[df["method"] != "Dense-HNSW"]
        df = pd.concat([df, pd.DataFrame([new_row])], ignore_index=True)
    else:
        df = pd.DataFrame([new_row])
    order_map = {name: i for i, name in enumerate(METHOD_ORDER)}
    df["_ord"] = df["method"].map(lambda name: order_map.get(name, 99))
    df = df.sort_values("_ord").drop(columns=["_ord"]).reset_index(drop=True)
    df.to_csv(sum_path, index=False)

    # Update significance CSVs if BM25 & LBM25 per-query files exist
    bm25_pq_path = runs_dir / "bm25_per_query.csv"
    lbm25_pq_path = runs_dir / "lbm25_per_query.csv"
    if bm25_pq_path.exists():
        bm25_df = pd.read_csv(bm25_pq_path, dtype={"query_id": str}).set_index("query_id")
        dense_df = pd.read_csv(pq_path, dtype={"query_id": str}).set_index("query_id")
        qids = [q for q in bm25_df.index if q in dense_df.index]
        sig_bm25_path = results_dir / "stage4_trec-covid_significance_vs_bm25.csv"
        existing = pd.read_csv(sig_bm25_path) if sig_bm25_path.exists() else pd.DataFrame()
        if not existing.empty:
            existing = existing[existing["method_a"] != "Dense-HNSW"]
        rows = []
        for metric in ("ndcg@10", "recall@10", "recall@100", "mrr"):
            sig = paired_significance(
                dense_df.loc[qids, metric].to_numpy(),
                bm25_df.loc[qids, metric].to_numpy(),
                alpha=alpha,
            )
            rows.append(
                {
                    "dataset": "trec-covid",
                    "split": "test",
                    "method_a": "Dense-HNSW",
                    "method_b": "BM25",
                    "metric": metric,
                    **sig,
                }
            )
        pd.concat([existing, pd.DataFrame(rows)], ignore_index=True).to_csv(
            sig_bm25_path, index=False
        )

    if lbm25_pq_path.exists():
        lbm25_df = pd.read_csv(lbm25_pq_path, dtype={"query_id": str}).set_index("query_id")
        dense_df = pd.read_csv(pq_path, dtype={"query_id": str}).set_index("query_id")
        qids = [q for q in lbm25_df.index if q in dense_df.index]
        sig_all_path = results_dir / "stage4_trec-covid_lbm25_vs_all_significance.csv"
        existing = pd.read_csv(sig_all_path) if sig_all_path.exists() else pd.DataFrame()
        if not existing.empty:
            existing = existing[existing["method_b"] != "Dense-HNSW"]
        rows = []
        for metric in ("ndcg@10", "recall@10", "recall@100", "mrr"):
            sig = paired_significance(
                lbm25_df.loc[qids, metric].to_numpy(),
                dense_df.loc[qids, metric].to_numpy(),
                alpha=alpha,
            )
            rows.append(
                {
                    "dataset": "trec-covid",
                    "split": "test",
                    "method_a": "LBM25",
                    "method_b": "Dense-HNSW",
                    "metric": metric,
                    **sig,
                }
            )
        pd.concat([existing, pd.DataFrame(rows)], ignore_index=True).to_csv(
            sig_all_path, index=False
        )
    print("Updated TREC-COVID summary and significance CSVs.")


if __name__ == "__main__":
    main()
