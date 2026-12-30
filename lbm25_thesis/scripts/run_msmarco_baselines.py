"""Low-RAM sparse baseline runner for MS MARCO (BM25L, BM25+, BM25+RM3).

Runs each method in an isolated subprocess for accurate RSS measurement,
reusing the cached `MmapInvertedIndex` and byte-offset `DiskCorpusReader`.

Note on BM25F:
    BEIR's MS MARCO `corpus.jsonl` contains no `title` field (all titles are
    empty strings), so fielded BM25F collapses identically to single-field BM25.
"""

from __future__ import annotations

import argparse
import gc
import json
import os
import subprocess
import sys
import time
from pathlib import Path
from typing import Dict, List

import numpy as np
import pandas as pd
import psutil
from tqdm import tqdm

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from lbm25.baselines import BM25LRetriever, BM25PlusRetriever, BM25RM3Retriever
from lbm25.bm25 import BM25Retriever
from lbm25.config import load_config, set_seed
from lbm25.data import load_qrels
from lbm25.metrics import evaluate_run, ndcg_at_k, recall_at_k, reciprocal_rank
from lbm25.mmap_index import DiskCorpusReader, MmapInvertedIndex
from lbm25.preprocessing import SparsePreprocessor
from lbm25.stats import paired_significance

METHOD_META = {
    "bm25l": ("BM25L", "bm25l"),
    "bm25plus": ("BM25+", "bm25plus"),
    "rm3": ("BM25+RM3", "bm25_rm3"),
}

METHOD_ORDER = ["BM25", "BM25L", "BM25+", "BM25+RM3", "LBM25"]


def rss_mb() -> float:
    return psutil.Process(os.getpid()).memory_info().rss / (1024.0 * 1024.0)


def _merge_summary_row(summary_path: Path, new_row: Dict) -> pd.DataFrame:
    if summary_path.exists():
        df = pd.read_csv(summary_path)
        df = df[df["method"] != new_row["method"]]
        df = pd.concat([df, pd.DataFrame([new_row])], ignore_index=True)
    else:
        df = pd.DataFrame([new_row])
    order_map = {m: i for i, m in enumerate(METHOD_ORDER)}
    df["_ord"] = df["method"].map(lambda m: order_map.get(m, 99))
    df = df.sort_values("_ord").drop(columns=["_ord"]).reset_index(drop=True)
    df.to_csv(summary_path, index=False)
    return df


def run_single_method(method_key: str, split: str, max_queries: int = 0) -> None:
    cfg = load_config(PROJECT_ROOT / "config.yaml")
    set_seed(cfg["seed"])

    data_dir = PROJECT_ROOT / cfg["paths"]["data_dir"] / "msmarco"
    cache_dir = PROJECT_ROOT / cfg["paths"]["cache_dir"]
    results_dir = PROJECT_ROOT / cfg["paths"]["results_dir"]
    results_dir.mkdir(parents=True, exist_ok=True)
    index_dir = cache_dir / "msmarco_mmap_index"

    method_name, file_slug = METHOD_META[method_key]
    preprocessor = SparsePreprocessor()
    t_setup = time.perf_counter()
    index = MmapInvertedIndex(index_dir)

    corpus_reader = None
    if method_key == "bm25l":
        retriever = BM25LRetriever(
            index=index,
            preprocessor=preprocessor,
            k1=float(cfg["bm25l"]["k1"]),
            b=float(cfg["bm25l"]["b"]),
            delta=float(cfg["bm25l"]["delta"]),
        )
    elif method_key == "bm25plus":
        retriever = BM25PlusRetriever(
            index=index,
            preprocessor=preprocessor,
            k1=float(cfg["bm25_plus"]["k1"]),
            b=float(cfg["bm25_plus"]["b"]),
            delta=float(cfg["bm25_plus"]["delta"]),
        )
    elif method_key == "rm3":
        bm25 = BM25Retriever(
            index=index,
            preprocessor=preprocessor,
            k1=float(cfg["bm25"]["k1"]),
            b=float(cfg["bm25"]["b"]),
        )
        corpus_reader = DiskCorpusReader(
            jsonl_path=data_dir / "corpus.jsonl",
            offsets_path=index_dir / "corpus_offsets.npy",
            doc_ids_npy=index_dir / "doc_ids.npy",
        )
        retriever = BM25RM3Retriever(
            bm25=bm25,
            corpus=corpus_reader,  # type: ignore[arg-type]
            preprocessor=preprocessor,
            fb_docs=int(cfg["rm3"]["fb_docs"]),
            fb_terms=int(cfg["rm3"]["fb_terms"]),
            orig_weight=float(cfg["rm3"]["orig_weight"]),
        )
    else:
        raise ValueError(f"Unsupported method_key: {method_key}")
    setup_time = time.perf_counter() - t_setup

    qrels = load_qrels(data_dir, split=split)
    needed_qids = set(qrels.keys())
    split_queries: Dict[str, str] = {}
    with (data_dir / "queries.jsonl").open("r", encoding="utf-8") as f:
        for line in f:
            row = json.loads(line)
            qid = str(row["_id"])
            if qid in needed_qids:
                split_queries[qid] = row.get("text", "") or ""
    split_qrels = {qid: qrels[qid] for qid in split_queries.keys()}
    del qrels, needed_qids
    if max_queries > 0:
        keep = list(split_queries.keys())[:max_queries]
        split_queries = {qid: split_queries[qid] for qid in keep}
        split_qrels = {qid: split_qrels[qid] for qid in keep}

    top_k = int(cfg["evaluation"]["top_k_retrieve"])
    print(f"\n--- Running {method_name} on MS MARCO ({split}, {len(split_queries)} queries, streaming eval) ---")
    pq_path = results_dir / f"stage4_msmarco_{split}_{file_slug}_per_query.csv"
    ckpt_path = results_dir / f"stage4_msmarco_{split}_{file_slug}_partial.csv"
    per_q: Dict[str, Dict[str, float]] = {}
    lats: List[float] = []

    # Resume from partial checkpoint if present (full runs only)
    if max_queries == 0 and ckpt_path.exists():
        prev = pd.read_csv(ckpt_path, dtype={"query_id": str})
        for _, row_p in prev.iterrows():
            qid_p = str(row_p["query_id"])
            per_q[qid_p] = {
                "ndcg@10": float(row_p["ndcg@10"]),
                "recall@10": float(row_p["recall@10"]),
                "recall@100": float(row_p["recall@100"]),
                "mrr": float(row_p["mrr"]),
            }
            if "latency_ms" in prev.columns and pd.notna(row_p["latency_ms"]):
                lats.append(float(row_p["latency_ms"]))
                lat_map[qid_p] = float(row_p["latency_ms"])
        print(f"Resumed {len(per_q)}/{len(split_queries)} queries from {ckpt_path.name}")

    lat_map: Dict[str, float] = {}
    try:
        done_since_save = 0
        for qid, qtext in tqdm(split_queries.items(), desc=f"{method_name} search", unit="q"):
            if qid in per_q:
                continue
            t0 = time.perf_counter()
            hits = retriever.search(qtext, top_k=top_k)
            lat_ms = (time.perf_counter() - t0) * 1000.0
            lats.append(lat_ms)
            lat_map[qid] = lat_ms

            qrel = split_qrels.get(qid, {})
            if any(rel > 0 for rel in qrel.values()):
                ranked = [doc_id for doc_id, _ in hits]
                per_q[qid] = {
                    "ndcg@10": ndcg_at_k(ranked, qrel, k=10),
                    "recall@10": recall_at_k(ranked, qrel, k=10),
                    "recall@100": recall_at_k(ranked, qrel, k=100),
                    "mrr": reciprocal_rank(ranked, qrel),
                }
            del hits
            done_since_save += 1
            if max_queries == 0 and done_since_save >= 250:
                df_part = pd.DataFrame.from_dict(per_q, orient="index")
                df_part.index.name = "query_id"
                df_part["latency_ms"] = [lat_map.get(str(q), np.nan) for q in df_part.index]
                tmp_path = ckpt_path.with_suffix(".csv.tmp")
                df_part.to_csv(tmp_path)
                os.replace(tmp_path, ckpt_path)
                done_since_save = 0
                gc.collect()
    finally:
        if corpus_reader is not None:
            corpus_reader.close()

    mem_mb = rss_mb()
    metric_names = ("ndcg@10", "recall@10", "recall@100", "mrr")
    summary = (
        {m: float(np.mean([sc[m] for sc in per_q.values()])) for m in metric_names}
        if per_q
        else {m: 0.0 for m in metric_names}
    )
    mean_lat = float(np.mean(lats)) if lats else 0.0
    print(
        f"[{method_name:8s}] NDCG@10={summary['ndcg@10']:.4f} | "
        f"Recall@10={summary['recall@10']:.4f} | "
        f"Recall@100={summary['recall@100']:.4f} | "
        f"MRR={summary['mrr']:.4f} | "
        f"Latency={mean_lat:.2f} ms/q | RSS={mem_mb:.1f} MB | Setup={setup_time:.1f}s"
    )

    if max_queries > 0:
        print("(Smoke test — results not saved to summary CSV.)")
        return

    pq_df = pd.DataFrame.from_dict(per_q, orient="index")
    pq_df.index.name = "query_id"
    pq_df.to_csv(pq_path)
    ckpt_path.unlink(missing_ok=True)

    row = {
        "dataset": "msmarco",
        "split": split,
        "method": method_name,
        "num_queries": len(per_q),
        **summary,
        "mean_latency_ms": mean_lat,
        "memory_mb": mem_mb,
    }
    _merge_summary_row(results_dir / f"stage4_msmarco_{split}_summary.csv", row)


def update_significance_tables(split: str) -> None:
    cfg = load_config(PROJECT_ROOT / "config.yaml")
    alpha = float(cfg["evaluation"]["alpha"])
    results_dir = PROJECT_ROOT / cfg["paths"]["results_dir"]

    method_files = {
        "BM25": results_dir / f"stage4_msmarco_{split}_bm25_per_query.csv",
        "BM25L": results_dir / f"stage4_msmarco_{split}_bm25l_per_query.csv",
        "BM25+": results_dir / f"stage4_msmarco_{split}_bm25plus_per_query.csv",
        "BM25+RM3": results_dir / f"stage4_msmarco_{split}_bm25_rm3_per_query.csv",
        "LBM25": results_dir / f"stage4_msmarco_{split}_lbm25_per_query.csv",
    }
    loaded: Dict[str, pd.DataFrame] = {}
    for name, path in method_files.items():
        if path.exists():
            df = pd.read_csv(path, dtype={"query_id": str}).set_index("query_id")
            loaded[name] = df

    if "BM25" not in loaded or "LBM25" not in loaded:
        print(f"Missing BM25/LBM25 per-query CSVs for MS MARCO {split}; skipping significance.")
        return

    metrics = ("ndcg@10", "recall@10", "recall@100", "mrr")

    # 1. Every method vs BM25
    vs_bm25_rows = []
    bm25_df = loaded["BM25"]
    for name, df in loaded.items():
        if name == "BM25":
            continue
        qids = [q for q in bm25_df.index if q in df.index]
        for metric in metrics:
            sig = paired_significance(
                df.loc[qids, metric].to_numpy(),
                bm25_df.loc[qids, metric].to_numpy(),
                alpha=alpha,
            )
            vs_bm25_rows.append(
                {
                    "dataset": "msmarco",
                    "split": split,
                    "method_a": name,
                    "method_b": "BM25",
                    "metric": metric,
                    **sig,
                }
            )
    pd.DataFrame(vs_bm25_rows).to_csv(
        results_dir / f"stage4_msmarco_{split}_significance_vs_bm25.csv", index=False
    )

    # 2. LBM25 vs every other method
    vs_all_rows = []
    lbm25_df = loaded["LBM25"]
    for name, df in loaded.items():
        if name == "LBM25":
            continue
        qids = [q for q in lbm25_df.index if q in df.index]
        for metric in metrics:
            sig = paired_significance(
                lbm25_df.loc[qids, metric].to_numpy(),
                df.loc[qids, metric].to_numpy(),
                alpha=alpha,
            )
            vs_all_rows.append(
                {
                    "dataset": "msmarco",
                    "split": split,
                    "method_a": "LBM25",
                    "method_b": name,
                    "metric": metric,
                    **sig,
                }
            )
    pd.DataFrame(vs_all_rows).to_csv(
        results_dir / f"stage4_msmarco_{split}_lbm25_vs_all_significance.csv", index=False
    )
    print(f"Updated significance tables for MS MARCO {split} ({len(loaded)} methods).")


def main() -> None:
    parser = argparse.ArgumentParser(description="Run mmap sparse baselines on MS MARCO.")
    parser.add_argument("--split", choices=("test", "dev"), default="test")
    parser.add_argument(
        "--methods",
        nargs="+",
        choices=("bm25l", "bm25plus", "rm3"),
        default=["bm25l", "bm25plus", "rm3"],
    )
    parser.add_argument("--worker", action="store_true", help="Internal: run single method in-process.")
    parser.add_argument("--max-queries", type=int, default=0)
    args = parser.parse_args()

    if args.worker:
        assert len(args.methods) == 1
        run_single_method(args.methods[0], split=args.split, max_queries=args.max_queries)
        return

    for m in args.methods:
        cmd = [
            sys.executable,
            __file__,
            "--split",
            args.split,
            "--methods",
            m,
            "--worker",
        ]
        if args.max_queries > 0:
            cmd += ["--max-queries", str(args.max_queries)]
        print(f"\n=== Launching isolated worker: {m} ({args.split}) ===", flush=True)
        res = subprocess.run(cmd, cwd=str(PROJECT_ROOT))
        if res.returncode != 0:
            raise RuntimeError(f"Worker failed for {m} on {args.split} (exit {res.returncode})")

    if args.max_queries == 0:
        update_significance_tables(args.split)


if __name__ == "__main__":
    main()
