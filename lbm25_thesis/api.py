"""FastAPI backend serving live BM25 vs LBM25 retrieval and thesis CSV results."""

from __future__ import annotations

import json
import sys
import threading
import time
from collections import OrderedDict
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional
from urllib.parse import quote_plus

import requests

import numpy as np
import pandas as pd
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

PROJECT_ROOT = Path(__file__).resolve().parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from lbm25.bm25 import BM25Retriever
from lbm25.config import load_config, set_seed
from lbm25.data import load_corpus, load_qrels, load_queries
from lbm25.index import InvertedIndex
from lbm25.lbm25 import LBM25Retriever
from lbm25.mmap_index import MmapInvertedIndex
from lbm25.preprocessing import SparsePreprocessor, stem_token
from lbm25.vocab_embeddings import SentenceTransformerEncoder, VocabularyMatrix

CFG = load_config(PROJECT_ROOT / "config.yaml")
set_seed(CFG["seed"])

DATA_DIR = PROJECT_ROOT / CFG["paths"]["data_dir"]
CACHE_DIR = PROJECT_ROOT / CFG["paths"]["cache_dir"]
RESULTS_DIR = PROJECT_ROOT / CFG["paths"]["results_dir"]
MODEL_NAME = str(CFG["lbm25"]["model_name"])

DATASET_META: Dict[str, Dict[str, Any]] = {
    "scifact": {
        "label": "SciFact",
        "subtitle": "Biomedical claim verification abstracts",
        "split": "test",
        "default_doc_count": 5183,
        "summary_csv": "stage3_scifact_summary.csv",
        "significance_csv": "stage3_scifact_lbm25_vs_all_significance.csv",
        "drift_csv": "stage3_scifact_lbm25_query_drift.csv",
    },
    "trec-covid": {
        "label": "TREC-COVID",
        "subtitle": "COVID-19 scientific literature (CORD-19)",
        "split": "test",
        "default_doc_count": 171332,
        "summary_csv": "stage4_trec-covid_summary.csv",
        "significance_csv": "stage4_trec-covid_lbm25_vs_all_significance.csv",
        "drift_csv": "stage4_trec-covid_lbm25_query_drift.csv",
    },
    "msmarco": {
        "label": "MS MARCO",
        "subtitle": "General web passages (Bing search queries)",
        "split": "test",
        "default_doc_count": 8841823,
        "summary_csv": "stage4_msmarco_test_summary.csv",
        "significance_csv": "stage4_msmarco_test_significance.csv",
        "drift_csv": "stage4_msmarco_test_lbm25_query_drift.csv",
        "is_mmap": True,
    },
}

WIKI_API_URL = "https://en.wikipedia.org/w/api.php"
WIKI_HEADERS = {"User-Agent": "LBM25-Thesis-Explorer/1.1 (educational research demo)"}
WIKI_CACHE_TTL_S = 600.0
WIKI_CACHE_MAX = 16


@dataclass
class WikiBundle:
    corpus: Dict[str, Dict[str, Any]]
    index: InvertedIndex
    bm25: BM25Retriever
    vocab_matrix: VocabularyMatrix
    timestamp: float


class DiskJsonlCorpus:
    """Zero-RAM random-access reader for corpus.jsonl using precomputed byte offsets."""

    def __init__(self, jsonl_path: Path, offsets_path: Path, doc_ids_npy: Path) -> None:
        self.jsonl_path = jsonl_path
        self.offsets = np.load(offsets_path, mmap_mode="r")
        self.doc_ids = np.load(doc_ids_npy, mmap_mode="r")
        self._lock = threading.Lock()
        self._fh = jsonl_path.open("rb")
        # Build lookup cache lazily; for numeric sorted/unsorted IDs, we look up via index
        self._id_to_row: Dict[str, int] | None = None

    def get(self, doc_id: str, default: Dict[str, str] | None = None) -> Dict[str, str]:
        row_idx = self._find_row(doc_id)
        if row_idx is None:
            return default if default is not None else {}
        offset = int(self.offsets[row_idx])
        with self._lock:
            self._fh.seek(offset)
            line = self._fh.readline()
        row = json.loads(line.decode("utf-8"))
        return {
            "title": (row.get("title") or "").strip(),
            "text": (row.get("text") or "").strip(),
        }

    def _find_row(self, doc_id: str) -> Optional[int]:
        try:
            target = int(doc_id)
        except ValueError:
            return None
        # MS MARCO passage IDs are normally sequential [0..N-1]; fast O(1) check first
        if 0 <= target < len(self.doc_ids) and int(self.doc_ids[target]) == target:
            return target
        # Fallback: binary search if sorted, else searchsorted/linear
        pos = int(np.searchsorted(self.doc_ids, target))
        if pos < len(self.doc_ids) and int(self.doc_ids[pos]) == target:
            return pos
        matches = np.flatnonzero(self.doc_ids == target)
        return int(matches[0]) if len(matches) > 0 else None


@dataclass
class DatasetBundle:
    name: str
    corpus: Any
    queries: Dict[str, str]
    qrels: Dict[str, Dict[str, int]]
    index: Any
    bm25: BM25Retriever
    vocab_matrix: VocabularyMatrix
    lbm25: LBM25Retriever
    query_text_to_id: Dict[str, str]


class EngineState:
    def __init__(self) -> None:
        self.lock = threading.Lock()
        self.preprocessor = SparsePreprocessor()
        self.encoder: Optional[SentenceTransformerEncoder] = None
        self.bundles: Dict[str, DatasetBundle] = {}
        self.wiki_cache: "OrderedDict[str, WikiBundle]" = OrderedDict()

    def get_wiki_bundle(self, query: str) -> WikiBundle:
        key = " ".join(query.lower().split())
        now = time.time()
        with self.lock:
            cached = self.wiki_cache.get(key)
            if cached is not None and (now - cached.timestamp) < WIKI_CACHE_TTL_S:
                self.wiki_cache.move_to_end(key)
                return cached

        # Fetch up to 36 real Wikipedia articles matching the query.
        # Falls back to stripped keywords / OR query when strict phrase AND returns too few hits.
        def _wiki_search(srquery: str) -> List[Dict[str, Any]]:
            resp = requests.get(
                WIKI_API_URL,
                params={
                    "action": "query",
                    "list": "search",
                    "srsearch": srquery,
                    "srlimit": 36,
                    "format": "json",
                },
                headers=WIKI_HEADERS,
                timeout=12,
            )
            resp.raise_for_status()
            return resp.json().get("query", {}).get("search", [])

        try:
            hits = _wiki_search(query)
            if len(hits) < 12:
                q_toks = self.preprocessor.tokenize(query)
                seen = {str(h["pageid"]) for h in hits if "pageid" in h}
                # Try OR across key query tokens so multi-word queries return rich candidates
                if len(q_toks) >= 2:
                    or_hits = _wiki_search(" OR ".join(q_toks))
                    for h in or_hits:
                        pid = str(h.get("pageid", ""))
                        if pid and pid not in seen:
                            hits.append(h)
                            seen.add(pid)
                        if len(hits) >= 36:
                            break
        except requests.RequestException as exc:
            raise HTTPException(
                status_code=502,
                detail=f"Could not reach Wikipedia API: {exc}",
            ) from exc

        page_ids = [str(h["pageid"]) for h in hits if "pageid" in h]
        if not page_ids:
            raise HTTPException(
                status_code=404,
                detail="No Wikipedia articles matched that query. Try broader keywords.",
            )

        # Fetch full intro summaries & official URLs in batches of 20 (MediaWiki exintro limit)
        corpus: Dict[str, Dict[str, Any]] = {}
        for i in range(0, len(page_ids), 20):
            batch = page_ids[i : i + 20]
            try:
                p_resp = requests.get(
                    WIKI_API_URL,
                    params={
                        "action": "query",
                        "prop": "extracts|info",
                        "exintro": 1,
                        "explaintext": 1,
                        "exlimit": 20,
                        "inprop": "url",
                        "pageids": "|".join(batch),
                        "format": "json",
                    },
                    headers=WIKI_HEADERS,
                    timeout=12,
                )
                p_resp.raise_for_status()
                pages = p_resp.json().get("query", {}).get("pages", {})
            except requests.RequestException as exc:
                raise HTTPException(
                    status_code=502,
                    detail=f"Could not fetch Wikipedia extracts: {exc}",
                ) from exc

            for pid in batch:
                p = pages.get(pid)
                if not p or "missing" in p:
                    continue
                title = (p.get("title") or "").strip()
                extract = (p.get("extract") or "").strip()
                url = (p.get("fullurl") or "").strip()
                if not title or not extract:
                    continue
                corpus[pid] = {
                    "title": title,
                    "text": extract,
                    "metadata": {"url": url} if url else {},
                }

        if not corpus:
            raise HTTPException(
                status_code=404,
                detail="Wikipedia returned no readable article summaries for this query.",
            )

        index = InvertedIndex.build(corpus, self.preprocessor)
        bm25 = BM25Retriever(
            index=index,
            preprocessor=self.preprocessor,
            k1=float(CFG["bm25"]["k1"]),
            b=float(CFG["bm25"]["b"]),
        )
        encoder = self.get_encoder()
        embs = encoder.encode(index.vocab, batch_size=256, show_progress_bar=False)
        vocab_matrix = VocabularyMatrix(
            terms=index.vocab,
            embeddings=np.asarray(embs, dtype=np.float32),
            model_name=MODEL_NAME,
        )
        bundle = WikiBundle(
            corpus=corpus,
            index=index,
            bm25=bm25,
            vocab_matrix=vocab_matrix,
            timestamp=now,
        )
        with self.lock:
            self.wiki_cache[key] = bundle
            self.wiki_cache.move_to_end(key)
            while len(self.wiki_cache) > WIKI_CACHE_MAX:
                self.wiki_cache.popitem(last=False)
        return bundle

    def get_encoder(self) -> SentenceTransformerEncoder:
        if self.encoder is None:
            self.encoder = SentenceTransformerEncoder(model_name=MODEL_NAME, device="cpu")
        return self.encoder

    def load_frozen_params(self) -> Dict[str, Any]:
        path = RESULTS_DIR / "frozen_lbm25_params.json"
        if path.exists():
            return json.loads(path.read_text(encoding="utf-8"))
        return {
            "tau": 0.2,
            "k": 3,
            "lambda": float(CFG["lbm25"]["lambda_weight"]),
            "tuned_on": "default",
        }

    def get_bundle(self, dataset: str) -> DatasetBundle:
        if dataset not in DATASET_META:
            raise HTTPException(status_code=404, detail=f"Unknown dataset: {dataset}")
        with self.lock:
            if dataset in self.bundles:
                return self.bundles[dataset]

            meta = DATASET_META[dataset]
            dataset_dir = DATA_DIR / dataset
            if not (dataset_dir / "corpus.jsonl").exists():
                raise HTTPException(
                    status_code=404,
                    detail=f"Dataset '{dataset}' is not downloaded locally.",
                )

            split = meta["split"]
            all_queries = load_queries(dataset_dir)
            qrels = load_qrels(dataset_dir, split=split)
            split_queries = {
                qid: all_queries[qid] for qid in qrels.keys() if qid in all_queries
            }
            query_text_to_id = {
                qtext.strip().lower(): qid for qid, qtext in split_queries.items()
            }

            encoder = self.get_encoder()
            if meta.get("is_mmap"):
                mmap_dir = CACHE_DIR / f"{dataset}_mmap_index"
                if not (mmap_dir / "meta.json").exists():
                    raise HTTPException(
                        status_code=503,
                        detail=f"Mmap index for '{dataset}' is not built yet.",
                    )
                index = MmapInvertedIndex(mmap_dir)
                corpus = DiskJsonlCorpus(
                    jsonl_path=dataset_dir / "corpus.jsonl",
                    offsets_path=mmap_dir / "corpus_offsets.npy",
                    doc_ids_npy=mmap_dir / "doc_ids.npy",
                )
                model_slug = MODEL_NAME.replace("/", "_")
                min_df = int(CFG["lbm25"]["msmarco_min_df"])
                v_prefix = CACHE_DIR / f"{dataset}_vocab_{model_slug}_mindf{min_df}_fp16"
                vocab_matrix = VocabularyMatrix.load(v_prefix)
            else:
                corpus = load_corpus(dataset_dir)
                idx_cache = CACHE_DIR / f"{dataset}_inverted_index.pkl"
                if idx_cache.exists():
                    index = InvertedIndex.load(idx_cache)
                else:
                    index = InvertedIndex.build_from_jsonl(
                        dataset_dir / "corpus.jsonl", self.preprocessor
                    )
                vocab_matrix = VocabularyMatrix.build_or_load(
                    terms=index.vocab,
                    encoder=encoder,
                    cache_dir=CACHE_DIR,
                    dataset_name=dataset,
                    model_name=MODEL_NAME,
                    min_df=1,
                    use_fp16=False,
                    batch_size=256,
                    show_progress_bar=False,
                )

            bm25 = BM25Retriever(
                index=index,
                preprocessor=self.preprocessor,
                k1=float(CFG["bm25"]["k1"]),
                b=float(CFG["bm25"]["b"]),
            )
            frozen = self.load_frozen_params()
            lbm25 = LBM25Retriever(
                bm25=bm25,
                vocab_matrix=vocab_matrix,
                encoder=encoder,
                tau=float(frozen["tau"]),
                k=int(frozen["k"]),
                lambda_weight=float(frozen["lambda"]),
            )

            bundle = DatasetBundle(
                name=dataset,
                corpus=corpus,
                queries=split_queries,
                qrels=qrels,
                index=index,
                bm25=bm25,
                vocab_matrix=vocab_matrix,
                lbm25=lbm25,
                query_text_to_id=query_text_to_id,
            )
            self.bundles[dataset] = bundle
            return bundle


ENGINE = EngineState()

app = FastAPI(
    title="LBM25 Research Explorer API",
    description="Live BM25 vs LBM25 semantic query expansion retrieval and thesis benchmarks.",
    version="1.1.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


class SearchRequest(BaseModel):
    dataset: str = "scifact"
    query: str = Field(..., min_length=1, max_length=500)
    tau: float = Field(default=0.2, ge=0.0, le=1.0)
    k: int = Field(default=3, ge=1, le=20)
    lambda_weight: float = Field(default=0.3, ge=0.0, le=1.0)
    top_k: int = Field(default=10, ge=1, le=25)


def _df_to_records(path: Path) -> List[Dict[str, Any]]:
    if not path.exists():
        return []
    df = pd.read_csv(path)
    df = df.replace({np.nan: None})
    return df.to_dict(orient="records")


def _active_result_files(dataset: str) -> Dict[str, Path]:
    """Resolve result CSV paths (prefer MS MARCO dev if generated, else test)."""
    meta = DATASET_META[dataset]
    if dataset == "msmarco":
        dev_summary = RESULTS_DIR / "stage4_msmarco_dev_summary.csv"
        if dev_summary.exists():
            return {
                "summary": dev_summary,
                "significance": RESULTS_DIR / "stage4_msmarco_dev_significance.csv",
                "drift": RESULTS_DIR / "stage4_msmarco_dev_lbm25_query_drift.csv",
            }
    return {
        "summary": RESULTS_DIR / meta["summary_csv"],
        "significance": RESULTS_DIR / meta["significance_csv"],
        "drift": RESULTS_DIR / meta["drift_csv"],
    }


def _extract_sample_queries(dataset: str) -> List[Dict[str, Any]]:
    files = _active_result_files(dataset)
    drift_path = files["drift"]
    samples: List[Dict[str, Any]] = []
    if drift_path.exists():
        df = pd.read_csv(drift_path)
        wins = df[df["outcome"] == "win"].sort_values("diff_ndcg@10", ascending=False).head(2)
        losses = df[df["outcome"] == "loss"].sort_values("diff_ndcg@10", ascending=True).head(1)
        ties = df[df["outcome"] == "tie"].head(1)
        for tag, sub in (("Win", wins), ("Loss", losses), ("Neutral", ties)):
            for _, row in sub.iterrows():
                qtext = str(row["query_text"]).strip()
                if qtext:
                    samples.append(
                        {
                            "query_id": str(row["query_id"]),
                            "text": qtext,
                            "tag": tag,
                            "diff_ndcg10": float(row["diff_ndcg@10"]),
                        }
                    )
    # Add an illustrative general-domain sample for MS MARCO
    if dataset == "msmarco":
        samples.append(
            {
                "query_id": "custom-prog",
                "text": "programming software for employment",
                "tag": "General",
                "diff_ndcg10": 0.0,
            }
        )
    return samples


def _clean_display_text(text: str) -> str:
    """Repair occasional double-encoded UTF-8 mojibake for cleaner UI reading only."""
    if not text:
        return ""
    if "â" in text or "Ã" in text:
        try:
            repaired = text.encode("latin-1").decode("utf-8")
            return repaired
        except (UnicodeEncodeError, UnicodeDecodeError):
            pass
    return text


def _derive_display_title_and_snippet(
    title: str, text: str, doc_id: str, max_title: int = 86
) -> tuple[str, str, bool]:
    """Return (display_title, display_snippet, is_derived_title).

    For untitled passages (like BEIR MS MARCO), promotes the first sentence to
    the card headline and shows the remaining text as the snippet so cards look
    like a real search engine instead of 'Document 4542869'.
    """
    clean_title = title.strip()
    clean_text = text.strip()
    if clean_title:
        return clean_title, clean_text, False
    if not clean_text:
        return f"Document {doc_id}", "", True

    # Try splitting on first sentence boundary (. ! ?) followed by whitespace
    import re

    m = re.match(r"^(.{18,140}?[.!?])\s+(.*)$", clean_text, flags=re.DOTALL)
    if m and len(m.group(1)) <= max_title:
        return m.group(1).strip(), m.group(2).strip(), True

    # Fallback: trim cleanly on a word boundary around max_title chars
    if len(clean_text) <= max_title:
        return clean_text, "", True
    cut = clean_text.rfind(" ", 0, max_title)
    if cut < 24:
        cut = max_title
    derived = clean_text[:cut].rstrip(" ,;:-") + "…"
    remainder = clean_text[cut:].lstrip()
    return derived, remainder, True


def _build_article_links(
    dataset: str,
    doc_id: str,
    title: str,
    text: str,
    metadata: Dict[str, Any] | None,
) -> Dict[str, Optional[str]]:
    """Construct verified direct or search-fallback URLs for a retrieved document."""
    meta = metadata or {}
    primary_url: Optional[str] = None
    primary_label: Optional[str] = None
    secondary_url: Optional[str] = None
    secondary_label: Optional[str] = None
    is_direct = False

    if dataset == "trec-covid":
        raw_url = str(meta.get("url") or "").strip()
        if raw_url:
            # CORD-19 occasionally stores semicolon-separated URLs
            for part in raw_url.split(";"):
                cand = part.strip()
                if cand.startswith(("http://", "https://")):
                    primary_url = cand
                    primary_label = "Open Article"
                    is_direct = True
                    break
        pmid = str(meta.get("pubmed_id") or "").strip()
        if pmid and pmid.isdigit():
            pmid_url = f"https://pubmed.ncbi.nlm.nih.gov/{pmid}/"
            if primary_url is None:
                primary_url = pmid_url
                primary_label = "Open on PubMed"
                is_direct = True
            else:
                secondary_url = pmid_url
                secondary_label = "PubMed"
        if primary_url is None and title:
            primary_url = f"https://scholar.google.com/scholar?q={quote_plus(title)}"
            primary_label = "Find on Scholar"
    elif dataset == "wikipedia":
        raw_url = str(meta.get("url") or "").strip()
        if raw_url.startswith(("http://", "https://")):
            primary_url = raw_url
            primary_label = "Open Wikipedia"
            is_direct = True
        elif title:
            primary_url = f"https://en.wikipedia.org/wiki/{quote_plus(title.replace(' ', '_'))}"
            primary_label = "Open Wikipedia"
            is_direct = True
        if title:
            secondary_url = f"https://scholar.google.com/scholar?q={quote_plus(title)}"
            secondary_label = "Google Scholar"
    elif dataset == "scifact":
        if doc_id.isdigit():
            primary_url = f"https://api.semanticscholar.org/CorpusID:{doc_id}"
            primary_label = "Open Article"
            is_direct = True
        if title:
            secondary_url = f"https://scholar.google.com/scholar?q={quote_plus(title)}"
            secondary_label = "Google Scholar"
    else:
        # MS MARCO passages don't include original URLs in BEIR's corpus.jsonl
        snippet = " ".join((title or text).split()[:12])
        if snippet:
            primary_url = f"https://www.google.com/search?q={quote_plus(snippet)}"
            primary_label = "Find on Web"
            secondary_url = f"https://scholar.google.com/scholar?q={quote_plus(snippet)}"
            secondary_label = "Scholar"

    return {
        "article_url": primary_url,
        "article_label": primary_label,
        "secondary_url": secondary_url,
        "secondary_label": secondary_label,
        "is_direct_link": is_direct,
    }


def _get_df(index: Any, term: str) -> int:
    if hasattr(index, "get_df"):
        return int(index.get_df(term))
    return int(index.df.get(term, 0))


@app.get("/api/health")
def health() -> Dict[str, Any]:
    return {
        "status": "ok",
        "model": MODEL_NAME,
        "encoder_loaded": ENGINE.encoder is not None,
        "loaded_datasets": list(ENGINE.bundles.keys()),
    }


@app.get("/api/datasets")
def list_datasets() -> Dict[str, Any]:
    datasets = []
    frozen = ENGINE.load_frozen_params()
    for name, meta in DATASET_META.items():
        data_path = DATA_DIR / name / "corpus.jsonl"
        files = _active_result_files(name)
        summary_path = files["summary"]
        available = data_path.exists()
        if meta.get("is_mmap"):
            available = available and (CACHE_DIR / f"{name}_mmap_index" / "meta.json").exists()
        query_count = None
        if summary_path.exists():
            sdf = pd.read_csv(summary_path)
            if not sdf.empty:
                query_count = int(sdf["num_queries"].iloc[0])
        doc_count = (
            ENGINE.bundles[name].index.N
            if name in ENGINE.bundles
            else meta.get("default_doc_count")
        )

        datasets.append(
            {
                "id": name,
                "label": meta["label"],
                "subtitle": meta["subtitle"],
                "split": meta["split"],
                "available": available,
                "loaded": name in ENGINE.bundles,
                "doc_count": doc_count,
                "query_count": query_count,
                "has_results": summary_path.exists(),
                "is_live_demo": False,
                "sample_queries": _extract_sample_queries(name),
            }
        )
    # Add Live Wikipedia interactive demo option (kept separate from BEIR benchmarks)
    datasets.append(
        {
            "id": "wikipedia",
            "label": "Live Wikipedia",
            "subtitle": "Real-time Wikipedia articles with official titles & direct links (live demo, not a thesis benchmark)",
            "split": "live",
            "available": True,
            "loaded": True,
            "doc_count": None,
            "query_count": None,
            "has_results": False,
            "is_live_demo": True,
            "sample_queries": [
                {"query_id": "wiki-1", "text": "programming software for employment", "tag": "Live", "diff_ndcg10": 0.0},
                {"query_id": "wiki-2", "text": "how do black holes form", "tag": "Live", "diff_ndcg10": 0.0},
                {"query_id": "wiki-3", "text": "renewable energy solar wind storage", "tag": "Live", "diff_ndcg10": 0.0},
                {"query_id": "wiki-4", "text": "machine learning neural networks", "tag": "Live", "diff_ndcg10": 0.0},
            ],
        }
    )
    return {
        "datasets": datasets,
        "frozen_params": frozen,
        "model_name": MODEL_NAME,
    }


@app.post("/api/search")
def search(req: SearchRequest) -> Dict[str, Any]:
    query = req.query.strip()
    if not query:
        raise HTTPException(status_code=400, detail="Query cannot be empty.")

    prep = ENGINE.preprocessor
    corpus_doc_count: Optional[int] = None

    if req.dataset == "wikipedia":
        wb = ENGINE.get_wiki_bundle(query)
        corpus_doc_count = wb.index.N
        encoder = ENGINE.get_encoder()
        lbm25_engine = LBM25Retriever(
            bm25=wb.bm25,
            vocab_matrix=wb.vocab_matrix,
            encoder=encoder,
            tau=req.tau,
            k=req.k,
            lambda_weight=req.lambda_weight,
        )
        bm25_engine = wb.bm25
        active_index = wb.index
        active_corpus = wb.corpus
        matched_qid = None
        qrel_map: Dict[str, int] = {}
    else:
        bundle = ENGINE.get_bundle(req.dataset)
        corpus_doc_count = bundle.index.N
        bm25_engine = bundle.bm25
        lbm25_engine = bundle.lbm25
        active_index = bundle.index
        active_corpus = bundle.corpus
        matched_qid = bundle.query_text_to_id.get(query.lower())
        qrel_map = bundle.qrels.get(matched_qid, {}) if matched_qid else {}

    # 1. Plain BM25
    t0 = time.perf_counter()
    bm25_raw = bm25_engine.search(query, top_k=req.top_k)
    bm25_ms = (time.perf_counter() - t0) * 1000.0

    # 2. LBM25 (encoding + expansion + single-pass scoring)
    t1 = time.perf_counter()
    query_tokens = prep.tokenize(query)
    v_q = lbm25_engine.encode_query(query)
    encode_ms = (time.perf_counter() - t1) * 1000.0

    sims = lbm25_engine.compute_masked_similarities(v_q, query_tokens)
    expansions = lbm25_engine.select_expansion_terms_from_sims(
        sims, tau=req.tau, k=req.k
    )
    lbm25_raw = lbm25_engine.score_from_terms(
        query_tokens=query_tokens,
        expansions=expansions,
        top_k=req.top_k,
        lambda_weight=req.lambda_weight,
    )
    lbm25_ms = (time.perf_counter() - t1) * 1000.0

    # Near-miss candidates below tau
    near_miss: List[Dict[str, Any]] = []
    if len(expansions) < req.k:
        excl_set = {t for t, _ in expansions}
        below_candidates = lbm25_engine.select_expansion_terms_from_sims(
            sims, tau=0.0, k=req.k + 5
        )
        for term, sim in below_candidates:
            if term not in excl_set and sim < req.tau:
                near_miss.append(
                    {
                        "term": term,
                        "similarity": float(sim),
                        "df": _get_df(active_index, term),
                    }
                )
            if len(near_miss) >= 3:
                break

    bm25_ranks = {doc_id: rank for rank, (doc_id, _) in enumerate(bm25_raw, start=1)}
    lbm25_ranks = {doc_id: rank for rank, (doc_id, _) in enumerate(lbm25_raw, start=1)}
    q_token_set = set(query_tokens)
    e_token_set = {term for term, _ in expansions}

    def format_hits(
        raw_hits: List[tuple[str, float]],
        other_ranks: Dict[str, int],
        is_lbm25: bool,
    ) -> List[Dict[str, Any]]:
        formatted = []
        for rank, (doc_id, score) in enumerate(raw_hits, start=1):
            doc = active_corpus.get(doc_id, {})
            title = _clean_display_text((doc.get("title") or "").strip())
            text = _clean_display_text((doc.get("text") or "").strip())
            display_title, display_snippet, is_derived_title = _derive_display_title_and_snippet(
                title, text, doc_id
            )
            metadata = doc.get("metadata") if isinstance(doc, dict) else None
            links = _build_article_links(req.dataset, doc_id, display_title if not is_derived_title else "", text, metadata)
            doc_tokens = set(prep.tokenize(f"{title} {text}"))
            other_rank = other_ranks.get(doc_id)
            rank_delta = (other_rank - rank) if other_rank is not None else None
            rel = qrel_map.get(doc_id)
            formatted.append(
                {
                    "rank": rank,
                    "doc_id": doc_id,
                    "score": float(score),
                    "title": display_title,
                    "snippet": display_snippet,
                    "text": text,
                    "is_derived_title": is_derived_title,
                    "rank_delta": rank_delta if is_lbm25 else None,
                    "is_new": (other_rank is None) if is_lbm25 else False,
                    "matched_query_terms": sorted(doc_tokens & q_token_set),
                    "matched_expansion_terms": sorted(doc_tokens & e_token_set),
                    "relevance": int(rel) if rel is not None else None,
                    **links,
                }
            )
        return formatted

    excluded_stems = sorted({stem_token(t) for t in query_tokens})
    exp_payload = [
        {
            "term": term,
            "similarity": float(sim),
            "df": _get_df(active_index, term),
            "idf": float(bm25_engine.idf.get(term, 0.0)),
        }
        for term, sim in expansions
    ]
    fallback = len(expansions) == 0 or req.lambda_weight == 0.0
    effective_lambda = 0.0 if fallback else float(req.lambda_weight)

    bm25_ids = [d for d, _ in bm25_raw]
    lbm25_ids = [d for d, _ in lbm25_raw]
    new_docs_count = len(set(lbm25_ids) - set(bm25_ids))
    moved_docs_count = sum(
        1
        for doc_id in lbm25_ids
        if doc_id in bm25_ranks and bm25_ranks[doc_id] != lbm25_ranks[doc_id]
    )

    return {
        "dataset": req.dataset,
        "corpus_doc_count": corpus_doc_count,
        "query": query,
        "matched_query_id": matched_qid,
        "has_relevance_labels": bool(qrel_map),
        "query_tokens": query_tokens,
        "excluded_stems": excluded_stems,
        "params": {
            "tau": float(req.tau),
            "k": int(req.k),
            "lambda_weight": float(req.lambda_weight),
            "effective_lambda": effective_lambda,
            "fallback_to_bm25": fallback,
        },
        "expansions": exp_payload,
        "near_miss": near_miss,
        "bm25_results": format_hits(bm25_raw, lbm25_ranks, is_lbm25=False),
        "lbm25_results": format_hits(lbm25_raw, bm25_ranks, is_lbm25=True),
        "diff_summary": {
            "order_changed": bm25_ids != lbm25_ids,
            "new_docs_in_top_k": new_docs_count,
            "reranked_docs": moved_docs_count,
        },
        "latency_ms": {
            "bm25": round(bm25_ms, 2),
            "lbm25": round(lbm25_ms, 2),
            "encoding": round(encode_ms, 2),
        },
    }


@app.get("/api/results")
def get_results() -> Dict[str, Any]:
    frozen = ENGINE.load_frozen_params()
    benchmarks: Dict[str, List[Dict[str, Any]]] = {}
    significance: Dict[str, List[Dict[str, Any]]] = {}
    drift: Dict[str, Dict[str, Any]] = {}

    for name in DATASET_META:
        files = _active_result_files(name)
        benchmarks[name] = _df_to_records(files["summary"])
        significance[name] = _df_to_records(files["significance"])

        drift_path = files["drift"]
        if drift_path.exists():
            df = pd.read_csv(drift_path).replace({np.nan: None})
            wins = int((df["outcome"] == "win").sum())
            losses = int((df["outcome"] == "loss").sum())
            ties = int((df["outcome"] == "tie").sum())
            top_wins = (
                df[df["outcome"] == "win"]
                .sort_values("diff_ndcg@10", ascending=False)
                .head(8)
                .to_dict(orient="records")
            )
            top_losses = (
                df[df["outcome"] == "loss"]
                .sort_values("diff_ndcg@10", ascending=True)
                .head(8)
                .to_dict(orient="records")
            )
            drift[name] = {
                "summary": {
                    "wins": wins,
                    "losses": losses,
                    "ties": ties,
                    "total": int(len(df)),
                },
                "top_wins": top_wins,
                "top_losses": top_losses,
            }
        else:
            drift[name] = {
                "summary": {"wins": 0, "losses": 0, "ties": 0, "total": 0},
                "top_wins": [],
                "top_losses": [],
            }

    return {
        "frozen_params": frozen,
        "benchmarks": benchmarks,
        "grid_search": _df_to_records(RESULTS_DIR / "stage2_scifact_train_grid_search.csv"),
        "lambda_sensitivity": _df_to_records(
            RESULTS_DIR / "stage2_scifact_lambda_sensitivity.csv"
        ),
        "significance": significance,
        "drift": drift,
    }


@app.on_event("startup")
def _warm_scifact_optional() -> None:
    """Warm SciFact in a background thread so the first query feels instant."""
    if (DATA_DIR / "scifact" / "corpus.jsonl").exists():
        def _load() -> None:
            try:
                ENGINE.get_bundle("scifact")
            except Exception as exc:
                print(f"[warmup] Could not preload scifact: {exc}")

        threading.Thread(target=_load, daemon=True).start()
