"""Unit tests verifying mmap sparse baselines match in-memory implementations."""

from __future__ import annotations

import json

import numpy as np
import pytest

from lbm25.baselines import BM25LRetriever, BM25PlusRetriever, BM25RM3Retriever
from lbm25.bm25 import BM25Retriever
from lbm25.index import InvertedIndex
from lbm25.mmap_index import DiskCorpusReader, MmapInvertedIndex
from lbm25.preprocessing import SparsePreprocessor


def _build_numeric_corpus_and_mmap(tmp_path):
    corpus = {
        "0": {"title": "", "text": "insulin resistance diabetes glucose insulin therapy"},
        "1": {"title": "", "text": "oncology cancer tumor chemotherapy clinical trial"},
        "2": {"title": "", "text": "glucose metabolism diabetes insulin hyperglycemia study"},
        "3": {"title": "", "text": "software programming developer language engineering"},
    }
    jsonl_path = tmp_path / "corpus.jsonl"
    offsets = []
    with jsonl_path.open("wb") as f:
        for did, doc in corpus.items():
            offsets.append(f.tell())
            line = json.dumps({"_id": did, "title": doc["title"], "text": doc["text"]}) + "\n"
            f.write(line.encode("utf-8"))

    offsets_path = tmp_path / "corpus_offsets.npy"
    np.save(offsets_path, np.asarray(offsets, dtype=np.int64))

    prep = SparsePreprocessor()
    mem_index = InvertedIndex.build(corpus, prep)
    mmap_dir = tmp_path / "mmap_idx"
    mmap_index = MmapInvertedIndex.build_from_jsonl(
        jsonl_path, mmap_dir, prep, num_shards=4, show_progress=False
    )
    reader = DiskCorpusReader(jsonl_path, offsets_path, mmap_dir / "doc_ids.npy")
    return corpus, prep, mem_index, mmap_index, reader


def test_mmap_bm25l_matches_in_memory(tmp_path) -> None:
    _, prep, mem_idx, mm_idx, reader = _build_numeric_corpus_and_mmap(tmp_path)
    try:
        r_mem = BM25LRetriever(mem_idx, prep, k1=1.2, b=0.75, delta=0.5)
        r_mm = BM25LRetriever(mm_idx, prep, k1=1.2, b=0.75, delta=0.5)
        for q in ("insulin", "diabetes glucose", "software programming"):
            a = r_mem.search(q, top_k=10)
            b = r_mm.search(q, top_k=10)
            assert [d for d, _ in a] == [d for d, _ in b]
            for (_, sa), (_, sb) in zip(a, b):
                assert sa == pytest.approx(sb, rel=1e-5)
    finally:
        reader.close()


def test_mmap_bm25plus_matches_in_memory(tmp_path) -> None:
    _, prep, mem_idx, mm_idx, reader = _build_numeric_corpus_and_mmap(tmp_path)
    try:
        r_mem = BM25PlusRetriever(mem_idx, prep, k1=1.2, b=0.75, delta=1.0)
        r_mm = BM25PlusRetriever(mm_idx, prep, k1=1.2, b=0.75, delta=1.0)
        for q in ("insulin", "diabetes glucose", "software programming"):
            a = r_mem.search(q, top_k=10)
            b = r_mm.search(q, top_k=10)
            assert [d for d, _ in a] == [d for d, _ in b]
            for (_, sa), (_, sb) in zip(a, b):
                assert sa == pytest.approx(sb, rel=1e-5)
    finally:
        reader.close()


def test_mmap_bm25_rm3_matches_in_memory(tmp_path) -> None:
    corpus, prep, mem_idx, mm_idx, reader = _build_numeric_corpus_and_mmap(tmp_path)
    try:
        b_mem = BM25Retriever(mem_idx, prep)
        b_mm = BM25Retriever(mm_idx, prep)
        r_mem = BM25RM3Retriever(b_mem, corpus, prep, fb_docs=2, fb_terms=5, orig_weight=0.5)
        r_mm = BM25RM3Retriever(b_mm, reader, prep, fb_docs=2, fb_terms=5, orig_weight=0.5)  # type: ignore[arg-type]
        for q in ("insulin", "diabetes glucose", "software programming"):
            a = r_mem.search(q, top_k=10)
            b = r_mm.search(q, top_k=10)
            assert [d for d, _ in a] == [d for d, _ in b]
            for (_, sa), (_, sb) in zip(a, b):
                assert sa == pytest.approx(sb, rel=1e-5)
    finally:
        reader.close()
