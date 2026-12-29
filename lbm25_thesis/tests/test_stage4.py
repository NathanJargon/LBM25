"""Unit tests for Stage 4 scalability features (streaming index, min_df, float16 V)."""

from __future__ import annotations

import json

import numpy as np
import pytest

from lbm25.index import InvertedIndex
from lbm25.preprocessing import SparsePreprocessor
from lbm25.vocab_embeddings import VocabularyMatrix, l2_normalize_rows


def test_streaming_index_and_disk_cache_match_in_memory(tmp_path) -> None:
    corpus = {
        "d1": {"title": "COVID", "text": "coronavirus spike protein"},
        "d2": {"title": "Vaccine", "text": "spike protein antibody"},
        "d3": {"title": "", "text": "coronavirus treatment"},
    }
    jsonl_path = tmp_path / "corpus.jsonl"
    with jsonl_path.open("w", encoding="utf-8") as f:
        for doc_id, doc in corpus.items():
            f.write(
                json.dumps(
                    {"_id": doc_id, "title": doc["title"], "text": doc["text"]}
                )
                + "\n"
            )

    prep = SparsePreprocessor()
    mem_idx = InvertedIndex.build(corpus, prep)
    stream_idx = InvertedIndex.build_from_jsonl(jsonl_path, prep)

    assert stream_idx.doc_ids == mem_idx.doc_ids
    assert stream_idx.vocab == mem_idx.vocab
    assert stream_idx.df == mem_idx.df
    assert np.array_equal(stream_idx.doc_lengths, mem_idx.doc_lengths)

    cache_file = tmp_path / "idx.pkl"
    stream_idx.save(cache_file)
    loaded = InvertedIndex.load(cache_file)
    assert loaded.vocab == mem_idx.vocab
    assert loaded.df == mem_idx.df


def test_min_df_filter_and_fp16_vocab_matrix(tmp_path) -> None:
    # Build 6 docs where 'common' appears in 5 docs and 'rare' appears in 2 docs
    corpus = {
        f"d{i}": {
            "title": "",
            "text": "common term" + (" rare" if i < 2 else ""),
        }
        for i in range(6)
    }
    prep = SparsePreprocessor()
    idx = InvertedIndex.build(corpus, prep)

    kept = idx.vocab_with_min_df(5)
    assert "common" in kept
    assert "term" in kept
    assert "rare" not in kept

    class _MockEnc:
        def encode(self, texts, batch_size=256, show_progress_bar=False):
            rng = np.random.default_rng(42)
            return l2_normalize_rows(rng.standard_normal((len(texts), 8)).astype(np.float32))

    vm_fp32 = VocabularyMatrix.build_or_load(
        terms=kept,
        encoder=_MockEnc(),
        cache_dir=tmp_path,
        dataset_name="msmarco_toy",
        model_name="mock",
        min_df=5,
        use_fp16=False,
        show_progress_bar=False,
    )
    vm_fp16 = VocabularyMatrix.build_or_load(
        terms=kept,
        encoder=_MockEnc(),
        cache_dir=tmp_path,
        dataset_name="msmarco_toy",
        model_name="mock",
        min_df=5,
        use_fp16=True,
        show_progress_bar=False,
    )
    assert vm_fp16.dtype == np.float16
    q = l2_normalize_rows(np.ones((1, 8), dtype=np.float32))[0]
    s32 = vm_fp32.cosine_similarities(q)
    s16 = vm_fp16.cosine_similarities(q)
    assert np.allclose(s32, s16, atol=1e-2)


def test_mmap_index_matches_in_memory_bm25(tmp_path) -> None:
    from lbm25.bm25 import BM25Retriever
    from lbm25.mmap_index import MmapInvertedIndex

    corpus = {
        "101": {"title": "Python", "text": "python programming software developer"},
        "102": {"title": "Java", "text": "java software engineering backend"},
        "103": {"title": "Cooking", "text": "pasta tomato basil recipe"},
    }
    jsonl_path = tmp_path / "corpus.jsonl"
    with jsonl_path.open("w", encoding="utf-8") as f:
        for doc_id, doc in corpus.items():
            f.write(
                json.dumps({"_id": doc_id, "title": doc["title"], "text": doc["text"]})
                + "\n"
            )

    prep = SparsePreprocessor()
    mem_idx = InvertedIndex.build(corpus, prep)
    mmap_idx = MmapInvertedIndex.build_from_jsonl(
        jsonl_path, tmp_path / "mmap_idx", prep, num_shards=4, show_progress=False
    )

    assert mmap_idx.N == mem_idx.N
    assert mmap_idx.avgdl == pytest.approx(mem_idx.avgdl)
    assert sorted(mmap_idx.vocab) == sorted(mem_idx.vocab)
    assert sorted(mmap_idx.vocab_with_min_df(2)) == sorted(mem_idx.vocab_with_min_df(2))

    bm25_mem = BM25Retriever(mem_idx, prep, k1=1.2, b=0.75)
    bm25_mmap = BM25Retriever(mmap_idx, prep, k1=1.2, b=0.75)

    r_mem = bm25_mem.search("python software", top_k=10)
    r_mmap = bm25_mmap.search("python software", top_k=10)

    assert [d for d, _ in r_mmap] == [d for d, _ in r_mem]
    for (_, s_m), (_, s_mm) in zip(r_mem, r_mmap):
        assert s_mm == pytest.approx(s_m, rel=1e-5)
