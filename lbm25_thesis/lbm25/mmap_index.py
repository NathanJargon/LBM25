"""Ultra-lightweight, disk-backed memory-mapped inverted index for large corpora.

Uses a 64-shard external build so indexing all 8.84M MS MARCO passages stays
under ~400 MB RAM while producing mathematically identical BM25/LBM25 scores
to the in-memory `InvertedIndex`.
"""

from __future__ import annotations

import json
import shutil
import struct
import zlib
from array import array
from collections import Counter, defaultdict
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
from tqdm import tqdm

from lbm25.preprocessing import SparsePreprocessor

_ENTRY_HEADER = struct.Struct("<IHB")  # (doc_idx: uint32, tf: uint16, term_len: uint8)
_NUM_SHARDS = 64


class _DocIdList:
    """Compact read-only sequence backing doc_ids (int64 array when all numeric)."""

    def __init__(self, numeric_ids: np.ndarray | None, str_ids: List[str] | None) -> None:
        self._numeric = numeric_ids
        self._str = str_ids

    def __len__(self) -> int:
        return len(self._numeric) if self._numeric is not None else len(self._str or ())

    def __getitem__(self, idx: int) -> str:
        if self._numeric is not None:
            return str(int(self._numeric[idx]))
        return self._str[idx]  # type: ignore[index]


class MmapInvertedIndex:
    """Memory-mapped CSR inverted index built via external sharding.

    Stores:
      - `postings_docs.bin`: contiguous int32 doc indices
      - `postings_tfs.bin`: contiguous uint16 term frequencies (capped at 65535)
      - `doc_lengths.npy`: int32 per-document lengths
      - `doc_ids.npy` (if numeric) or `doc_ids.txt`
      - `vocab.json`: sorted list of terms (or filtered index lookup)
      - `offsets.npy`: int64 array of length |V| + 1
      - `df.npy`: int32 array of length |V|
      - `meta.json`: N, avgdl, num_terms, total_postings, numeric_ids
    """

    is_mmap: bool = True

    def __init__(self, index_dir: str | Path) -> None:
        self.index_dir = Path(index_dir)
        meta = json.loads((self.index_dir / "meta.json").read_text(encoding="utf-8"))
        self.N: int = int(meta["N"])
        self.avgdl: float = float(meta["avgdl"])
        self.num_terms: int = int(meta["num_terms"])
        self.total_postings: int = int(meta["total_postings"])

        self.doc_lengths: np.ndarray = np.load(self.index_dir / "doc_lengths.npy", mmap_mode="r")
        if meta.get("numeric_ids", False):
            self.doc_ids = _DocIdList(
                np.load(self.index_dir / "doc_ids.npy", mmap_mode="r"), None
            )
        else:
            lines = (self.index_dir / "doc_ids.txt").read_text(encoding="utf-8").splitlines()
            self.doc_ids = _DocIdList(None, lines)

        self.offsets: np.ndarray = np.load(self.index_dir / "offsets.npy")
        self.df_arr: np.ndarray = np.load(self.index_dir / "df.npy")
        self.vocab: List[str] = json.loads(
            (self.index_dir / "vocab.json").read_text(encoding="utf-8")
        )
        self.term_to_id: Dict[str, int] = {t: i for i, t in enumerate(self.vocab)}

        if self.total_postings > 0:
            self._docs_mm = np.memmap(
                self.index_dir / "postings_docs.bin",
                dtype=np.int32,
                mode="r",
                shape=(self.total_postings,),
            )
            self._tfs_mm = np.memmap(
                self.index_dir / "postings_tfs.bin",
                dtype=np.uint16,
                mode="r",
                shape=(self.total_postings,),
            )
        else:
            self._docs_mm = np.empty(0, dtype=np.int32)
            self._tfs_mm = np.empty(0, dtype=np.uint16)

    @property
    def df(self) -> Dict[str, int]:
        """Compatibility dict mapping term -> document frequency (allocated on demand)."""
        return {term: int(self.df_arr[i]) for i, term in enumerate(self.vocab)}

    def get_df(self, term: str) -> int:
        tid = self.term_to_id.get(term)
        if tid is None:
            return 0
        return int(self.df_arr[tid])

    def get_postings(self, term: str) -> Tuple[np.ndarray, np.ndarray] | None:
        tid = self.term_to_id.get(term)
        if tid is None:
            return None
        start = int(self.offsets[tid])
        end = int(self.offsets[tid + 1])
        return self._docs_mm[start:end], self._tfs_mm[start:end]

    def vocab_with_min_df(self, min_df: int = 1) -> List[str]:
        if min_df <= 1:
            return list(self.vocab)
        keep_idxs = np.flatnonzero(self.df_arr >= min_df)
        return [self.vocab[int(i)] for i in keep_idxs]

    @classmethod
    def build_from_jsonl(
        cls,
        corpus_jsonl: str | Path,
        output_dir: str | Path,
        preprocessor: SparsePreprocessor,
        num_shards: int = _NUM_SHARDS,
        flush_bytes: int = 1 * 1024 * 1024,
        show_progress: bool = True,
    ) -> "MmapInvertedIndex":
        """Build a memory-mapped inverted index directly from corpus.jsonl in low RAM."""
        out = Path(output_dir)
        out.mkdir(parents=True, exist_ok=True)
        shard_dir = out / "_tmp_shards"
        if shard_dir.exists():
            shutil.rmtree(shard_dir)
        shard_dir.mkdir(parents=True, exist_ok=True)

        # Open shard files + small write buffers to minimize syscalls and RAM
        shard_files = [
            (shard_dir / f"shard_{b:02d}.bin").open("wb") for b in range(num_shards)
        ]
        shard_bufs = [bytearray() for _ in range(num_shards)]

        doc_lengths_arr = array("i")
        numeric_ids_arr = array("q")
        all_numeric = True
        doc_ids_txt_path = out / "doc_ids.txt"
        doc_ids_txt = doc_ids_txt_path.open("w", encoding="utf-8")

        total_tokens = 0
        doc_idx = 0
        pack_hdr = _ENTRY_HEADER.pack
        crc32 = zlib.crc32
        mask_mod = num_shards

        try:
            with Path(corpus_jsonl).open("r", encoding="utf-8") as f:
                iterator = tqdm(f, desc="Pass 1/2: Sharding corpus", unit="docs", disable=not show_progress)
                for line in iterator:
                    row = json.loads(line)
                    did_str = str(row["_id"])
                    doc_ids_txt.write(did_str + "\n")
                    if all_numeric:
                        try:
                            numeric_ids_arr.append(int(did_str))
                        except ValueError:
                            all_numeric = False
                            numeric_ids_arr = array("q")

                    title = row.get("title", "") or ""
                    text = row.get("text", "") or ""
                    combined = f"{title} {text}".strip() if title else text
                    tokens = preprocessor.tokenize(combined)
                    dlen = len(tokens)
                    doc_lengths_arr.append(dlen)
                    total_tokens += dlen

                    if dlen > 0:
                        for term, tf in Counter(tokens).items():
                            tb = term.encode("utf-8")
                            if len(tb) > 255:
                                # Skip pathologically long non-word alphanumeric strings
                                continue
                            b = crc32(tb) % mask_mod
                            buf = shard_bufs[b]
                            buf += pack_hdr(doc_idx, min(tf, 65535), len(tb))
                            buf += tb
                            if len(buf) >= flush_bytes:
                                shard_files[b].write(buf)
                                buf.clear()

                    doc_idx += 1
        finally:
            doc_ids_txt.close()
            for b in range(num_shards):
                if shard_bufs[b]:
                    shard_files[b].write(shard_bufs[b])
                    shard_bufs[b].clear()
                shard_files[b].close()

        N = doc_idx
        avgdl = (total_tokens / N) if N > 0 else 0.0
        np.save(out / "doc_lengths.npy", np.frombuffer(doc_lengths_arr, dtype=np.int32).copy())
        del doc_lengths_arr

        if all_numeric:
            np.save(out / "doc_ids.npy", np.frombuffer(numeric_ids_arr, dtype=np.int64).copy())
            doc_ids_txt_path.unlink(missing_ok=True)
        del numeric_ids_arr

        # Pass 2: Read one shard at a time, group postings, append to flat binary CSR files
        docs_out = (out / "postings_docs.bin").open("wb")
        tfs_out = (out / "postings_tfs.bin").open("wb")

        vocab_terms: List[str] = []
        offsets_list: List[int] = [0]
        df_list: List[int] = []
        running_offset = 0
        unpack_hdr = _ENTRY_HEADER.unpack_from
        hdr_size = _ENTRY_HEADER.size

        try:
            shard_iter = tqdm(
                range(num_shards),
                desc="Pass 2/2: Merging shards",
                unit="shard",
                disable=not show_progress,
            )
            for b in shard_iter:
                sp = shard_dir / f"shard_{b:02d}.bin"
                raw = sp.read_bytes()
                sp.unlink(missing_ok=True)
                if not raw:
                    continue

                grouped_docs: Dict[str, array] = defaultdict(lambda: array("i"))
                grouped_tfs: Dict[str, array] = defaultdict(lambda: array("H"))
                mv = memoryview(raw)
                pos = 0
                raw_len = len(raw)

                while pos < raw_len:
                    d_i, tf_i, t_len = unpack_hdr(mv, pos)
                    pos += hdr_size
                    term_str = mv[pos : pos + t_len].tobytes().decode("utf-8")
                    pos += t_len
                    grouped_docs[term_str].append(d_i)
                    grouped_tfs[term_str].append(tf_i)

                del mv, raw

                for term in sorted(grouped_docs.keys()):
                    d_arr = np.frombuffer(grouped_docs.pop(term), dtype=np.int32)
                    tf_arr = np.frombuffer(grouped_tfs.pop(term), dtype=np.uint16)
                    docs_out.write(d_arr.tobytes())
                    tfs_out.write(tf_arr.tobytes())
                    term_df = int(len(d_arr))
                    vocab_terms.append(term)
                    df_list.append(term_df)
                    running_offset += term_df
                    offsets_list.append(running_offset)

                del grouped_docs, grouped_tfs
        finally:
            docs_out.close()
            tfs_out.close()
            shutil.rmtree(shard_dir, ignore_errors=True)

        # Save metadata
        (out / "vocab.json").write_text(json.dumps(vocab_terms), encoding="utf-8")
        np.save(out / "offsets.npy", np.asarray(offsets_list, dtype=np.int64))
        np.save(out / "df.npy", np.asarray(df_list, dtype=np.int32))
        meta = {
            "N": N,
            "avgdl": avgdl,
            "num_terms": len(vocab_terms),
            "total_postings": running_offset,
            "numeric_ids": all_numeric,
        }
        (out / "meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
        return cls(out)


class DiskCorpusReader:
    """Zero-RAM random-access reader for corpus.jsonl using byte offsets."""

    def __init__(self, jsonl_path: str | Path, offsets_path: str | Path, doc_ids_npy: str | Path) -> None:
        self.jsonl_path = Path(jsonl_path)
        self.offsets = np.load(offsets_path, mmap_mode="r")
        self.doc_ids = np.load(doc_ids_npy, mmap_mode="r")
        self._fh = self.jsonl_path.open("rb")

    def close(self) -> None:
        if not self._fh.closed:
            self._fh.close()

    def _find_row(self, doc_id: str) -> int | None:
        try:
            target = int(doc_id)
        except ValueError:
            return None
        if 0 <= target < len(self.doc_ids) and int(self.doc_ids[target]) == target:
            return target
        pos = int(np.searchsorted(self.doc_ids, target))
        if pos < len(self.doc_ids) and int(self.doc_ids[pos]) == target:
            return pos
        matches = np.flatnonzero(self.doc_ids == target)
        return int(matches[0]) if len(matches) > 0 else None

    def get(self, doc_id: str, default: Dict[str, str] | None = None) -> Dict[str, str]:
        row_idx = self._find_row(doc_id)
        if row_idx is None:
            return default if default is not None else {}
        self._fh.seek(int(self.offsets[row_idx]))
        row = json.loads(self._fh.readline().decode("utf-8"))
        return {
            "title": (row.get("title") or "").strip(),
            "text": (row.get("text") or "").strip(),
        }

    def __getitem__(self, doc_id: str) -> Dict[str, str]:
        return self.get(doc_id)
