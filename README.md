# LBM25 — Semantic Search Explorer & Thesis Prototype

Interactive web explorer and CPU-only research prototype for the thesis:
> **"LBM25: A Lightweight Semantic Query Expansion Approach for Enhancing BM25 Retrieval Accuracy"**

Traditional keyword search (**BM25**) is fast and reliable, but misses relevant documents that use different wording or spelling (e.g., *anemia* vs. *anaemia*, *thalassemia* vs. *thalassaemia*). **LBM25** encodes every corpus vocabulary word offline once with `all-MiniLM-L6-v2`, expands each query with a few high-similarity fresh concepts (excluding query words and their stems), and scores documents in a single pass over the inverted index—falling back safely to plain BM25 when no expansion qualifies.

---

## Screenshots

### Try It Live — Side-by-Side Comparison (Light Mode)
Real BEIR SciFact query showing how LBM25 expands `anemia` / `thalassemia` with `thalassaemia (0.554)`, `thalassemic (0.462)`, and `anaemia (0.456)`, promoting the ground-truth relevant paper (`ID 18174210`) from **#2 → #1** over BM25's non-relevant #1.

![LBM25 Try It Live comparison in light mode](docs/screenshots/try-it-live.png)

### Live General-Domain Search — MS MARCO (8.84M Passages, CPU)
Searching *"programming software for employment"* across all **8,841,823** MS MARCO passages using the memory-mapped CSR index (`1.49 GB` on disk) and `float16` vocabulary matrix `V` (`df ≥ 5`, `248 MB` on disk). `LBM25` adds `programmer (0.566)`, `programms (0.539)`, and `programmers (0.524)` in **~169 ms** total (encoding **15 ms**), promoting two career-guidance programming passages to **#1** and **#2**.

![LBM25 live search on 8.84M MS MARCO passages](docs/screenshots/msmarco-live.png)

### Live Wikipedia Demo (Official Titles & Direct Article Links)
Because BEIR MS MARCO strips source URLs and titles from its 8.84M passages, the explorer also includes a separate **Live Wikipedia** mode (not part of the BEIR thesis benchmarks) that fetches real Wikipedia articles on the fly and re-ranks them with the exact same Python `BM25` vs `LBM25` engine. On *"programming software for employment"*, **LBM25** expands with `programmer (0.566)`, `programmers (0.524)`, and `programmable (0.496)`—promoting **`Programmer` (`▲ +3`)** straight to **#1** over BM25's *`Employment agency`*, with a direct **`Open Wikipedia ↗`** link.

![LBM25 Live Wikipedia demo promoting Programmer to #1](docs/screenshots/wikipedia-live.png)

### Parameter Tuning & Dark Mode
Adjust semantic weight (`λ`), similarity cutoff (`τ`), and max added terms (`k`) interactively—or reset to the winning defaults tuned on SciFact Train.

![LBM25 Dark Mode with interactive tuning sliders](docs/screenshots/try-it-live-dark.png)

### Benchmark Results & Statistical Evaluation
Every KPI card, comparison chart, tuning heatmap, sensitivity curve, and significance table loads live from the real CSV outputs in `lbm25_thesis/results/`.

![LBM25 Benchmark Results dashboard](docs/screenshots/benchmarks.png)

### How It Works — Plain-Language Guide
Designed so first-time visitors and researchers alike can follow the 4-step pipeline, scoring formula, and IR glossary.

![LBM25 How It Works plain-language guide](docs/screenshots/how-it-works.png)

---

## Headline Results (CPU)

Hyperparameters were tuned once on **BEIR SciFact Train** (`809` queries, grid search over `τ ∈ {0.2..0.6}` and `k ∈ {3,5,10}`) and frozen at **`τ = 0.2, k = 3, λ = 0.3`** for all test evaluations.

### BEIR SciFact Test (`300` queries, `5,183` abstracts)

| Method | NDCG@10 | Recall@10 | Recall@100 | MRR | Latency (ms/q) | Memory (MB) |
|---|---:|---:|---:|---:|---:|---:|
| BM25 | 0.6657 | 0.7864 | 0.8859 | 0.6383 | 1.08 | 362.1 |
| BM25L (`δ=0.5`) | 0.6656 | 0.7826 | 0.8852 | 0.6391 | 1.01 | 362.7 |
| BM25+ (`δ=1.0`) | 0.6634 | 0.7818 | 0.8852 | 0.6365 | 1.12 | 363.4 |
| BM25F (`title`+`text`) | 0.6740 | 0.7916 | 0.8826 | 0.6482 | 1.93 | 365.1 |
| BM25+RM3 | 0.6140 | 0.7824 | 0.8997 | 0.5714 | 3.68 | 365.9 |
| Dense-HNSW | 0.6451 | 0.7833 | 0.9250 | 0.6113 | 19.76 | 612.3 |
| **LBM25 (Proposed)** | **0.6688** | **0.7931** | **0.8892** | **0.6401** | 21.05 | 663.1 |

- **Query drift vs. BM25**: **10 wins / 4 losses / 286 ties** (`NDCG@10`).
- **vs. BM25+RM3**: significantly higher on `NDCG@10` (`+0.0548`, paired `t` `p < 0.0001`, Wilcoxon `p < 0.0001`).

### BEIR TREC-COVID Test (`50` queries, `171,332` abstracts)

| Method | NDCG@10 | Recall@10 | Recall@100 | MRR | Latency (ms/q) | Memory (MB) |
|---|---:|---:|---:|---:|---:|---:|
| BM25 | 0.5877 | 0.0159 | 0.1116 | 0.8150 | 4.37 | 793.1 |
| BM25L (`δ=0.5`) | 0.5878 | 0.0154 | 0.1059 | 0.8337 | 3.64 | 805.7 |
| BM25+ (`δ=1.0`) | 0.5829 | 0.0152 | 0.1031 | 0.8383 | 3.29 | 805.4 |
| BM25F (`title`+`text`) | 0.6340 | 0.0173 | 0.1134 | 0.8200 | 63.87 | 1096.9 |
| BM25+RM3 | 0.6210 | 0.0176 | 0.1293 | 0.8012 | 9.43 | 1116.1 |
| **LBM25 (Proposed)** | **0.5893** | 0.0159 | 0.1116 | 0.8150 | 41.54 | 1012.8 |

- **Query drift vs. BM25**: **3 wins / 1 loss / 46 ties** (`NDCG@10`).

### BEIR MS MARCO Dev (`6,980` queries, `8,841,823` passages · `df ≥ 5`, `float16 V`)

| Method | NDCG@10 | Recall@10 | Recall@100 | MRR | Latency (ms/q) | RAM (RSS) |
|---|---:|---:|---:|---:|---:|---:|
| BM25 | 0.2276 | 0.3783 | 0.6445 | 0.1943 | 41.64 | 1,752.4 MB |
| **LBM25 (Proposed)** | **0.2280** | **0.3789** | **0.6468** | **0.1947** | 158.92 | 1,858.4 MB |

- **All 4 metrics improved** on `6,980` queries using zero-shot hyperparameters frozen from SciFact Train (`τ=0.2, k=3, λ=0.3`).
- **`Recall@100` statistically significant on both tests**: **`+0.0023`** (**21 wins / 5 losses / 6,954 ties**, paired `t = 3.140, p = 0.0017, d_z = 0.038`; Wilcoxon `p = 0.0017, r = 0.615`).
- **Low query drift (`NDCG@10`)**: `69 wins / 86 losses / 6,825 ties` (`97.8%` unchanged; mean gain on wins `+0.158` vs. mean loss `-0.097`).

### BEIR MS MARCO Test / DL19 (`43` queries, `8,841,823` passages · `df ≥ 5`, `float16 V`)

| Method | NDCG@10 | Recall@10 | Recall@100 | MRR | Latency (ms/q)* | RAM (RSS) |
|---|---:|---:|---:|---:|---:|---:|
| BM25 | 0.4480 | 0.1305 | 0.4352 | 0.7816 | 54.44 | 738.0 MB |
| LBM25 (Proposed) | 0.4457 | 0.1301 | **0.4382** | 0.7813 | 544.62 | 1,007.9 MB |

- **Recall@100 vs. BM25**: **`+0.0029`** (**5 wins / 0 losses / 38 ties**, `d_z = 0.294`, `r = 1.0`, `p = 0.0608`).
- *\*Note: the initial `test` benchmark used NumPy chunked `float16→float32` matmul. PyTorch `torch.mv` optimization (used in the `dev` run above and live web app) cut CPU latency to **~152–169 ms/query** (`max_diff = 0.000000`).*

---

## Tutorial 1: Quick Start (Run the Web App)

If your environment is already set up, launch both the **Python API (`:8000`)** and the **React Web UI (`:5173`)** with one command from PowerShell in the repo root:

```powershell
.\start_web.ps1
```

Then open **http://localhost:5173** in your browser.

### Prefer Two Separate Terminals?

**Terminal 1 — Python FastAPI backend (`http://127.0.0.1:8000`)**
```powershell
cd lbm25_thesis
.venv\Scripts\python -m uvicorn api:app --host 127.0.0.1 --port 8000
```

**Terminal 2 — React + Vite frontend (`http://localhost:5173`)**
```powershell
npm run dev
```

Wait until the pill in the top-right corner turns green (**Engine Ready**). `SciFact` pre-warms automatically on startup so searches respond in ~20–35 ms on CPU.

---

## Tutorial 2: First-Time Setup from Scratch

### Prerequisites
- **Node.js 18+** (with `npm`)
- **Python 3.10+** (or [`uv`](https://docs.astral.sh/uv/) — recommended for fast installs)

### Step 1: Clone the repository
```powershell
git clone https://github.com/NathanJargon/LBM25.git
cd LBM25
```

### Step 2: Install frontend packages
```powershell
npm install
```

### Step 3: Set up the Python virtual environment
```powershell
cd lbm25_thesis

# Using uv (recommended)
uv venv --python 3.10 .venv
uv pip install --python .venv\Scripts\python.exe --index-strategy unsafe-best-match --extra-index-url https://download.pytorch.org/whl/cpu -r requirements.txt

# OR using standard pip
python -m venv .venv
.venv\Scripts\pip install --extra-index-url https://download.pytorch.org/whl/cpu -r requirements.txt
```

### Step 4: Verify everything with the unit tests
```powershell
.venv\Scripts\pytest -v
```
Expected: **`17 passed`** (covers preprocessing, BM25 IDF/scoring, empty-`E` fallback, `λ = 0` parity, query-stem exclusion, all baselines, FAISS HNSW, significance tests, streaming indexing, `min_df >= 5`, and `float16` vocabulary matrices).

### Step 5: Download SciFact & run the web app
Stage 1 automatically downloads BEIR `scifact` (~2.8 MB), and Stage 2 caches the `all-MiniLM-L6-v2` vocabulary matrix `V`:
```powershell
.venv\Scripts\python scripts\run_stage1.py
.venv\Scripts\python scripts\run_stage2.py
cd ..
.\start_web.ps1
```

---

## Tutorial 3: Exploring the Web UI

1. **Try It Live (`?tab=search`)**
   - Pick **SciFact** (`5.2K` docs), **TREC-COVID** (`171K` docs), **MS MARCO** (`8.8M` docs — zero-RAM mmap postings), or **Live Wikipedia** (real-time articles with official titles & direct Wikipedia URLs; kept separate from thesis benchmarks).
   - Type any question or press **`/`** to focus the search bar; click a curated example chip or **Recent** search.
   - Hover any card to cross-highlight the same document across **BM25** and **LBM25**, toggle **Only moved**, click **`Open Article ↗` / `Open Wikipedia ↗`**, or click **`Share`** to copy a permalink with exact slider settings.
   - Check the **Query Expansion Bridge** to see your exact keywords, the added semantic concepts with cosine similarity bars, excluded stems, latency breakdown, and whether safe fallback triggered.
   - Click **Tune Parameters** to move `λ`, `τ`, and `k` sliders live (try raising `τ` to `0.65+` to watch the **Safe fallback → exact BM25** badge trigger!).
   - Click any document card to open the full abstract reader with highlighted matches (`slate` = exact keyword, `teal` = LBM25 expansion term).
2. **Benchmarks (`?tab=results`)**
   - Switch between **SciFact** and **TREC-COVID** to inspect KPI cards, interactive metric bar charts, the full evaluation table, the `τ × k` tuning heatmap, the `λ` sensitivity curve, and paired t-test / Wilcoxon significance.
   - In the **Query Drift Explorer**, click **any improved or lower-scoring query** to jump straight into **Try It Live** and see the exact expansion terms behind the rank change.
3. **How It Works (`?tab=guide`)**
   - Plain-language 4-step walkthrough, scoring formula, and glossary of IR metrics.
4. **Direct URL parameters**: share links directly with `?tab=search|results|guide`, `?theme=light|dark`, and `?controls=1`.

---

## Tutorial 4: CLI Demo & Reproducing Thesis Stages

All commands run from `lbm25_thesis/`:

```powershell
cd lbm25_thesis

# Side-by-side CLI demo (query, expansion terms, BM25 vs LBM25 top-10)
.venv\Scripts\python scripts\demo_cli.py --query "A high microerythrocyte count raises vulnerability to severe anemia in homozygous alpha (+)- thalassemia trait subjects."

# Stage 1: BEIR SciFact data + BM25 baseline
.venv\Scripts\python scripts\run_stage1.py

# Stage 2: Offline vocab matrix V + train grid search + frozen test eval + λ sensitivity
.venv\Scripts\python scripts\run_stage2.py

# Stage 3: All 7 methods on SciFact in isolated processes + significance & drift CSVs
.venv\Scripts\python scripts\run_stage3.py --dataset scifact --split test

# Stage 4: TREC-COVID (add --include-dense to also encode 171k docs on CPU)
.venv\Scripts\python scripts\run_stage4.py --dataset trec-covid

# Stage 4: MS MARCO (lightweight external 128-shard mmap index + df >= 5 + float16 V)
.venv\Scripts\python scripts\run_msmarco_light.py --split test --shards 128
.venv\Scripts\python scripts\run_msmarco_light.py --split dev --shards 128
```

---

## Project Structure

```text
.
├── start_web.ps1                  # One-command launcher (FastAPI + Vite)
├── package.json                   # Frontend scripts & dependencies
├── vite.config.js                 # Dev server & /api proxy to :8000
├── docs/screenshots/              # README screenshots
├── src/                           # React + Vite Web Explorer
│   ├── App.jsx                    # Main app (Try It Live, Benchmarks, How It Works)
│   ├── App.css                    # Layout & responsive component styles
│   ├── index.css                  # Light/dark design tokens & typography
│   └── components/
│       ├── Charts.jsx             # SVG bar chart, heatmap, sensitivity curve, drift strip
│       ├── HighlightText.jsx      # Inline keyword & expansion-term highlighter
│       └── Icons.jsx              # Minimal stroke SVG icon set
└── lbm25_thesis/                  # Python CPU-only research prototype
    ├── api.py                     # FastAPI server exposing live retrieval & CSV results
    ├── config.yaml                # Central config (seeds, hyperparameters, grids)
    ├── requirements.txt           # Python dependencies
    ├── lbm25/                     # Core package (bm25, lbm25, baselines, dense, stats, ...)
    ├── scripts/                   # Stage 1–4 runners & demo_cli.py
    ├── tests/                     # 17 unit tests across Stages 1–4
    └── results/                   # Generated CSVs & frozen_lbm25_params.json
```

*(Large local folders `lbm25_thesis/data/`, `lbm25_thesis/cache/`, and `lbm25_thesis/.venv/` are gitignored.)*

---

## Troubleshooting

- **Web UI says "API Offline"**: Make sure the FastAPI server is running on port `8000` (`.\start_web.ps1` starts both automatically). Check `http://127.0.0.1:8000/api/health`.
- **Port already in use**: Stop any existing `uvicorn` or `vite` process, or pass `--port 8001` and update the proxy target in `vite.config.js`.
- **Slow first search on TREC-COVID**: Normal—loading the 171K-doc inverted index and vocabulary matrix `V` into CPU RAM takes a few seconds once; subsequent queries are fast.
- **MS MARCO download interrupted**: `lbm25/data.py` uses HTTP `Range` resume via `data/msmarco.zip.part`, so re-running the Stage 4 command picks up where it left off.
- **ESLint**: `npm run lint` ignores `lbm25_thesis/` so Python virtualenv files aren't scanned.
