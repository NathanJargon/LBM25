import { useCallback, useEffect, useMemo, useRef, useState } from 'react'
import {
  DriftStrip,
  GridHeatmap,
  MethodBarChart,
  SensitivityChart,
} from './components/Charts'
import { HighlightText } from './components/HighlightText'
import {
  ArrowRightIcon,
  BoltIcon,
  BookIcon,
  ChartIcon,
  CheckCircleIcon,
  CheckIcon,
  ClockIcon,
  CloseIcon,
  CopyIcon,
  DownloadIcon,
  ExternalLinkIcon,
  MoonIcon,
  ResetIcon,
  SearchIcon,
  ShareIcon,
  ShieldIcon,
  SlidersIcon,
  SparklesIcon,
  SunIcon,
} from './components/Icons'
import './App.css'

const METRIC_OPTIONS = [
  { key: 'ndcg@10', label: 'NDCG@10', hint: 'Ranking quality of the top 10 results (higher is better)', fmt: (v) => v.toFixed(4), lower: false },
  { key: 'recall@10', label: 'Recall@10', hint: 'Share of relevant documents found in top 10', fmt: (v) => v.toFixed(4), lower: false },
  { key: 'recall@100', label: 'Recall@100', hint: 'Share of relevant documents found in top 100', fmt: (v) => v.toFixed(4), lower: false },
  { key: 'mrr', label: 'MRR', hint: 'How high the very first relevant result appears', fmt: (v) => v.toFixed(4), lower: false },
  { key: 'mean_latency_ms', label: 'Latency (ms)', hint: 'Average search time per query on CPU (lower is faster)', fmt: (v) => `${v.toFixed(2)} ms`, lower: true },
  { key: 'memory_mb', label: 'Memory (MB)', hint: 'RAM used by model, index, and matrices (lower is lighter)', fmt: (v) => `${v.toFixed(1)} MB`, lower: true },
]

function formatCount(n) {
  if (n == null) return '—'
  if (n >= 1000000) return `${(n / 1000000).toFixed(1)}M`
  if (n >= 1000) return `${(n / 1000).toFixed(n >= 10000 ? 0 : 1)}K`
  return String(n)
}

function formatP(p) {
  if (p == null) return '—'
  if (p < 0.0001) return '< 0.0001'
  return p.toFixed(4)
}

function App() {
  const initialParams = useMemo(() => new URLSearchParams(window.location.search), [])
  const [theme, setTheme] = useState(() => {
    const paramTheme = initialParams.get('theme')
    if (paramTheme === 'dark' || paramTheme === 'light') return paramTheme
    return localStorage.getItem('lbm25-theme') || 'light'
  })
  const [activeTab, setActiveTab] = useState(() => {
    const paramTab = initialParams.get('tab')
    if (paramTab === 'results' || paramTab === 'guide' || paramTab === 'search') return paramTab
    return 'search'
  })

  const [backendStatus, setBackendStatus] = useState('connecting')
  const [datasets, setDatasets] = useState([])
  const [frozenParams, setFrozenParams] = useState({ tau: 0.2, k: 3, lambda: 0.3 })
  const [selectedDataset, setSelectedDataset] = useState('scifact')

  // Live search state
  const [query, setQuery] = useState('')
  const [tau, setTau] = useState(() => {
    const p = Number(initialParams.get('tau'))
    return Number.isFinite(p) && p >= 0 && p <= 1 && initialParams.has('tau') ? p : 0.2
  })
  const [k, setK] = useState(() => {
    const p = Number(initialParams.get('k'))
    return Number.isFinite(p) && p >= 1 && p <= 20 && initialParams.has('k') ? Math.round(p) : 3
  })
  const [lambdaWeight, setLambdaWeight] = useState(() => {
    const p = Number(initialParams.get('lambda'))
    return Number.isFinite(p) && p >= 0 && p <= 1 && initialParams.has('lambda') ? p : 0.3
  })
  const [showControls, setShowControls] = useState(() => initialParams.get('controls') === '1')
  const [searching, setSearching] = useState(false)
  const [searchError, setSearchError] = useState(null)
  const [searchResult, setSearchResult] = useState(null)
  const [selectedDoc, setSelectedDoc] = useState(null)
  const [hoveredDocId, setHoveredDocId] = useState(null)
  const [onlyChanged, setOnlyChanged] = useState(false)
  const [copiedKey, setCopiedKey] = useState(null)
  const [recentSearches, setRecentSearches] = useState(() => {
    try {
      const saved = JSON.parse(localStorage.getItem('lbm25-recent') || '[]')
      return Array.isArray(saved) ? saved.slice(0, 6) : []
    } catch {
      return []
    }
  })

  // Results state
  const [resultsData, setResultsData] = useState(null)
  const [resultsDataset, setResultsDataset] = useState(() => {
    const p = initialParams.get('resultsDataset')
    if (p === 'scifact' || p === 'trec-covid' || p === 'msmarco') return p
    return 'scifact'
  })
  const [chartMetric, setChartMetric] = useState('ndcg@10')
  const [sigMetric, setSigMetric] = useState('ndcg@10')

  const initialAutoRan = useRef(false)
  const searchInputRef = useRef(null)

  const flashCopied = useCallback((key, text) => {
    if (navigator.clipboard?.writeText) {
      navigator.clipboard.writeText(text).catch(() => {})
    }
    setCopiedKey(key)
    window.setTimeout(() => {
      setCopiedKey((curr) => (curr === key ? null : curr))
    }, 1800)
  }, [])

  const recordRecent = useCallback((qText, dsId) => {
    const clean = qText.trim()
    if (!clean) return
    setRecentSearches((prev) => {
      const next = [
        { query: clean, dataset: dsId },
        ...prev.filter(
          (item) => !(item.query.toLowerCase() === clean.toLowerCase() && item.dataset === dsId),
        ),
      ].slice(0, 6)
      try {
        localStorage.setItem('lbm25-recent', JSON.stringify(next))
      } catch {
        // ignore storage errors
      }
      return next
    })
  }, [])

  useEffect(() => {
    const onKeyDown = (e) => {
      const tag = (e.target?.tagName || '').toLowerCase()
      const typing = tag === 'input' || tag === 'textarea' || tag === 'select'
      if (e.key === 'Escape' && selectedDoc) {
        setSelectedDoc(null)
      } else if (e.key === '/' && !typing && activeTab === 'search') {
        e.preventDefault()
        searchInputRef.current?.focus()
      }
    }
    window.addEventListener('keydown', onKeyDown)
    return () => window.removeEventListener('keydown', onKeyDown)
  }, [selectedDoc, activeTab])

  useEffect(() => {
    document.documentElement.setAttribute('data-theme', theme)
    localStorage.setItem('lbm25-theme', theme)
  }, [theme])

  const executeSearch = useCallback(
    async ({ targetQuery, targetDataset, targetTau, targetK, targetLambda }) => {
      const q = (targetQuery ?? query).trim()
      if (!q) return
      setSearching(true)
      setSearchError(null)
      try {
        const res = await fetch('/api/search', {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({
            dataset: targetDataset ?? selectedDataset,
            query: q,
            tau: targetTau ?? tau,
            k: targetK ?? k,
            lambda_weight: targetLambda ?? lambdaWeight,
            top_k: 10,
          }),
        })
        if (!res.ok) {
          const err = await res.json().catch(() => ({}))
          throw new Error(err.detail || `Server returned ${res.status}`)
        }
        const data = await res.json()
        setSearchResult(data)
        recordRecent(q, targetDataset ?? selectedDataset)
      } catch (err) {
        setSearchError(err.message || 'Could not reach the LBM25 API server.')
      } finally {
        setSearching(false)
      }
    },
    [query, selectedDataset, tau, k, lambdaWeight, recordRecent],
  )

  useEffect(() => {
    let cancelled = false
    async function bootstrap() {
      try {
        const [dsRes, rRes] = await Promise.all([
          fetch('/api/datasets'),
          fetch('/api/results'),
        ])
        if (!dsRes.ok) throw new Error('API offline')
        const dsPayload = await dsRes.json()
        const rPayload = rRes.ok ? await rRes.json() : null
        if (cancelled) return

        setBackendStatus('ready')
        setDatasets(dsPayload.datasets || [])
        if (dsPayload.frozen_params) {
          const fp = dsPayload.frozen_params
          setFrozenParams(fp)
          if (!initialParams.has('tau')) setTau(Number(fp.tau))
          if (!initialParams.has('k')) setK(Number(fp.k))
          if (!initialParams.has('lambda')) setLambdaWeight(Number(fp.lambda))
        }
        if (rPayload) setResultsData(rPayload)

        const available = (dsPayload.datasets || []).filter((d) => d.available)
        const paramDs = initialParams.get('dataset')
        const defaultDs =
          available.find((d) => d.id === paramDs) ||
          available.find((d) => d.id === 'scifact') ||
          available[0]
        if (defaultDs) {
          setSelectedDataset(defaultDs.id)
          const paramQuery = initialParams.get('q')
          const firstSample =
            paramQuery ||
            (defaultDs.id === 'msmarco' || defaultDs.id === 'wikipedia'
              ? 'programming software for employment'
              : defaultDs.sample_queries?.[0]?.text)
          if (firstSample && !initialAutoRan.current) {
            initialAutoRan.current = true
            setQuery(firstSample)
            const tInit = initialParams.has('tau')
              ? Number(initialParams.get('tau'))
              : Number(dsPayload.frozen_params?.tau ?? 0.2)
            const kInit = initialParams.has('k')
              ? Math.round(Number(initialParams.get('k')))
              : Number(dsPayload.frozen_params?.k ?? 3)
            const lInit = initialParams.has('lambda')
              ? Number(initialParams.get('lambda'))
              : Number(dsPayload.frozen_params?.lambda ?? 0.3)
            executeSearch({
              targetQuery: firstSample,
              targetDataset: defaultDs.id,
              targetTau: tInit,
              targetK: kInit,
              targetLambda: lInit,
            })
          }
        }
      } catch {
        if (!cancelled) setBackendStatus('offline')
      }
    }
    bootstrap()
    return () => {
      cancelled = true
    }
  }, []) // eslint-disable-line react-hooks/exhaustive-deps

  const currentDatasetMeta = useMemo(
    () => datasets.find((d) => d.id === selectedDataset) || null,
    [datasets, selectedDataset],
  )

  const handleSearchSubmit = (e) => {
    e.preventDefault()
    executeSearch({})
  }

  const handleSampleClick = (text) => {
    setQuery(text)
    executeSearch({ targetQuery: text })
  }

  const handleDatasetChange = (id) => {
    setSelectedDataset(id)
    const meta = datasets.find((d) => d.id === id)
    const sample = meta?.sample_queries?.[0]?.text || query
    if (sample) {
      setQuery(sample)
      executeSearch({ targetQuery: sample, targetDataset: id })
    }
  }

  const handleResetParams = () => {
    const nextTau = Number(frozenParams.tau ?? 0.2)
    const nextK = Number(frozenParams.k ?? 3)
    const nextL = Number(frozenParams.lambda ?? 0.3)
    setTau(nextTau)
    setK(nextK)
    setLambdaWeight(nextL)
    if (query.trim()) {
      executeSearch({ targetTau: nextTau, targetK: nextK, targetLambda: nextL })
    }
  }

  const handleInspectDriftQuery = (dsId, qtext) => {
    setSelectedDataset(dsId)
    setQuery(qtext)
    setActiveTab('search')
    window.scrollTo({ top: 0, behavior: 'smooth' })
    executeSearch({
      targetDataset: dsId,
      targetQuery: qtext,
      targetTau: Number(frozenParams.tau ?? 0.2),
      targetK: Number(frozenParams.k ?? 3),
      targetLambda: Number(frozenParams.lambda ?? 0.3),
    })
  }

  const handleShareSearch = () => {
    const url = new URL(window.location.href)
    url.search = ''
    url.searchParams.set('tab', 'search')
    url.searchParams.set('dataset', selectedDataset)
    if (query.trim()) url.searchParams.set('q', query.trim())
    url.searchParams.set('tau', String(tau))
    url.searchParams.set('k', String(k))
    url.searchParams.set('lambda', String(lambdaWeight))
    flashCopied('share', url.toString())
  }

  const handleExportBenchmarkCsv = () => {
    if (!activeBenchRows.length) return
    const cols = ['dataset', 'split', 'method', 'num_queries', 'ndcg@10', 'recall@10', 'recall@100', 'mrr', 'mean_latency_ms', 'memory_mb']
    const lines = [
      cols.join(','),
      ...activeBenchRows.map((row) => cols.map((c) => row[c] ?? '').join(',')),
    ]
    const blob = new Blob([lines.join('\n')], { type: 'text/csv;charset=utf-8;' })
    const url = URL.createObjectURL(blob)
    const a = document.createElement('a')
    a.href = url
    a.download = `lbm25_${resultsDataset}_benchmark.csv`
    a.click()
    URL.revokeObjectURL(url)
  }

  const visibleLbm25Results = useMemo(() => {
    const list = searchResult?.lbm25_results || []
    if (!onlyChanged) return list
    return list.filter((d) => d.is_new || (d.rank_delta != null && d.rank_delta !== 0))
  }, [searchResult, onlyChanged])

  const isCustomParams =
    Math.abs(tau - Number(frozenParams.tau ?? 0.2)) > 1e-6 ||
    k !== Number(frozenParams.k ?? 3) ||
    Math.abs(lambdaWeight - Number(frozenParams.lambda ?? 0.3)) > 1e-6

  // Computed data for Benchmark Results tab (all sourced directly from CSVs)
  const activeBenchRows = resultsData?.benchmarks?.[resultsDataset] || []
  const activeSigRows = (resultsData?.significance?.[resultsDataset] || []).filter(
    (r) => r.metric === sigMetric,
  )
  const activeDrift = resultsData?.drift?.[resultsDataset] || {
    summary: { wins: 0, losses: 0, ties: 0, total: 0 },
    top_wins: [],
    top_losses: [],
  }
  const bm25Row = activeBenchRows.find((r) => r.method === 'BM25')
  const lbm25Row = activeBenchRows.find((r) => r.method === 'LBM25')
  const selectedMetricMeta =
    METRIC_OPTIONS.find((m) => m.key === chartMetric) || METRIC_OPTIONS[0]

  const maxBm25Score = Math.max(
    ...(searchResult?.bm25_results?.map((r) => r.score) || [1]),
    1e-9,
  )
  const maxLbm25Score = Math.max(
    ...(searchResult?.lbm25_results?.map((r) => r.score) || [1]),
    1e-9,
  )

  return (
    <div className="app-shell">
      <header className="topbar">
        <div className="topbar-inner">
          <div className="brand">
            <div className="brand-mark" aria-hidden="true">
              <SparklesIcon size={17} />
            </div>
            <div>
              <div className="brand-title">LBM25</div>
              <div className="brand-sub">Semantic Search Explorer</div>
            </div>
          </div>

          <nav className="nav-tabs" aria-label="Primary navigation">
            <button
              className={`nav-tab ${activeTab === 'search' ? 'is-active' : ''}`}
              onClick={() => setActiveTab('search')}
            >
              <SearchIcon size={15} />
              <span>Try It Live</span>
            </button>
            <button
              className={`nav-tab ${activeTab === 'results' ? 'is-active' : ''}`}
              onClick={() => setActiveTab('results')}
            >
              <ChartIcon size={15} />
              <span>Benchmarks</span>
            </button>
            <button
              className={`nav-tab ${activeTab === 'guide' ? 'is-active' : ''}`}
              onClick={() => setActiveTab('guide')}
            >
              <BookIcon size={15} />
              <span>How It Works</span>
            </button>
          </nav>

          <div className="topbar-actions">
            <span
              className={`status-pill status-${backendStatus}`}
              title={
                backendStatus === 'ready'
                  ? 'Connected to local Python LBM25 engine (CPU)'
                  : backendStatus === 'connecting'
                    ? 'Connecting to local Python API...'
                    : 'Start the Python API server to run live searches'
              }
            >
              <i className="status-dot" />
              <span className="status-text">
                {backendStatus === 'ready'
                  ? 'Engine Ready'
                  : backendStatus === 'connecting'
                    ? 'Connecting…'
                    : 'API Offline'}
              </span>
            </span>
            <button
              className="icon-btn"
              onClick={() => setTheme((t) => (t === 'light' ? 'dark' : 'light'))}
              aria-label={`Switch to ${theme === 'light' ? 'dark' : 'light'} mode`}
              title={`Switch to ${theme === 'light' ? 'dark' : 'light'} mode`}
            >
              {theme === 'light' ? <MoonIcon /> : <SunIcon />}
            </button>
          </div>
        </div>
      </header>

      <main className="main-container">
        {backendStatus === 'offline' && (
          <div className="banner-offline" role="alert">
            <div>
              <strong>Python API is not running yet.</strong> Start both servers with{' '}
              <code className="inline-code">.\start_web.ps1</code> in PowerShell, or run{' '}
              <code className="inline-code">
                lbm25_thesis\.venv\Scripts\python -m uvicorn api:app --port 8000
              </code>{' '}
              inside <code className="inline-code">lbm25_thesis</code>.
            </div>
          </div>
        )}

        {/* ==================== TAB 1: TRY IT LIVE ==================== */}
        {activeTab === 'search' && (
          <section className="page-section fade-in">
            <div className="hero">
              <div className="hero-eyebrow">
                <span>Thesis Research Prototype</span>
                <span className="dot-sep">·</span>
                <span>CPU-Only · all-MiniLM-L6-v2</span>
              </div>
              <h1 className="hero-title">
                See how adding <em>meaning</em> improves keyword search.
              </h1>
              <p className="hero-desc">
                Traditional search (<strong>BM25</strong>) only matches exact words.{' '}
                <strong>LBM25</strong> gently adds a few closely related concepts from the
                document vocabulary—keeping exact matches safe while finding better answers.
              </p>
            </div>

            <div className="search-card">
              <div className="dataset-row">
                <div className="dataset-pills" role="tablist" aria-label="Choose dataset">
                  {datasets.map((ds) => (
                    <button
                      key={ds.id}
                      role="tab"
                      aria-selected={selectedDataset === ds.id}
                      disabled={!ds.available}
                      className={`dataset-pill ${selectedDataset === ds.id ? 'is-active' : ''}`}
                      onClick={() => handleDatasetChange(ds.id)}
                      title={ds.subtitle}
                    >
                      <span className="ds-name">{ds.label}</span>
                      <span className="ds-count mono">
                        {ds.is_live_demo ? 'Live' : `${formatCount(ds.doc_count)} docs`}
                      </span>
                    </button>
                  ))}
                </div>
                <button
                  type="button"
                  className={`controls-toggle ${showControls ? 'is-open' : ''}`}
                  onClick={() => setShowControls((s) => !s)}
                >
                  <SlidersIcon size={15} />
                  <span>Tune Parameters</span>
                  {isCustomParams && <span className="custom-dot" title="Custom settings active" />}
                </button>
              </div>

              <form onSubmit={handleSearchSubmit} className="search-form">
                <div className="search-input-wrap">
                  <SearchIcon size={18} />
                  <input
                    ref={searchInputRef}
                    type="text"
                    className="search-input"
                    value={query}
                    onChange={(e) => setQuery(e.target.value)}
                    placeholder="Ask a question or enter keywords… (press / to focus)"
                    aria-label="Search query"
                  />
                  {query && (
                    <button
                      type="button"
                      className="clear-btn"
                      onClick={() => setQuery('')}
                      aria-label="Clear query"
                    >
                      <CloseIcon size={15} />
                    </button>
                  )}
                </div>
                <button
                  type="submit"
                  className="btn-primary"
                  disabled={searching || !query.trim() || backendStatus === 'offline'}
                >
                  {searching ? <span className="spinner" /> : <SparklesIcon size={16} />}
                  <span>{searching ? 'Searching…' : 'Compare'}</span>
                </button>
              </form>

              {recentSearches.length > 0 && (
                <div className="samples-row recent-row">
                  <span className="samples-label recent-label">
                    <ClockIcon size={13} /> Recent:
                  </span>
                  <div className="samples-list">
                    {recentSearches.map((item, idx) => (
                      <button
                        key={`${item.dataset}-${item.query}-${idx}`}
                        type="button"
                        className="recent-chip"
                        onClick={() => {
                          setSelectedDataset(item.dataset)
                          setQuery(item.query)
                          executeSearch({ targetDataset: item.dataset, targetQuery: item.query })
                        }}
                        title={`Re-run on ${item.dataset}`}
                      >
                        <span className="recent-ds mono">
                          {item.dataset === 'trec-covid'
                            ? 'COVID'
                            : item.dataset === 'msmarco'
                              ? 'MARCO'
                              : item.dataset === 'wikipedia'
                                ? 'WIKI'
                                : 'SCI'}
                        </span>
                        <span>{item.query.length > 36 ? `${item.query.slice(0, 36)}…` : item.query}</span>
                      </button>
                    ))}
                    <button
                      type="button"
                      className="recent-clear"
                      onClick={() => {
                        setRecentSearches([])
                        try {
                          localStorage.removeItem('lbm25-recent')
                        } catch {
                          // ignore
                        }
                      }}
                    >
                      Clear
                    </button>
                  </div>
                </div>
              )}

              {currentDatasetMeta?.sample_queries?.length > 0 && (
                <div className="samples-row">
                  <span className="samples-label">Try an example:</span>
                  <div className="samples-list">
                    {currentDatasetMeta.sample_queries.slice(0, 4).map((s) => (
                      <button
                        key={s.query_id}
                        type="button"
                        className="sample-chip"
                        onClick={() => handleSampleClick(s.text)}
                        title={`Real ${currentDatasetMeta.label} test query (${s.tag}: ΔNDCG@10 ${s.diff_ndcg10 >= 0 ? '+' : ''}${s.diff_ndcg10.toFixed(3)})`}
                      >
                        <span className={`chip-tag tag-${s.tag.toLowerCase()}`}>{s.tag}</span>
                        <span className="chip-text">
                          {s.text.length > 52 ? `${s.text.slice(0, 52)}…` : s.text}
                        </span>
                      </button>
                    ))}
                  </div>
                </div>
              )}

              {showControls && (
                <div className="controls-panel fade-in">
                  <div className="control-item">
                    <div className="control-head">
                      <label htmlFor="slider-lambda">
                        Semantic weight <span className="mono">(λ)</span>
                      </label>
                      <span className="control-val mono">{lambdaWeight.toFixed(2)}</span>
                    </div>
                    <input
                      id="slider-lambda"
                      type="range"
                      min="0"
                      max="0.6"
                      step="0.05"
                      value={lambdaWeight}
                      onChange={(e) => setLambdaWeight(Number(e.target.value))}
                    />
                    <p className="control-hint">
                      0.00 = exact BM25 only. Higher values give added concepts more influence.
                    </p>
                  </div>

                  <div className="control-item">
                    <div className="control-head">
                      <label htmlFor="slider-tau">
                        Similarity cutoff <span className="mono">(τ)</span>
                      </label>
                      <span className="control-val mono">{tau.toFixed(2)}</span>
                    </div>
                    <input
                      id="slider-tau"
                      type="range"
                      min="0.1"
                      max="0.7"
                      step="0.05"
                      value={tau}
                      onChange={(e) => setTau(Number(e.target.value))}
                    />
                    <p className="control-hint">
                      Minimum similarity required to accept a new word. Too strict falls back to BM25.
                    </p>
                  </div>

                  <div className="control-item">
                    <div className="control-head">
                      <label htmlFor="slider-k">
                        Max added words <span className="mono">(k)</span>
                      </label>
                      <span className="control-val mono">{k}</span>
                    </div>
                    <input
                      id="slider-k"
                      type="range"
                      min="1"
                      max="10"
                      step="1"
                      value={k}
                      onChange={(e) => setK(Number(e.target.value))}
                    />
                    <p className="control-hint">
                      Caps how many related concepts LBM25 can add, preventing topic drift.
                    </p>
                  </div>

                  <div className="controls-actions">
                    <button type="button" className="btn-ghost" onClick={handleResetParams}>
                      <ResetIcon size={14} />
                      <span>
                        Reset to tuned defaults (τ={frozenParams.tau}, k={frozenParams.k}, λ=
                        {frozenParams.lambda})
                      </span>
                    </button>
                    <button
                      type="button"
                      className="btn-secondary"
                      onClick={() => executeSearch({})}
                      disabled={searching || !query.trim()}
                    >
                      Apply & Re-run
                    </button>
                  </div>
                </div>
              )}
            </div>

            {searchError && (
              <div className="banner-error" role="alert">
                {searchError}
              </div>
            )}

            {selectedDataset === 'wikipedia' && searchResult?.dataset === 'wikipedia' && (
              <div className="wiki-demo-note">
                <strong>Live Wikipedia Demo</strong> — showing{' '}
                <strong>{searchResult.corpus_doc_count}</strong> real articles fetched on the fly
                with official titles and direct Wikipedia links, re-ranked with your Python{' '}
                <strong>BM25 vs. LBM25</strong> engine. (Kept separate from the BEIR thesis
                benchmarks.)
              </div>
            )}

            {selectedDataset !== 'scifact' && searching && (
              <div className="info-note">
                {selectedDataset === 'wikipedia'
                  ? 'Fetching real Wikipedia articles and running live LBM25 semantic expansion…'
                  : selectedDataset === 'msmarco'
                    ? 'Searching all 8.84M MS MARCO passages with memory-mapped postings & float16 matrix V (first load takes a few seconds)…'
                    : 'Loading the 171K-document TREC-COVID index & vocabulary matrix into CPU memory… this only happens once.'}
              </div>
            )}

            {searchResult && (
              <div className="results-workspace fade-in">
                {/* Query Expansion Bridge */}
                <div className="bridge-card">
                  <div className="bridge-header">
                    <div className="bridge-title">
                      <SparklesIcon size={16} />
                      <span>How LBM25 expanded your query</span>
                    </div>
                    <div className="bridge-badges">
                      <span className="metric-chip mono">
                        <BoltIcon size={13} />
                        BM25 {searchResult.latency_ms.bm25} ms
                      </span>
                      <span className="metric-chip metric-chip-accent mono">
                        <BoltIcon size={13} />
                        LBM25 {searchResult.latency_ms.lbm25} ms (enc {searchResult.latency_ms.encoding} ms)
                      </span>
                      {searchResult.params.fallback_to_bm25 ? (
                        <span className="safety-badge is-fallback">
                          <ShieldIcon size={13} /> Safe fallback → exact BM25
                        </span>
                      ) : searchResult.diff_summary.order_changed ? (
                        <span className="safety-badge is-changed">
                          {searchResult.diff_summary.new_docs_in_top_k > 0
                            ? `${searchResult.diff_summary.new_docs_in_top_k} new · `
                            : ''}
                          {searchResult.diff_summary.reranked_docs} reranked
                        </span>
                      ) : (
                        <span className="safety-badge is-stable">
                          <CheckCircleIcon size={13} /> Top-10 order preserved
                        </span>
                      )}
                      <button
                        type="button"
                        className="qol-chip-btn"
                        onClick={handleShareSearch}
                        title="Copy a direct link to this exact search and slider settings"
                      >
                        {copiedKey === 'share' ? <CheckIcon size={13} /> : <ShareIcon size={13} />}
                        <span>{copiedKey === 'share' ? 'Link copied!' : 'Share'}</span>
                      </button>
                    </div>
                  </div>

                  <div className="bridge-flow">
                    <div className="bridge-group">
                      <div className="bridge-group-label">Your exact keywords</div>
                      <div className="token-list">
                        {searchResult.query_tokens.length > 0 ? (
                          searchResult.query_tokens.map((tok, i) => (
                            <span key={`${tok}-${i}`} className="token-chip token-query">
                              {tok}
                            </span>
                          ))
                        ) : (
                          <span className="muted-sm">No keywords left after stopword removal</span>
                        )}
                      </div>
                    </div>

                    <div className="bridge-plus" aria-hidden="true">
                      +
                    </div>

                    <div className="bridge-group bridge-group-grow">
                      <div className="bridge-group-label">
                        Added related concepts (cosine ≥{' '}
                        <span className="mono">{searchResult.params.tau.toFixed(2)}</span>, top{' '}
                        <span className="mono">{searchResult.params.k}</span>)
                      </div>
                      {searchResult.expansions.length > 0 ? (
                        <div className="exp-chip-list">
                          {searchResult.expansions.map((exp) => (
                            <div
                              key={exp.term}
                              className="exp-chip"
                              title={`Appears in ${exp.df} documents · IDF ${exp.idf.toFixed(2)}`}
                            >
                              <div className="exp-chip-top">
                                <span className="exp-term">{exp.term}</span>
                                <span className="exp-sim mono">{exp.similarity.toFixed(3)}</span>
                              </div>
                              <div className="exp-meter">
                                <div
                                  className="exp-meter-fill"
                                  style={{ width: `${Math.min(100, Math.max(8, exp.similarity * 100))}%` }}
                                />
                              </div>
                            </div>
                          ))}
                        </div>
                      ) : (
                        <div className="fallback-note">
                          No vocabulary term passed τ={searchResult.params.tau.toFixed(2)}, so LBM25
                          automatically set <strong>λ = 0</strong> and returned exact BM25 results.
                        </div>
                      )}
                    </div>
                  </div>

                  <div className="bridge-foot">
                    <span>
                      <strong>Zero-duplicate guard:</strong> skipped exact words and stems{' '}
                      <span className="mono">
                        ({searchResult.excluded_stems.slice(0, 8).join(', ')}
                        {searchResult.excluded_stems.length > 8 ? '…' : ''})
                      </span>{' '}
                      so LBM25 only brings fresh vocabulary.
                    </span>
                    {searchResult.near_miss?.length > 0 && (
                      <span>
                        Closest below τ:{' '}
                        {searchResult.near_miss
                          .map((m) => `${m.term} (${m.similarity.toFixed(3)})`)
                          .join(', ')}
                      </span>
                    )}
                  </div>
                </div>

                {/* Highlight Legend */}
                <div className="hl-legend">
                  <span>
                    <mark className="hl-query">keyword</mark> Exact query match
                  </span>
                  <span>
                    <mark className="hl-exp">concept</mark> Added by LBM25
                  </span>
                  {searchResult.has_relevance_labels && (
                    <span>
                      <span className="rel-badge">Relevant</span> Ground-truth BEIR judgment
                    </span>
                  )}
                  <span className="hl-legend-right">Click any card to read the full abstract</span>
                </div>

                {/* Side-by-Side Comparison */}
                <div className="compare-grid">
                  {/* BM25 Column */}
                  <div className="compare-col">
                    <div className="col-header col-bm25">
                      <div>
                        <h2>BM25</h2>
                        <p>Classic exact-keyword baseline</p>
                      </div>
                      <span className="col-count mono">Top {searchResult.bm25_results.length}</span>
                    </div>
                    <div className="doc-list">
                      {searchResult.bm25_results.map((doc) => (
                        <article
                          key={`bm-${doc.doc_id}`}
                          className={`doc-card ${hoveredDocId === doc.doc_id ? 'is-synced-hover' : ''}`}
                          onMouseEnter={() => setHoveredDocId(doc.doc_id)}
                          onMouseLeave={() => setHoveredDocId(null)}
                          onClick={() =>
                            setSelectedDoc({
                              ...doc,
                              source: 'BM25',
                              qTerms: searchResult.query_tokens,
                              eTerms: searchResult.expansions.map((e) => e.term),
                            })
                          }
                        >
                          <div className="doc-card-top">
                            <div className="doc-rank-group">
                              <span className="rank-badge rank-bm25 mono">#{doc.rank}</span>
                              {doc.relevance > 0 && <span className="rel-badge">Relevant</span>}
                            </div>
                            <span className="doc-score mono">{doc.score.toFixed(3)}</span>
                          </div>
                          <h3 className="doc-title">
                            <HighlightText
                              text={doc.title || `Document ${doc.doc_id}`}
                              queryTerms={searchResult.query_tokens}
                              expansionTerms={[]}
                            />
                          </h3>
                          <p className="doc-snippet">
                            <HighlightText
                              text={doc.snippet ?? doc.text}
                              queryTerms={searchResult.query_tokens}
                              expansionTerms={[]}
                              maxChars={195}
                            />
                          </p>
                          <div className="doc-foot">
                            <span className="doc-id mono">ID {doc.doc_id}</span>
                            <div className="doc-foot-actions">
                              {doc.article_url && (
                                <a
                                  href={doc.article_url}
                                  target="_blank"
                                  rel="noopener noreferrer"
                                  className="article-link-btn"
                                  onClick={(e) => e.stopPropagation()}
                                  title={
                                    doc.is_direct_link
                                      ? 'Open the original article in a new tab'
                                      : 'MS MARCO has no stored URL — searches the web for this passage'
                                  }
                                >
                                  <span>{doc.article_label || 'Open'}</span>
                                  <ExternalLinkIcon size={11} />
                                </a>
                              )}
                              <div className="score-bar-mini">
                                <div
                                  className="score-bar-fill fill-bm25"
                                  style={{ width: `${(doc.score / maxBm25Score) * 100}%` }}
                                />
                              </div>
                            </div>
                          </div>
                        </article>
                      ))}
                      {searchResult.bm25_results.length === 0 && (
                        <div className="empty-col">No matching documents found.</div>
                      )}
                    </div>
                  </div>

                  {/* LBM25 Column */}
                  <div className="compare-col">
                    <div className="col-header col-lbm25">
                      <div>
                        <h2>LBM25</h2>
                        <p>
                          Proposed · blended keyword + meaning (λ=
                          <span className="mono">{searchResult.params.effective_lambda.toFixed(2)}</span>)
                        </p>
                      </div>
                      <div className="col-header-right">
                        {searchResult.diff_summary.order_changed && (
                          <button
                            type="button"
                            className={`filter-pill ${onlyChanged ? 'is-active' : ''}`}
                            onClick={() => setOnlyChanged((v) => !v)}
                            title="Show only documents that moved rank or are new in top 10"
                          >
                            {onlyChanged ? 'Showing moved' : 'Only moved'}
                          </button>
                        )}
                        <span className="col-count mono">
                          Top {visibleLbm25Results.length}
                        </span>
                      </div>
                    </div>
                    <div className="doc-list">
                      {visibleLbm25Results.map((doc) => {
                        const delta = doc.rank_delta
                        const hasBoost = doc.matched_expansion_terms.length > 0
                        return (
                          <article
                            key={`lbm-${doc.doc_id}`}
                            className={`doc-card ${hasBoost ? 'doc-boosted' : ''} ${delta > 0 || doc.is_new ? 'doc-promoted' : ''} ${hoveredDocId === doc.doc_id ? 'is-synced-hover' : ''}`}
                            onMouseEnter={() => setHoveredDocId(doc.doc_id)}
                            onMouseLeave={() => setHoveredDocId(null)}
                            onClick={() =>
                              setSelectedDoc({
                                ...doc,
                                source: 'LBM25',
                                qTerms: searchResult.query_tokens,
                                eTerms: searchResult.expansions.map((e) => e.term),
                              })
                            }
                          >
                            <div className="doc-card-top">
                              <div className="doc-rank-group">
                                <span className="rank-badge rank-lbm25 mono">#{doc.rank}</span>
                                {doc.is_new ? (
                                  <span className="delta-badge delta-new">NEW</span>
                                ) : delta > 0 ? (
                                  <span className="delta-badge delta-up mono">▲ +{delta}</span>
                                ) : delta < 0 ? (
                                  <span className="delta-badge delta-down mono">▼ {delta}</span>
                                ) : (
                                  <span className="delta-badge delta-same">=</span>
                                )}
                                {doc.relevance > 0 && <span className="rel-badge">Relevant</span>}
                              </div>
                              <span className="doc-score mono">{doc.score.toFixed(3)}</span>
                            </div>
                            <h3 className="doc-title">
                              <HighlightText
                                text={doc.title || `Document ${doc.doc_id}`}
                                queryTerms={searchResult.query_tokens}
                                expansionTerms={searchResult.expansions.map((e) => e.term)}
                              />
                            </h3>
                            <p className="doc-snippet">
                              <HighlightText
                                text={doc.snippet ?? doc.text}
                                queryTerms={searchResult.query_tokens}
                                expansionTerms={searchResult.expansions.map((e) => e.term)}
                                maxChars={195}
                              />
                            </p>
                            <div className="doc-foot">
                              <span className="doc-id mono">
                                ID {doc.doc_id}
                                {hasBoost && (
                                  <span className="matched-exp-note">
                                    {' '}
                                    · +{doc.matched_expansion_terms.join(', ')}
                                  </span>
                                )}
                              </span>
                              <div className="doc-foot-actions">
                                {doc.article_url && (
                                  <a
                                    href={doc.article_url}
                                    target="_blank"
                                    rel="noopener noreferrer"
                                    className="article-link-btn article-link-accent"
                                    onClick={(e) => e.stopPropagation()}
                                    title={
                                      doc.is_direct_link
                                        ? 'Open the original article in a new tab'
                                        : 'MS MARCO has no stored URL — searches the web for this passage'
                                    }
                                  >
                                    <span>{doc.article_label || 'Open'}</span>
                                    <ExternalLinkIcon size={11} />
                                  </a>
                                )}
                                <div className="score-bar-mini">
                                  <div
                                    className="score-bar-fill fill-lbm25"
                                    style={{ width: `${(doc.score / maxLbm25Score) * 100}%` }}
                                  />
                                </div>
                              </div>
                            </div>
                          </article>
                        )
                      })}
                      {visibleLbm25Results.length === 0 && (
                        <div className="empty-col">
                          {onlyChanged
                            ? 'No documents changed rank for this query.'
                            : 'No matching documents found.'}
                        </div>
                      )}
                    </div>
                  </div>
                </div>
              </div>
            )}
          </section>
        )}

        {/* ==================== TAB 2: BENCHMARKS ==================== */}
        {activeTab === 'results' && (
          <section className="page-section fade-in">
            <div className="section-head">
              <div>
                <h1 className="page-title">Benchmark Results</h1>
                <p className="page-subtitle">
                  All figures below are loaded live from the thesis experiment CSVs in{' '}
                  <code className="inline-code">lbm25_thesis/results/</code>. Hyperparameters were
                  tuned once on SciFact Train and frozen for every test evaluation.
                </p>
              </div>
              <div className="dataset-pills" role="tablist" aria-label="Results dataset">
                {[
                  { id: 'scifact', label: 'SciFact' },
                  { id: 'trec-covid', label: 'TREC-COVID' },
                  { id: 'msmarco', label: 'MS MARCO' },
                ]
                  .filter((d) => (resultsData?.benchmarks?.[d.id]?.length ?? 0) > 0 || d.id !== 'msmarco')
                  .map((ds) => {
                    const qCount = resultsData?.benchmarks?.[ds.id]?.[0]?.num_queries
                    return (
                      <button
                        key={ds.id}
                        role="tab"
                        aria-selected={resultsDataset === ds.id}
                        className={`dataset-pill ${resultsDataset === ds.id ? 'is-active' : ''}`}
                        onClick={() => setResultsDataset(ds.id)}
                      >
                        <span className="ds-name">{ds.label}</span>
                        <span className="ds-count mono">
                          {qCount ? `${qCount} q` : '—'}
                        </span>
                      </button>
                    )
                  })}
              </div>
            </div>

            {!resultsData ? (
              <div className="panel-card">Loading benchmark results…</div>
            ) : (
              <>
                {/* KPI Cards */}
                <div className="kpi-grid">
                  <div className="kpi-card">
                    <div className="kpi-label">LBM25 NDCG@10</div>
                    <div className="kpi-val mono">
                      {lbm25Row ? Number(lbm25Row['ndcg@10']).toFixed(4) : '—'}
                    </div>
                    {lbm25Row && bm25Row && (
                      <div className="kpi-delta is-positive mono">
                        {(Number(lbm25Row['ndcg@10']) - Number(bm25Row['ndcg@10']) >= 0 ? '+' : '')}
                        {(Number(lbm25Row['ndcg@10']) - Number(bm25Row['ndcg@10'])).toFixed(4)} vs BM25
                      </div>
                    )}
                  </div>
                  <div className="kpi-card">
                    <div className="kpi-label">LBM25 Recall@10</div>
                    <div className="kpi-val mono">
                      {lbm25Row ? Number(lbm25Row['recall@10']).toFixed(4) : '—'}
                    </div>
                    {lbm25Row && bm25Row && (
                      <div className="kpi-delta mono">
                        {(Number(lbm25Row['recall@10']) - Number(bm25Row['recall@10']) >= 0 ? '+' : '')}
                        {(Number(lbm25Row['recall@10']) - Number(bm25Row['recall@10'])).toFixed(4)} vs BM25
                      </div>
                    )}
                  </div>
                  <div className="kpi-card">
                    <div className="kpi-label">Query Drift vs BM25</div>
                    <div className="kpi-val mono">
                      {activeDrift.summary.wins}W / {activeDrift.summary.losses}L
                    </div>
                    <div className="kpi-delta mono">
                      {activeDrift.summary.ties} ties ({activeDrift.summary.total} queries)
                    </div>
                  </div>
                  <div className="kpi-card">
                    <div className="kpi-label">Mean CPU Latency</div>
                    <div className="kpi-val mono">
                      {lbm25Row ? `${Number(lbm25Row.mean_latency_ms).toFixed(1)} ms` : '—'}
                    </div>
                    <div className="kpi-delta mono">
                      Frozen τ={frozenParams.tau}, k={frozenParams.k}, λ={frozenParams.lambda}
                    </div>
                  </div>
                </div>

                {/* Comparison Chart */}
                <div className="panel-card">
                  <div className="panel-head">
                    <div>
                      <h2>Method Comparison</h2>
                      <p>{selectedMetricMeta.hint}</p>
                    </div>
                    <div className="metric-tabs">
                      {METRIC_OPTIONS.map((m) => (
                        <button
                          key={m.key}
                          className={`mini-tab ${chartMetric === m.key ? 'is-active' : ''}`}
                          onClick={() => setChartMetric(m.key)}
                        >
                          {m.label}
                        </button>
                      ))}
                    </div>
                  </div>
                  <MethodBarChart
                    rows={activeBenchRows}
                    metricKey={selectedMetricMeta.key}
                    metricLabel={selectedMetricMeta.label}
                    lowerIsBetter={selectedMetricMeta.lower}
                    formatVal={selectedMetricMeta.fmt}
                  />
                </div>

                {/* Full Results Table */}
                <div className="panel-card">
                  <div className="panel-head">
                    <div>
                      <h2>Full Evaluation Table</h2>
                      <p>
                        {resultsDataset === 'scifact'
                          ? 'BEIR SciFact test split (300 queries, 5,183 abstracts).'
                          : resultsDataset === 'trec-covid'
                            ? 'BEIR TREC-COVID test split (50 queries, 171,332 abstracts). Sparse baselines + LBM25.'
                            : `BEIR MS MARCO ${activeBenchRows[0]?.split || 'test'} split (${activeBenchRows[0]?.num_queries ?? '—'} queries, 8,841,823 passages · df≥5, float16 V).`}
                      </p>
                    </div>
                    <button
                      type="button"
                      className="qol-chip-btn"
                      onClick={handleExportBenchmarkCsv}
                      disabled={!activeBenchRows.length}
                    >
                      <DownloadIcon size={13} />
                      <span>Export CSV</span>
                    </button>
                  </div>
                  <div className="table-scroll">
                    <table className="data-table">
                      <thead>
                        <tr>
                          <th>Method</th>
                          <th className="num">NDCG@10</th>
                          <th className="num">Recall@10</th>
                          <th className="num">Recall@100</th>
                          <th className="num">MRR</th>
                          <th className="num">Latency</th>
                          <th className="num">Memory</th>
                        </tr>
                      </thead>
                      <tbody>
                        {activeBenchRows.map((r) => {
                          const isLbm = r.method === 'LBM25'
                          return (
                            <tr key={r.method} className={isLbm ? 'row-highlight' : ''}>
                              <td>
                                <span className="method-name">{r.method}</span>
                                {isLbm && <span className="mini-tag">Proposed</span>}
                              </td>
                              <td className="num mono">{Number(r['ndcg@10']).toFixed(4)}</td>
                              <td className="num mono">{Number(r['recall@10']).toFixed(4)}</td>
                              <td className="num mono">{Number(r['recall@100']).toFixed(4)}</td>
                              <td className="num mono">{Number(r.mrr).toFixed(4)}</td>
                              <td className="num mono">{Number(r.mean_latency_ms).toFixed(2)} ms</td>
                              <td className="num mono">{Number(r.memory_mb).toFixed(1)} MB</td>
                            </tr>
                          )
                        })}
                      </tbody>
                    </table>
                  </div>
                </div>

                {/* Tuning Heatmap & Sensitivity (SciFact) */}
                <div className="two-col-panels">
                  <div className="panel-card">
                    <div className="panel-head-sm">
                      <h2>Hyperparameter Tuning (SciFact Train)</h2>
                      <p>Grid search over τ and k by mean NDCG@10. Never tuned on test.</p>
                    </div>
                    <GridHeatmap
                      rows={resultsData.grid_search}
                      frozenTau={frozenParams.tau}
                      frozenK={frozenParams.k}
                    />
                  </div>
                  <div className="panel-card">
                    <div className="panel-head-sm">
                      <h2>Semantic Weight Sensitivity (λ)</h2>
                      <p>How SciFact Test NDCG@10 & MRR respond as λ shifts from 0.1 to 0.4.</p>
                    </div>
                    <SensitivityChart rows={resultsData.lambda_sensitivity} />
                  </div>
                </div>

                {/* Statistical Significance */}
                <div className="panel-card">
                  <div className="panel-head">
                    <div>
                      <h2>Statistical Significance (LBM25 vs. Baselines)</h2>
                      <p>
                        Paired t-test and Wilcoxon signed-rank test on per-query scores (α = 0.05)
                        with effect sizes (Cohen’s d<sub>z</sub> and rank-biserial r).
                      </p>
                    </div>
                    <div className="metric-tabs">
                      {['ndcg@10', 'recall@10', 'recall@100', 'mrr'].map((m) => (
                        <button
                          key={m}
                          className={`mini-tab ${sigMetric === m ? 'is-active' : ''}`}
                          onClick={() => setSigMetric(m)}
                        >
                          {m.toUpperCase()}
                        </button>
                      ))}
                    </div>
                  </div>
                  <div className="table-scroll">
                    <table className="data-table">
                      <thead>
                        <tr>
                          <th>Comparison</th>
                          <th className="num">Δ Mean</th>
                          <th className="num">Paired t (p)</th>
                          <th className="num">Cohen’s d<sub>z</sub></th>
                          <th className="num">Wilcoxon p</th>
                          <th className="num">Rank-biserial r</th>
                          <th className="num">W / L / T</th>
                          <th>Verdict</th>
                        </tr>
                      </thead>
                      <tbody>
                        {activeSigRows.map((row) => {
                          const diff = Number(row.mean_diff)
                          const sigAny = row.t_significant || row.wilcoxon_significant
                          return (
                            <tr key={`${row.method_b}-${row.metric}`}>
                              <td className="method-name">LBM25 vs {row.method_b}</td>
                              <td
                                className={`num mono ${diff > 0 ? 'txt-gain' : diff < 0 ? 'txt-loss' : ''}`}
                              >
                                {diff >= 0 ? '+' : ''}
                                {diff.toFixed(4)}
                              </td>
                              <td className="num mono">{formatP(row.t_pvalue)}</td>
                              <td className="num mono">{Number(row.cohens_dz).toFixed(3)}</td>
                              <td className="num mono">{formatP(row.wilcoxon_pvalue)}</td>
                              <td className="num mono">{Number(row.rank_biserial_r).toFixed(3)}</td>
                              <td className="num mono">
                                {row.wins} / {row.losses} / {row.ties}
                              </td>
                              <td>
                                {sigAny ? (
                                  <span
                                    className={`verdict-pill ${diff >= 0 ? 'verdict-win' : 'verdict-loss'}`}
                                  >
                                    {diff >= 0 ? 'Sig. Higher' : 'Sig. Lower'}
                                  </span>
                                ) : (
                                  <span className="verdict-pill verdict-neutral">Not sig.</span>
                                )}
                              </td>
                            </tr>
                          )
                        })}
                      </tbody>
                    </table>
                  </div>
                </div>

                {/* Query Drift Explorer */}
                <div className="panel-card">
                  <div className="panel-head">
                    <div>
                      <h2>Query Drift Explorer (LBM25 vs BM25)</h2>
                      <p>
                        Click any query below to jump straight into the live comparison and see the
                        exact expansion terms that caused the gain or drop.
                      </p>
                    </div>
                  </div>
                  <DriftStrip {...activeDrift.summary} />

                  <div className="drift-columns">
                    <div>
                      <h3 className="drift-subhead txt-gain">Top Improved Queries</h3>
                      <div className="drift-list">
                        {activeDrift.top_wins.map((q) => (
                          <button
                            key={`win-${q.query_id}`}
                            className="drift-item"
                            onClick={() => handleInspectDriftQuery(resultsDataset, q.query_text)}
                          >
                            <div className="drift-item-text">{q.query_text}</div>
                            <div className="drift-item-meta mono">
                              <span className="txt-gain">+{Number(q['diff_ndcg@10']).toFixed(3)}</span>
                              <span className="drift-open">
                                Inspect <ArrowRightIcon size={13} />
                              </span>
                            </div>
                          </button>
                        ))}
                      </div>
                    </div>

                    <div>
                      <h3 className="drift-subhead txt-loss">Top Lower-Scoring Queries</h3>
                      <div className="drift-list">
                        {activeDrift.top_losses.map((q) => (
                          <button
                            key={`loss-${q.query_id}`}
                            className="drift-item"
                            onClick={() => handleInspectDriftQuery(resultsDataset, q.query_text)}
                          >
                            <div className="drift-item-text">{q.query_text}</div>
                            <div className="drift-item-meta mono">
                              <span className="txt-loss">{Number(q['diff_ndcg@10']).toFixed(3)}</span>
                              <span className="drift-open">
                                Inspect <ArrowRightIcon size={13} />
                              </span>
                            </div>
                          </button>
                        ))}
                      </div>
                    </div>
                  </div>
                </div>
              </>
            )}
          </section>
        )}

        {/* ==================== TAB 3: HOW IT WORKS ==================== */}
        {activeTab === 'guide' && (
          <section className="page-section fade-in">
            <div className="section-head">
              <div>
                <h1 className="page-title">How LBM25 Works</h1>
                <p className="page-subtitle">
                  A plain-language guide to Lightweight Semantic Query Expansion—designed so both
                  researchers and first-time visitors can follow every step.
                </p>
              </div>
            </div>

            <div className="steps-grid">
              <div className="step-card">
                <div className="step-num mono">01</div>
                <h3>Build a concept map offline</h3>
                <p>
                  Every unique word in the document collection is converted into a 384-number
                  meaning vector using <strong>all-MiniLM-L6-v2</strong>, normalized, and saved to
                  disk. This happens once—never per search.
                </p>
              </div>
              <div className="step-card">
                <div className="step-num mono">02</div>
                <h3>Understand the query once</h3>
                <p>
                  When a user types a query, LBM25 encodes it into a single vector on CPU and
                  compares it against the saved vocabulary matrix in one fast dot product.
                </p>
              </div>
              <div className="step-card">
                <div className="step-num mono">03</div>
                <h3>Keep only fresh, strong synonyms</h3>
                <p>
                  Any word matching a query word or its stem is removed. From what’s left, only the
                  top <strong>k</strong> words with similarity ≥ <strong>τ</strong> are kept. If
                  none qualify, LBM25 safely falls back to exact BM25.
                </p>
              </div>
              <div className="step-card">
                <div className="step-num mono">04</div>
                <h3>Score in a single pass</h3>
                <p>
                  Exact matches and the selected related concepts are scored together in one sweep
                  over the inverted index—preserving exact-keyword precision while bridging wording
                  gaps.
                </p>
              </div>
            </div>

            <div className="formula-card">
              <div className="formula-label">The LBM25 Scoring Formula</div>
              <div className="formula-box mono">
                Score(D) = (1 − λ) · BM25(D, Q) + λ · (1 / |E|) · Σ<sub>e ∈ E</sub> cos(v<sub>Q</sub>, v<sub>e</sub>) · BM25(D, e)
              </div>
              <div className="formula-keys">
                <div>
                  <strong className="mono">Q</strong> — Your original query words (anchored weight{' '}
                  <span className="mono">1 − λ</span>).
                </div>
                <div>
                  <strong className="mono">E</strong> — Up to <span className="mono">k</span> new
                  related words with similarity ≥ <span className="mono">τ</span>.
                </div>
                <div>
                  <strong className="mono">λ</strong> — How much weight to give added meaning
                  (default <span className="mono">0.3</span>; automatically{' '}
                  <span className="mono">0</span> when <span className="mono">E</span> is empty).
                </div>
                <div>
                  <strong className="mono">cos(v_Q, v_e)</strong> — Weights stronger semantic
                  matches higher than weaker ones.
                </div>
              </div>
            </div>

            <div className="panel-card">
              <div className="panel-head-sm">
                <h2>Plain-English Glossary</h2>
                <p>Quick definitions for the metrics and terms used across the explorer.</p>
              </div>
              <div className="glossary-grid">
                <div className="glossary-item">
                  <h4>BM25</h4>
                  <p>
                    The classic gold-standard keyword search algorithm. Fast and reliable, but misses
                    documents that use different phrasing or synonyms.
                  </p>
                </div>
                <div className="glossary-item">
                  <h4>NDCG@10</h4>
                  <p>
                    Measures whether the most relevant documents appear near the very top of the
                    first 10 results. Score ranges from 0 (worst) to 1 (perfect order).
                  </p>
                </div>
                <div className="glossary-item">
                  <h4>Recall@10 / Recall@100</h4>
                  <p>
                    The fraction of all known relevant documents that show up anywhere inside the
                    top 10 (or top 100) returned results.
                  </p>
                </div>
                <div className="glossary-item">
                  <h4>MRR (Mean Reciprocal Rank)</h4>
                  <p>
                    Focuses on the single highest relevant hit: 1.0 if it’s #1, 0.5 if it’s #2, 0.33
                    if it’s #3, averaged across queries.
                  </p>
                </div>
                <div className="glossary-item">
                  <h4>Query Drift</h4>
                  <p>
                    When adding expansion terms pulls results off-topic—classic pseudo-relevance
                    feedback (RM3) suffers heavily from this on SciFact.
                  </p>
                </div>
                <div className="glossary-item">
                  <h4>Statistical Significance</h4>
                  <p>
                    Paired t-test and Wilcoxon tests check whether a difference across queries is
                    likely real rather than random luck (threshold: p &lt; 0.05).
                  </p>
                </div>
              </div>
            </div>
          </section>
        )}
      </main>

      <footer className="site-footer">
        <div className="footer-inner">
          <span>
            <strong>LBM25</strong> — Lightweight Semantic Query Expansion · CPU-Only Research
            Prototype
          </span>
          <span>
            Datasets: BEIR SciFact, TREC-COVID &amp; MS MARCO · Encoder: sentence-transformers/all-MiniLM-L6-v2
          </span>
        </div>
      </footer>

      {/* Document Reader Modal */}
      {selectedDoc && (
        <div
          className="modal-backdrop fade-in"
          onClick={() => setSelectedDoc(null)}
          role="dialog"
          aria-modal="true"
          aria-label="Document details"
        >
          <div className="modal-card" onClick={(e) => e.stopPropagation()}>
            <div className="modal-head">
              <div className="modal-meta">
                <span
                  className={`rank-badge ${selectedDoc.source === 'LBM25' ? 'rank-lbm25' : 'rank-bm25'} mono`}
                >
                  {selectedDoc.source} #{selectedDoc.rank}
                </span>
                <span className="doc-id mono">ID {selectedDoc.doc_id}</span>
                <span className="doc-score mono">Score {selectedDoc.score.toFixed(4)}</span>
                {selectedDoc.relevance > 0 && <span className="rel-badge">Relevant</span>}
              </div>
              <button
                className="icon-btn"
                onClick={() => setSelectedDoc(null)}
                aria-label="Close document preview"
              >
                <CloseIcon />
              </button>
            </div>
            <h2 className="modal-title">
              <HighlightText
                text={selectedDoc.title || `Document ${selectedDoc.doc_id}`}
                queryTerms={selectedDoc.qTerms}
                expansionTerms={selectedDoc.source === 'LBM25' ? selectedDoc.eTerms : []}
              />
            </h2>
            <p className="modal-body">
              <HighlightText
                text={selectedDoc.text}
                queryTerms={selectedDoc.qTerms}
                expansionTerms={selectedDoc.source === 'LBM25' ? selectedDoc.eTerms : []}
              />
            </p>
            <div className="modal-actions">
              {selectedDoc.article_url && (
                <a
                  href={selectedDoc.article_url}
                  target="_blank"
                  rel="noopener noreferrer"
                  className="modal-link-primary"
                >
                  <ExternalLinkIcon size={14} />
                  <span>
                    {selectedDoc.is_direct_link
                      ? `${selectedDoc.article_label || 'Open Article'} (New Tab)`
                      : selectedDoc.article_label || 'Find on Web'}
                  </span>
                </a>
              )}
              {selectedDoc.secondary_url && (
                <a
                  href={selectedDoc.secondary_url}
                  target="_blank"
                  rel="noopener noreferrer"
                  className="modal-link-secondary"
                >
                  <ExternalLinkIcon size={13} />
                  <span>{selectedDoc.secondary_label}</span>
                </a>
              )}
              <button
                type="button"
                className="modal-link-secondary"
                onClick={() => {
                  const citation = `${selectedDoc.title ? `${selectedDoc.title}\n` : ''}${selectedDoc.text}\n[Doc ID: ${selectedDoc.doc_id}${selectedDoc.article_url ? ` | ${selectedDoc.article_url}` : ''}]`
                  flashCopied('modal-copy', citation)
                }}
              >
                {copiedKey === 'modal-copy' ? <CheckIcon size={13} /> : <CopyIcon size={13} />}
                <span>{copiedKey === 'modal-copy' ? 'Copied!' : 'Copy Abstract'}</span>
              </button>
            </div>
            {!selectedDoc.is_direct_link && (
              <div className="modal-note">
                BEIR MS MARCO does not store original source URLs, so “Find on Web” searches for
                this passage directly on Google.
              </div>
            )}
            <div className="modal-foot">
              <div>
                <strong>Matched query terms:</strong>{' '}
                {selectedDoc.matched_query_terms?.length
                  ? selectedDoc.matched_query_terms.join(', ')
                  : 'None'}
              </div>
              {selectedDoc.source === 'LBM25' && (
                <div>
                  <strong>Matched expansion concepts:</strong>{' '}
                  {selectedDoc.matched_expansion_terms?.length
                    ? selectedDoc.matched_expansion_terms.join(', ')
                    : 'None'}
                </div>
              )}
            </div>
          </div>
        </div>
      )}
    </div>
  )
}

export default App
