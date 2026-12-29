import { useState } from 'react'

export function MethodBarChart({ rows, metricKey, metricLabel, lowerIsBetter = false, formatVal }) {
  const [hovered, setHovered] = useState(null)
  if (!rows || !rows.length) {
    return <div className="chart-empty">No benchmark data available.</div>
  }

  const sorted = [...rows].sort((a, b) => {
    const av = Number(a[metricKey] ?? 0)
    const bv = Number(b[metricKey] ?? 0)
    return lowerIsBetter ? av - bv : bv - av
  })

  const maxVal = Math.max(...sorted.map((r) => Number(r[metricKey] ?? 0)), 1e-9)

  return (
    <div className="bar-chart" role="img" aria-label={`Bar chart comparing methods by ${metricLabel}`}>
      {sorted.map((row) => {
        const value = Number(row[metricKey] ?? 0)
        const pct = Math.max(2, (value / maxVal) * 100)
        const isLbm = row.method === 'LBM25'
        const isBm = row.method === 'BM25'
        const isHovered = hovered === row.method
        return (
          <div
            key={row.method}
            className={`bar-row ${isLbm ? 'is-lbm' : ''} ${isBm ? 'is-bm' : ''} ${isHovered ? 'is-hovered' : ''}`}
            onMouseEnter={() => setHovered(row.method)}
            onMouseLeave={() => setHovered(null)}
          >
            <div className="bar-label">
              <span>{row.method}</span>
              {isLbm && <span className="mini-tag">Ours</span>}
            </div>
            <div className="bar-track">
              <div className="bar-fill" style={{ width: `${pct}%` }} />
            </div>
            <div className="bar-value mono">{formatVal(value)}</div>
          </div>
        )
      })}
    </div>
  )
}

export function GridHeatmap({ rows, frozenTau, frozenK }) {
  const [hoverCell, setHoverCell] = useState(null)
  if (!rows || !rows.length) {
    return <div className="chart-empty">No tuning grid data available.</div>
  }

  const taus = Array.from(new Set(rows.map((r) => Number(r.tau)))).sort((a, b) => a - b)
  const ks = Array.from(new Set(rows.map((r) => Number(r.k)))).sort((a, b) => a - b)
  const vals = rows.map((r) => Number(r['ndcg@10']))
  const minV = Math.min(...vals)
  const maxV = Math.max(...vals)
  const span = Math.max(maxV - minV, 1e-6)

  const cellMap = new Map()
  for (const r of rows) {
    cellMap.set(`${Number(r.tau)}|${Number(r.k)}`, r)
  }

  return (
    <div className="heatmap-wrap">
      <div
        className="heatmap-grid"
        style={{ gridTemplateColumns: `64px repeat(${ks.length}, minmax(72px, 1fr))` }}
      >
        <div className="heatmap-corner">τ \ k</div>
        {ks.map((k) => (
          <div key={k} className="heatmap-col-head mono">
            k = {k}
          </div>
        ))}
        {taus.map((tau) => (
          <div key={tau} className="heatmap-row-group">
            <div className="heatmap-row-head mono">τ = {tau.toFixed(1)}</div>
            {ks.map((k) => {
              const cell = cellMap.get(`${tau}|${k}`)
              const v = cell ? Number(cell['ndcg@10']) : 0
              const t = (v - minV) / span
              const isWinner = Number(frozenTau) === tau && Number(frozenK) === k
              const bgAlpha = 0.08 + t * 0.72
              return (
                <div
                  key={`${tau}-${k}`}
                  className={`heatmap-cell mono ${isWinner ? 'is-winner' : ''}`}
                  style={{
                    backgroundColor: `color-mix(in srgb, var(--accent) ${Math.round(bgAlpha * 100)}%, var(--surface))`,
                    color: t > 0.62 ? '#ffffff' : 'var(--text)',
                  }}
                  onMouseEnter={() => setHoverCell(cell)}
                  onMouseLeave={() => setHoverCell(null)}
                >
                  <span>{v.toFixed(4)}</span>
                  {isWinner && <span className="winner-dot" title="Best on SciFact Train" />}
                </div>
              )
            })}
          </div>
        ))}
      </div>
      <div className="heatmap-caption">
        {hoverCell ? (
          <span>
            <strong className="mono">
              τ={Number(hoverCell.tau).toFixed(1)}, k={hoverCell.k}
            </strong>{' '}
            · NDCG@10 <strong className="mono">{Number(hoverCell['ndcg@10']).toFixed(4)}</strong> ·
            Recall@10 <strong className="mono">{Number(hoverCell['recall@10']).toFixed(4)}</strong> ·
            avg |E| <strong className="mono">{Number(hoverCell.avg_expansion_terms).toFixed(2)}</strong>
          </span>
        ) : (
          <span>
            Outlined cell marks the winning config frozen from SciFact Train (
            <span className="mono">
              τ={Number(frozenTau).toFixed(1)}, k={frozenK}
            </span>
            ). Hover any cell for details.
          </span>
        )}
      </div>
    </div>
  )
}

export function SensitivityChart({ rows }) {
  const [hovered, setHovered] = useState(null)
  if (!rows || !rows.length) {
    return <div className="chart-empty">No sensitivity data available.</div>
  }

  const sorted = [...rows].sort((a, b) => Number(a.lambda) - Number(b.lambda))
  const W = 440
  const H = 200
  const padL = 52
  const padR = 24
  const padT = 20
  const padB = 34

  const ndcgs = sorted.map((r) => Number(r['ndcg@10']))
  const mrrs = sorted.map((r) => Number(r.mrr))
  const allVals = [...ndcgs, ...mrrs]
  const minY = Math.floor((Math.min(...allVals) - 0.004) * 1000) / 1000
  const maxY = Math.ceil((Math.max(...allVals) + 0.004) * 1000) / 1000
  const spanY = Math.max(maxY - minY, 0.005)

  const xPos = (i) =>
    sorted.length === 1
      ? (padL + W - padR) / 2
      : padL + (i / (sorted.length - 1)) * (W - padL - padR)
  const yPos = (val) => padT + (1 - (val - minY) / spanY) * (H - padT - padB)

  const buildPath = (vals) =>
    vals.map((v, i) => `${i === 0 ? 'M' : 'L'} ${xPos(i).toFixed(1)} ${yPos(v).toFixed(1)}`).join(' ')

  const ticks = 4
  const yTicks = Array.from({ length: ticks + 1 }, (_, i) => minY + (i / ticks) * spanY)

  return (
    <div className="sens-wrap">
      <svg viewBox={`0 0 ${W} ${H}`} className="sens-svg" role="img" aria-label="Lambda sensitivity line chart">
        {yTicks.map((tv) => (
          <g key={tv}>
            <line
              x1={padL}
              y1={yPos(tv)}
              x2={W - padR}
              y2={yPos(tv)}
              stroke="var(--border)"
              strokeDasharray="3 3"
            />
            <text
              x={padL - 8}
              y={yPos(tv) + 4}
              textAnchor="end"
              fontSize="11"
              fill="var(--text-muted)"
              className="mono"
            >
              {tv.toFixed(3)}
            </text>
          </g>
        ))}

        <path d={buildPath(ndcgs)} fill="none" stroke="var(--accent)" strokeWidth="2.5" />
        <path
          d={buildPath(mrrs)}
          fill="none"
          stroke="var(--bm25)"
          strokeWidth="2"
          strokeDasharray="5 4"
        />

        {sorted.map((r, i) => {
          const cx = xPos(i)
          const cyN = yPos(Number(r['ndcg@10']))
          const cyM = yPos(Number(r.mrr))
          const isDefault = Math.abs(Number(r.lambda) - 0.3) < 1e-6
          return (
            <g
              key={r.lambda}
              onMouseEnter={() => setHovered(r)}
              onMouseLeave={() => setHovered(null)}
              style={{ cursor: 'pointer' }}
            >
              <line
                x1={cx}
                y1={padT}
                x2={cx}
                y2={H - padB}
                stroke="transparent"
                strokeWidth="28"
              />
              {isDefault && (
                <line
                  x1={cx}
                  y1={padT}
                  x2={cx}
                  y2={H - padB}
                  stroke="var(--accent-border)"
                  strokeWidth="1.5"
                />
              )}
              <circle
                cx={cx}
                cy={cyN}
                r={hovered?.lambda === r.lambda ? 6 : 4.5}
                fill="var(--accent)"
                stroke="var(--surface)"
                strokeWidth="2"
              />
              <circle
                cx={cx}
                cy={cyM}
                r={hovered?.lambda === r.lambda ? 5.5 : 4}
                fill="var(--bm25)"
                stroke="var(--surface)"
                strokeWidth="2"
              />
              <text
                x={cx}
                y={H - 12}
                textAnchor="middle"
                fontSize="11.5"
                fontWeight={isDefault ? '700' : '500'}
                fill={isDefault ? 'var(--accent-text)' : 'var(--text-secondary)'}
                className="mono"
              >
                λ={Number(r.lambda).toFixed(1)}
              </text>
            </g>
          )
        })}
      </svg>

      <div className="sens-footer">
        <div className="sens-legend">
          <span>
            <i className="legend-dot" style={{ background: 'var(--accent)' }} /> NDCG@10
          </span>
          <span>
            <i className="legend-dot legend-dash" style={{ background: 'var(--bm25)' }} /> MRR
          </span>
        </div>
        <div className="sens-readout mono">
          {hovered
            ? `λ=${Number(hovered.lambda).toFixed(1)} · NDCG@10 ${Number(hovered['ndcg@10']).toFixed(4)} · MRR ${Number(hovered.mrr).toFixed(4)}`
            : 'Default λ = 0.3 highlighted'}
        </div>
      </div>
    </div>
  )
}

export function DriftStrip({ wins, ties, losses, total }) {
  const safeTotal = Math.max(total || wins + ties + losses, 1)
  const wPct = (wins / safeTotal) * 100
  const tPct = (ties / safeTotal) * 100
  const lPct = (losses / safeTotal) * 100

  return (
    <div className="drift-strip-wrap">
      <div className="drift-strip" role="img" aria-label={`${wins} wins, ${ties} ties, ${losses} losses`}>
        <div className="drift-seg seg-win" style={{ width: `${wPct}%` }} title={`Wins: ${wins}`} />
        <div className="drift-seg seg-tie" style={{ width: `${tPct}%` }} title={`Ties: ${ties}`} />
        <div className="drift-seg seg-loss" style={{ width: `${lPct}%` }} title={`Losses: ${losses}`} />
      </div>
      <div className="drift-legend">
        <span>
          <i className="legend-dot" style={{ background: 'var(--gain)' }} />
          <strong>{wins}</strong> improved
        </span>
        <span>
          <i className="legend-dot" style={{ background: 'var(--border-strong)' }} />
          <strong>{ties}</strong> unchanged ({((ties / safeTotal) * 100).toFixed(1)}%)
        </span>
        <span>
          <i className="legend-dot" style={{ background: 'var(--loss)' }} />
          <strong>{losses}</strong> lower
        </span>
      </div>
    </div>
  )
}
