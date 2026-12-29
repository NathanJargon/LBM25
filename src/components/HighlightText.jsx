function escapeRegex(value) {
  return value.replace(/[.*+?^${}()|[\]\\]/g, '\\$&')
}

export function HighlightText({ text, queryTerms = [], expansionTerms = [], maxChars }) {
  if (!text) return null
  const snippet =
    maxChars && text.length > maxChars ? `${text.slice(0, maxChars).trimEnd()}…` : text

  const qSet = new Set(queryTerms.map((t) => t.toLowerCase()))
  const eSet = new Set(expansionTerms.map((t) => t.toLowerCase()))
  const allTerms = Array.from(new Set([...qSet, ...eSet])).filter((t) => t.length > 0)

  if (!allTerms.length) {
    return <>{snippet}</>
  }

  // Sort longer terms first to avoid partial shadowing
  allTerms.sort((a, b) => b.length - a.length)
  const pattern = new RegExp(`\\b(${allTerms.map(escapeRegex).join('|')})\\b`, 'gi')
  const parts = snippet.split(pattern)

  return (
    <>
      {parts.map((part, idx) => {
        const low = part.toLowerCase()
        if (eSet.has(low)) {
          return (
            <mark key={idx} className="hl-exp" title="Added by LBM25 semantic expansion">
              {part}
            </mark>
          )
        }
        if (qSet.has(low)) {
          return (
            <mark key={idx} className="hl-query" title="Exact query keyword">
              {part}
            </mark>
          )
        }
        return <span key={idx}>{part}</span>
      })}
    </>
  )
}
