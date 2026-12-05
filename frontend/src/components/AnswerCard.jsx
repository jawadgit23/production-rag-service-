import { useState } from 'react'

function Score({ value }) {
  const pct = Math.max(0, Math.min(1, value)) * 100
  return (
    <span className="inline-flex items-center gap-2" title="Cosine similarity: how close the passage is to the question. Not a probability the answer is right.">
      <span className="w-20 h-1.5 bg-line rounded overflow-hidden"><span className="block h-full bg-amber" style={{ width: `${pct}%` }} /></span>
      <span className="font-mono text-xs">{value.toFixed(3)}</span>
    </span>
  )
}

const SOURCE_BADGE = {
  documents: { label: 'From your documents', cls: 'bg-teal-soft text-teal-dark' },
  web: { label: 'From the web', cls: 'bg-amber-soft text-ink' },
  both: { label: 'Documents + web', cls: 'bg-teal-soft text-teal-dark' },
  none: { label: 'Not found', cls: 'bg-line text-muted' },
}

function host(url) {
  try { return new URL(url).hostname.replace(/^www\./, '') } catch { return url }
}

export default function AnswerCard({ item }) {
  const [open, setOpen] = useState(false)
  const { question, error, data } = item
  const where = (c) => [c.page && `page ${c.page}`, c.section].filter(Boolean).join(' · ')

  return (
    <article className="space-y-3">
      <p className="font-medium text-right ml-auto max-w-[85%] bg-teal text-white rounded-lg px-4 py-2">{question}</p>
      {error ? (
        <p role="alert" className="bg-red-50 border border-red-200 text-danger rounded-lg p-4 text-sm">{error}</p>
      ) : !data ? (
        <p className="text-muted text-sm">Searching your documents…</p>
      ) : (
        <div className="bg-card border border-line rounded-lg p-5 space-y-4">
          <div className="flex flex-wrap items-center gap-2 text-xs">
            {data.answer_source && (
              <span className={`rounded px-2 py-0.5 font-medium ${SOURCE_BADGE[data.answer_source].cls}`}>{SOURCE_BADGE[data.answer_source].label}</span>
            )}
            {data.tools_used?.length > 0 && (
              <span className="text-muted" title="The model decides whether to call web_search">
                tools: {data.tools_used.join(' → ')}{data.web_search_ms != null && ` (web search ${data.web_search_ms} ms)`}
              </span>
            )}
          </div>
          <p className={`font-serif text-lg leading-relaxed whitespace-pre-wrap ${data.refused ? 'text-muted italic' : ''}`}>{data.answer}</p>

          {data.citations.length > 0 && (
            <div>
              <h3 className="text-sm font-semibold mb-1">Sources</h3>
              <ul className="space-y-1">
                {data.citations.map((c) => (
                  <li key={c.source_id} className="text-sm flex flex-wrap gap-x-2">
                    <span className="font-mono bg-teal-soft text-teal-dark rounded px-1.5">{c.source_id}</span>
                    <span className="font-medium">{c.file_name}</span>
                    <span className="text-muted">{where(c)}</span>
                  </li>
                ))}
              </ul>
            </div>
          )}

          {data.web_sources?.length > 0 && (
            <div className="rounded border border-amber bg-amber-soft/50 p-3">
              <h3 className="text-sm font-semibold mb-1">Web sources <span className="font-normal text-muted">(from the internet, not your documents)</span></h3>
              <ul className="space-y-2">
                {data.web_sources.map((w) => (
                  <li key={w.source_id} className="text-sm">
                    <span className="font-mono bg-amber-soft text-ink rounded px-1.5 mr-2">{w.source_id}</span>
                    <a href={w.url} target="_blank" rel="noopener noreferrer" className="text-teal underline font-medium">{w.title}</a>
                    <span className="text-muted"> · {host(w.url)}</span>
                    {w.cited && <span className="ml-2 text-xs bg-teal-soft text-teal-dark rounded px-1.5 py-0.5">cited</span>}
                    <p className="text-muted text-xs mt-0.5">{w.snippet}</p>
                  </li>
                ))}
              </ul>
              {data.web_results_filtered > 0 && <p className="text-xs text-muted mt-2">{data.web_results_filtered} result(s) were removed because they contained instruction-like text.</p>}
            </div>
          )}

          <div className="border-t border-line pt-3">
            <button onClick={() => setOpen(!open)} aria-expanded={open} className="text-sm text-teal font-medium">
              {open ? 'Hide' : 'Show'} retrieved passages ({data.retrieved_count} fetched)
            </button>
            <span className="text-xs text-muted ml-3">{data.latency_ms} ms · threshold {data.similarity_threshold}</span>
            {open && (
              <ol className="mt-3 space-y-3">
                {data.retrieved_chunks.map((c) => (
                  <li key={c.chunk_id} className="border border-line rounded p-3 bg-paper/60">
                    <div className="flex flex-wrap items-center justify-between gap-2 mb-2">
                      <span className="text-sm"><span className="font-mono text-teal-dark mr-2">{c.source_id}</span>{c.file_name} <span className="text-muted">{where(c)}</span>{c.used_for_answer && <span className="ml-2 text-xs bg-teal-soft text-teal-dark rounded px-1.5 py-0.5">sent to model</span>}</span>
                      <span className="inline-flex items-center gap-3"><span className="text-xs text-muted" title="Share of your question's keywords found in this passage">keywords {Math.round((c.keyword_match || 0) * 100)}%</span><Score value={c.score} /></span>
                    </div>
                    <p className="text-sm leading-relaxed whitespace-pre-wrap">{c.text}</p>
                  </li>
                ))}
                {!data.retrieved_chunks.length && <li className="text-sm text-muted">No passages were retrieved.</li>}
              </ol>
            )}
          </div>
        </div>
      )}
    </article>
  )
}
