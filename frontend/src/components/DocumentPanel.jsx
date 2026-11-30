import { useRef, useState } from 'react'
import * as api from '../services/api'

const STATUS = {
  ready: 'bg-teal-soft text-teal-dark',
  processing: 'bg-amber-soft text-ink',
  failed: 'bg-red-100 text-danger',
  deleting: 'bg-amber-soft text-ink',
}

export default function DocumentPanel({ documents, selected, onToggle, onChanged }) {
  const input = useRef(null)
  const [uploads, setUploads] = useState([]) // in-flight files
  const [error, setError] = useState('')
  const [drag, setDrag] = useState(false)

  async function handleFiles(files) {
    setError('')
    for (const file of files) {
      setUploads((u) => [...u, file.name])
      try {
        await api.uploadDocument(file)
        await onChanged()
      } catch (err) {
        setError(`${file.name}: ${err.message}`)
      } finally {
        setUploads((u) => u.filter((n) => n !== file.name))
      }
    }
  }

  async function remove(doc) {
    if (!window.confirm(`Delete “${doc.file_name}” and all its passages?`)) return
    try {
      await api.deleteDocument(doc.document_id)
      await onChanged()
    } catch (err) {
      setError(err.message)
    }
  }

  return (
    <aside className="space-y-4">
      <div
        onDragOver={(e) => { e.preventDefault(); setDrag(true) }}
        onDragLeave={() => setDrag(false)}
        onDrop={(e) => { e.preventDefault(); setDrag(false); handleFiles([...e.dataTransfer.files]) }}
        className={`border-2 border-dashed rounded-lg p-5 text-center transition-colors ${drag ? 'border-teal bg-teal-soft' : 'border-line bg-card'}`}
      >
        <p className="text-sm">Drop PDF or DOCX files here</p>
        <button onClick={() => input.current.click()} className="mt-2 bg-teal text-white text-sm rounded px-3 py-1.5 hover:bg-teal-dark">
          Choose files
        </button>
        <input ref={input} type="file" multiple hidden accept=".pdf,.docx,.txt,.md"
          onChange={(e) => { handleFiles([...e.target.files]); e.target.value = '' }} />
        <p className="text-xs text-muted mt-2">Up to 20 MB each. PDF, DOCX, TXT, MD.</p>
      </div>

      {error && <p role="alert" className="text-sm text-danger bg-red-50 border border-red-200 rounded p-2">{error}</p>}

      <ul className="space-y-2">
        {uploads.map((n) => (
          <li key={n} className="bg-card border border-line rounded p-3 text-sm flex justify-between">
            <span className="truncate">{n}</span><span className="text-muted">Processing…</span>
          </li>
        ))}
        {documents.map((d) => (
          <li key={d.document_id} className="bg-card border border-line rounded p-3">
            <div className="flex items-start gap-2">
              <input type="checkbox" aria-label={`Search only in ${d.file_name}`} className="mt-1 accent-teal"
                checked={selected.includes(d.document_id)} onChange={() => onToggle(d.document_id)} disabled={d.status !== 'ready'} />
              <div className="min-w-0 flex-1">
                <p className="text-sm font-medium truncate" title={d.file_name}>{d.file_name}</p>
                <p className="text-xs text-muted">
                  {d.chunk_count} passages{d.page_count ? ` · ${d.page_count} pages` : ''}
                </p>
                {d.warnings.map((w) => <p key={w} className="text-xs text-amber-700 mt-1">⚠ {w}</p>)}
              </div>
              <span className={`text-xs rounded px-1.5 py-0.5 ${STATUS[d.status]}`}>{d.status}</span>
            </div>
            <button onClick={() => remove(d)} className="text-xs text-danger underline mt-2">Delete</button>
          </li>
        ))}
        {!documents.length && !uploads.length && (
          <li className="text-sm text-muted">No documents yet. Upload one to start asking questions.</li>
        )}
      </ul>
      {selected.length > 0 && <p className="text-xs text-muted">Searching only {selected.length} selected document(s). Untick all to search everything.</p>}
    </aside>
  )
}
