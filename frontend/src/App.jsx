import { useCallback, useEffect, useRef, useState } from 'react'
import * as api from './services/api'
import AuthPanel from './components/AuthPanel.jsx'
import DocumentPanel from './components/DocumentPanel.jsx'
import AnswerCard from './components/AnswerCard.jsx'

export default function App() {
  const [authed, setAuthed] = useState(!!api.getToken())
  const [documents, setDocuments] = useState([])
  const [selected, setSelected] = useState([])
  const [thread, setThread] = useState([])
  const [question, setQuestion] = useState('')
  const [busy, setBusy] = useState(false)
  const end = useRef(null)

  const refresh = useCallback(async () => {
    try {
      const docs = await api.listDocuments()
      setDocuments(docs)
      setSelected((s) => s.filter((id) => docs.some((d) => d.document_id === id)))
    } catch (err) {
      if (err.status === 401) setAuthed(false)
    }
  }, [])

  useEffect(() => { if (authed) refresh() }, [authed, refresh])
  useEffect(() => { end.current?.scrollIntoView({ behavior: 'smooth' }) }, [thread])

  async function submit(e) {
    e.preventDefault()
    const q = question.trim()
    if (!q || busy) return
    setQuestion('')
    setBusy(true)
    const id = Date.now()
    setThread((t) => [...t, { id, question: q }])
    try {
      const data = await api.ask(q, selected)
      setThread((t) => t.map((i) => (i.id === id ? { ...i, data } : i)))
    } catch (err) {
      if (err.status === 401) setAuthed(false)
      setThread((t) => t.map((i) => (i.id === id ? { ...i, error: err.message } : i)))
    } finally {
      setBusy(false)
    }
  }

  if (!authed) return <AuthPanel onAuthed={() => setAuthed(true)} />

  return (
    <div className="max-w-6xl mx-auto p-4 md:p-6 grid md:grid-cols-[320px_1fr] gap-6 min-h-screen">
      <div className="space-y-4">
        <header className="flex items-center justify-between">
          <h1 className="font-serif text-2xl font-semibold">Ask your documents</h1>
          <button onClick={() => { api.setToken(null); setAuthed(false); setThread([]) }} className="text-sm text-muted underline">Log out</button>
        </header>
        <DocumentPanel documents={documents} selected={selected} onChanged={refresh}
          onToggle={(id) => setSelected((s) => (s.includes(id) ? s.filter((x) => x !== id) : [...s, id]))} />
      </div>

      <main className="flex flex-col min-h-[70vh]">
        <section className="flex-1 space-y-6 pb-4" aria-live="polite">
          {!thread.length && (
            <div className="text-muted pt-10 max-w-md">
              <p className="font-serif text-xl text-ink">What would you like to know?</p>
              <p className="mt-2 text-sm">
                {documents.length ? 'Ask a question in plain language. Answers cite the exact passages they use, and refuse when your documents do not say.'
                  : 'Upload a document on the left first.'}
              </p>
            </div>
          )}
          {thread.map((item) => <AnswerCard key={item.id} item={item} />)}
          <div ref={end} />
        </section>
        <form onSubmit={submit} className="sticky bottom-0 bg-paper pt-2 pb-4 flex gap-2">
          <label className="sr-only" htmlFor="q">Your question</label>
          <input id="q" value={question} onChange={(e) => setQuestion(e.target.value)} maxLength={1000}
            placeholder="Ask about your documents…" className="flex-1 border border-line rounded-lg px-4 py-3 bg-card" />
          <button disabled={busy || !question.trim()} className="bg-teal text-white rounded-lg px-5 font-medium hover:bg-teal-dark disabled:opacity-50">
            {busy ? 'Asking…' : 'Ask'}
          </button>
        </form>
      </main>
    </div>
  )
}
