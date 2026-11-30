import { useState } from 'react'
import * as api from '../services/api'

export default function AuthPanel({ onAuthed }) {
  const [mode, setMode] = useState('login')
  const [email, setEmail] = useState('')
  const [password, setPassword] = useState('')
  const [error, setError] = useState('')
  const [busy, setBusy] = useState(false)

  async function submit(e) {
    e.preventDefault()
    setBusy(true)
    setError('')
    try {
      if (mode === 'signup') await api.signup(email, password)
      await api.login(email, password)
      onAuthed()
    } catch (err) {
      setError(err.message)
    } finally {
      setBusy(false)
    }
  }

  return (
    <main className="min-h-screen grid place-items-center p-6">
      <form onSubmit={submit} className="w-full max-w-sm bg-card border border-line rounded-lg p-7 space-y-5">
        <div>
          <h1 className="font-serif text-3xl font-semibold">Ask your documents</h1>
          <p className="text-muted mt-1 text-sm">Upload PDFs and Word files, then ask questions. Every answer shows the passages it came from.</p>
        </div>
        <label className="block text-sm font-medium">Email
          <input type="email" required value={email} onChange={(e) => setEmail(e.target.value)}
            className="mt-1 w-full border border-line rounded px-3 py-2 font-normal" autoComplete="email" />
        </label>
        <label className="block text-sm font-medium">Password
          <input type="password" required minLength={8} value={password} onChange={(e) => setPassword(e.target.value)}
            className="mt-1 w-full border border-line rounded px-3 py-2 font-normal"
            autoComplete={mode === 'login' ? 'current-password' : 'new-password'} />
          {mode === 'signup' && <span className="text-xs text-muted font-normal">At least 8 characters.</span>}
        </label>
        {error && <p role="alert" className="text-sm text-danger">{error}</p>}
        <button disabled={busy} className="w-full bg-teal text-white rounded py-2 font-medium hover:bg-teal-dark disabled:opacity-60">
          {busy ? 'Please wait…' : mode === 'login' ? 'Log in' : 'Create account'}
        </button>
        <button type="button" onClick={() => setMode(mode === 'login' ? 'signup' : 'login')} className="text-sm text-teal underline">
          {mode === 'login' ? 'New here? Create an account' : 'Have an account? Log in'}
        </button>
      </form>
    </main>
  )
}
