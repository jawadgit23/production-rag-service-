// Thin API client. The JWT is kept in memory + sessionStorage (cleared on tab close).
const TOKEN_KEY = 'rag_token'
let token = sessionStorage.getItem(TOKEN_KEY)

export const getToken = () => token
export function setToken(t) {
  token = t
  if (t) sessionStorage.setItem(TOKEN_KEY, t)
  else sessionStorage.removeItem(TOKEN_KEY)
}

export class ApiError extends Error {
  constructor(status, code, message) {
    super(message)
    this.status = status
    this.code = code
  }
}

async function request(path, options = {}) {
  const headers = { ...(options.headers || {}) }
  if (token) headers.Authorization = `Bearer ${token}`
  let res
  try {
    res = await fetch(path, { ...options, headers })
  } catch {
    throw new ApiError(0, 'network', 'Cannot reach the server. Check your connection and try again.')
  }
  if (res.status === 204) return null
  const body = await res.json().catch(() => null)
  if (!res.ok) {
    if (res.status === 401) setToken(null)
    const err = body?.error
    throw new ApiError(res.status, err?.code ?? 'error', err?.message ?? `Request failed (${res.status})`)
  }
  return body
}

export const signup = (email, password) =>
  request('/api/auth/signup', { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify({ email, password }) })

export async function login(email, password) {
  const body = await request('/api/auth/login', { method: 'POST', body: new URLSearchParams({ username: email, password }) })
  setToken(body.access_token)
}

export const listDocuments = () => request('/api/documents')
export const deleteDocument = (id) => request(`/api/documents/${id}`, { method: 'DELETE' })
export function uploadDocument(file) {
  const form = new FormData()
  form.append('file', file)
  return request('/api/documents/upload', { method: 'POST', body: form })
}
export const ask = (question, documentIds) =>
  request('/api/chat/ask', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ question, document_ids: documentIds?.length ? documentIds : null }),
  })
