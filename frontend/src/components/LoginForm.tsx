import React, { useState } from 'react'
import { login, type Session } from '../services/session'

const LoginForm: React.FC<{ onLogin: (session: Session) => void }> = ({ onLogin }) => {
  const [username, setUsername] = useState('')
  const [password, setPassword] = useState('')
  const [error, setError] = useState<string | null>(null)
  const [submitting, setSubmitting] = useState(false)

  const submit = async (e: React.FormEvent) => {
    e.preventDefault()
    setSubmitting(true)
    setError(null)
    try {
      onLogin(await login(username.trim(), password))
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Login failed.')
      setPassword('')
    } finally {
      setSubmitting(false)
    }
  }

  const field =
    'w-full px-3 py-2 rounded-lg text-sm bg-slate-900 border border-slate-600 text-slate-100 focus:outline-none focus:border-indigo-500'

  return (
    <div className="flex items-center justify-center h-full bg-slate-950 text-slate-100">
      <form onSubmit={submit} className="w-80 flex flex-col gap-3 p-6 rounded-xl border border-slate-700">
        <h1 className="text-base font-semibold">Supply Chain Copilot</h1>
        <label className="text-xs text-slate-300">
          User name
          <input
            className={field}
            value={username}
            onChange={(e) => setUsername(e.target.value)}
            autoComplete="username"
            autoFocus
          />
        </label>
        <label className="text-xs text-slate-300">
          Password
          <input
            className={field}
            type="password"
            value={password}
            onChange={(e) => setPassword(e.target.value)}
            autoComplete="current-password"
          />
        </label>
        {error && (
          <p role="alert" className="text-xs text-red-400">
            {error}
          </p>
        )}
        <button
          type="submit"
          disabled={!username.trim() || !password || submitting}
          className="px-3 py-2 rounded-lg text-sm font-medium bg-indigo-600 hover:bg-indigo-500 disabled:opacity-50"
        >
          {submitting ? 'Logging in…' : 'Log in'}
        </button>
      </form>
    </div>
  )
}

export default LoginForm
