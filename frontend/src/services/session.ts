// Login session. The token lives in sessionStorage: it ends with the browser tab.
export interface Session {
  token: string
  username: string
  role: string
}

const KEY = 'erp-session'

export const API_BASE =
  import.meta.env.VITE_API_BASE_URL ?? `http://${window.location.hostname}:8000`

export const loadSession = (): Session | null => {
  try {
    return JSON.parse(sessionStorage.getItem(KEY) ?? 'null') as Session | null
  } catch {
    return null
  }
}

export const clearSession = (): void => sessionStorage.removeItem(KEY)

export const login = async (username: string, password: string): Promise<Session> => {
  const res = await fetch(`${API_BASE}/api/login`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ username, password }),
  })
  if (res.status === 401) throw new Error('Wrong user name or password.')
  if (res.status === 429) throw new Error('Too many failed logins. Try again later.')
  if (!res.ok) throw new Error(`Login failed (HTTP ${res.status}).`)
  const body = (await res.json()) as { access_token: string; username: string; role: string }
  const session = { token: body.access_token, username: body.username, role: body.role }
  sessionStorage.setItem(KEY, JSON.stringify(session))
  return session
}
