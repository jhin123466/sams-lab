import type { CoreBenchmark, DesignBrief, ModelOption, MoleculeItem, SynthItem } from './types'

export async function copyTextSafe(text: string): Promise<boolean> {
  try {
    if (navigator.clipboard && window.isSecureContext) {
      await navigator.clipboard.writeText(text)
      return true
    }
  } catch {
    // fallback below for HTTP LAN access (non-secure context)
  }
  try {
    const ta = document.createElement('textarea')
    ta.value = text
    ta.style.position = 'fixed'
    ta.style.left = '-9999px'
    document.body.appendChild(ta)
    ta.focus()
    ta.select()
    const ok = document.execCommand('copy')
    ta.remove()
    return ok
  } catch {
    return false
  }
}

export async function fetchModels(): Promise<ModelOption[]> {
  const res = await fetch('/api/models')
  if (!res.ok) return []
  const data = await res.json()
  return data.models || []
}

export async function fetchCoreBenchmarks(): Promise<CoreBenchmark[]> {
  const res = await fetch('/tools/list_core_benchmarks')
  if (!res.ok) return []
  const data = await res.json()
  return data.cores || []
}

export async function discoverModels(params: {
  provider: 'openai' | 'ollama'
  baseUrl: string
  apiKey: string
}): Promise<{ ok: boolean; models: string[]; latency_ms?: number; error?: string }> {
  const headers: Record<string, string> = { 'Content-Type': 'application/json' }
  if (params.apiKey.trim()) headers['X-API-Key'] = params.apiKey.trim()
  const res = await fetch('/api/models/discover', {
    method: 'POST',
    headers,
    body: JSON.stringify({ provider: params.provider, base_url: params.baseUrl }),
  })
  if (!res.ok) return { ok: false, models: [], error: `HTTP ${res.status}` }
  return res.json()
}

export interface Mol3DResponse {
  smiles: string
  title: string
  sdf?: string
  n_atoms?: number
  geom_source?: string
  cached?: boolean
  error?: string
}

export async function fetchMol3D(smiles: string, title?: string): Promise<Mol3DResponse> {
  const res = await fetch('/tools/mol_3d', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ smiles, title }),
  })
  if (!res.ok) return { smiles, title: title || '', error: `HTTP ${res.status}` }
  return res.json()
}

export async function downloadShortlistExport(items: MoleculeItem[], fmt: 'csv' | 'sdf'): Promise<void> {
  const res = await fetch('/tools/export_shortlist', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ items, fmt }),
  })
  if (!res.ok) throw new Error(`导出失败（HTTP ${res.status}）`)
  const blob = await res.blob()
  const url = URL.createObjectURL(blob)
  const a = document.createElement('a')
  a.href = url
  a.download = fmt === 'csv' ? 'sams_shortlist.csv' : 'sams_shortlist_3d.sdf'
  document.body.appendChild(a)
  a.click()
  a.remove()
  URL.revokeObjectURL(url)
}

export async function updateSessionShortlist(
  sessionId: string,
  payload: { pin_smiles?: string[]; unpin_smiles?: string[]; reject_smiles?: string[]; reject_motifs?: string[] },
): Promise<{ shortlist: MoleculeItem[]; rejected_motifs: string[] }> {
  const res = await fetch('/tools/update_shortlist', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ session_id: sessionId, ...payload }),
  })
  if (!res.ok) throw new Error(`HTTP ${res.status}`)
  return res.json()
}

export interface StreamHandlers {
  onReasoning: (delta: string) => void
  onContent: (delta: string) => void
  onToolStart: (name: string, args: Record<string, unknown>) => void
  onToolProgress?: (name: string, message: string) => void
  onToolResult: (name: string, data: Record<string, unknown>) => void
  onDone: (sessionId: string | null) => void
  onError: (msg: string) => void
}

export async function streamChat(
  params: {
    messages: { role: 'user' | 'assistant'; content: string }[]
    model: string
    provider: string
    baseUrl: string
    apiKey: string
    temperature?: number
    brief: DesignBrief
    sessionId: string | null
  },
  handlers: StreamHandlers,
  signal?: AbortSignal,
): Promise<void> {
  const headers: Record<string, string> = { 'Content-Type': 'application/json' }
  if (params.apiKey.trim()) {
    headers['X-API-Key'] = params.apiKey.trim()
  }

  const res = await fetch('/api/chat/stream', {
    method: 'POST',
    headers,
    signal,
    body: JSON.stringify({
      messages: params.messages,
      model: params.model,
      provider: params.provider,
      base_url: params.baseUrl,
      temperature: params.temperature ?? 0.25,
      brief: params.brief,
      session_id: params.sessionId,
    }),
  })

  if (!res.ok || !res.body) {
    handlers.onError(`服务连接失败（HTTP ${res.status}）`)
    return
  }

  const reader = res.body.getReader()
  const decoder = new TextDecoder('utf-8')
  let buf = ''

  const processBlock = (part: string) => {
    const lines = part.split(/\r?\n/)
    for (const rawLine of lines) {
      const line = rawLine.trim()
      if (!line.startsWith('data:')) continue
      const raw = line.slice(5).trim()
      if (!raw) continue
      try {
        const ev = JSON.parse(raw)
        if (ev.type === 'reasoning') handlers.onReasoning(ev.delta || '')
        else if (ev.type === 'content') handlers.onContent(ev.delta || '')
        else if (ev.type === 'tool_start') handlers.onToolStart(ev.name, ev.args || {})
        else if (ev.type === 'tool_progress') handlers.onToolProgress?.(ev.name, ev.message || '')
        else if (ev.type === 'tool_result') handlers.onToolResult(ev.name, ev.data || {})
        else if (ev.type === 'done') handlers.onDone(ev.session_id || null)
        else if (ev.type === 'error') handlers.onError(ev.message || '未知错误')
      } catch {
        // ignore partial json
      }
    }
  }

  while (true) {
    const { done, value } = await reader.read()
    if (done) {
      buf += decoder.decode()
      if (buf.trim()) processBlock(buf)
      break
    }
    buf += decoder.decode(value, { stream: true })
    const parts = buf.split(/\r?\n\r?\n/)
    buf = parts.pop() || ''
    for (const part of parts) {
      processBlock(part)
    }
  }
}
