import React, { useEffect, useRef, useState } from 'react'
import ReactMarkdown from 'react-markdown'
import rehypeKatex from 'rehype-katex'
import remarkGfm from 'remark-gfm'
import remarkMath from 'remark-math'
import 'katex/dist/katex.min.css'
import {
  Atom,
  BookOpen,
  Brain,
  ChevronDown,
  ChevronRight,
  Compass,
  FlaskConical,
  History,
  Layers,
  Loader2,
  Plus,
  Send,
  SlidersHorizontal,
  Sparkles,
  Square,
  Star,
  Zap,
} from 'lucide-react'
import {
  fetchCoreBenchmarks,
  fetchModels,
  streamChat,
  updateSessionShortlist,
} from './api'
import { CorePickerGrid } from './components/CorePickerGrid'
import { DevicePhysicsCard } from './components/DevicePhysicsCard'
import { GlassDrawer, type DrawerTab } from './components/GlassDrawer'
import { MechanismCard } from './components/MechanismCard'
import { Mol3DModal } from './components/Mol3DModal'
import { MoleculeCard } from './components/MoleculeCard'
import { RetroCard } from './components/RetroCard'
import type {
  ChatMessage,
  ConversationThread,
  CoreBenchmark,
  DesignBrief,
  DeviceCalibrationSummary,
  DevicePVItem,
  MechanismMatch,
  ModelProfile,
  MoleculeItem,
  SubstitutionMode,
  SynthItem,
  ToolEvent,
} from './types'

const DEFAULT_BRIEF: DesignBrief = {
  perovskite_vbm: -5.65,
  dipole_min: 2.0,
  dipole_max: 4.0,
  logp_min: 2.0,
  logp_max: 4.5,
  anchor: 'phosphonic',
  sa_max: 2.5,
}

const TOOL_LABELS: Record<string, string> = {
  list_core_benchmarks: '加载主要骨架真 DFT 基准性质表',
  quick_design: '检索 269 文献库与 821 真 DFT 库',
  explore_sams: '执行多核批量探索与物理打分',
  stepwise_design: '按选定母核生成并计算候选分子',
  score_smiles: '计算指定 SMILES 物理指标',
  check_synthesizability: '显式图拓扑与合成可行性审查',
  search_ref_kb: '查询 269 只读文献库',
  search_mechanism_kb: '检索 440 篇文献机理知识库',
  run_fast_dft: '运行本机 PySCF 快速真 DFT 单点',
  predict_device_pv: '分子 → 器件多尺度物理评估 (1D-PDD)',
}

const TOOL_ROLES: Record<string, { label: string; cls: string }> = {
  list_core_benchmarks: { label: '真 DFT 基准', cls: 'bg-[#E6F7F5] text-[#0F766E] border-[#99F6E4]' },
  quick_design: { label: '真 DFT 优先库', cls: 'bg-[#E6F7F5] text-[#0F766E] border-[#99F6E4]' },
  explore_sams: { label: '专用图模型 · TM+MACE', cls: 'bg-[#EFF6FF] text-[#1D4ED8] border-[#BFDBFE]' },
  stepwise_design: { label: '专用图模型 · TM+MACE', cls: 'bg-[#EFF6FF] text-[#1D4ED8] border-[#BFDBFE]' },
  score_smiles: { label: '专用图模型 · TM+MACE', cls: 'bg-[#EFF6FF] text-[#1D4ED8] border-[#BFDBFE]' },
  check_synthesizability: { label: '物理约束 + 逆合成', cls: 'bg-[#FEF3C7] text-[#B45309] border-[#FDE68A]' },
  search_ref_kb: { label: '只读文献参考', cls: 'bg-slate-100 text-slate-600 border-slate-200' },
  search_mechanism_kb: { label: '文献机理库 · 440篇', cls: 'bg-[#F5F3FF] text-[#6D28D9] border-[#DDD6FE]' },
  run_fast_dft: { label: '第一性原理 · PySCF', cls: 'bg-[#ECFDF5] text-[#047857] border-[#A7F3D0]' },
  predict_device_pv: { label: '器件物理 · 1D-PDD', cls: 'bg-[#EFF6FF] text-[#0B57D0] border-[#BFDBFE]' },
}

const summarizeToolsForHistory = (tools?: ToolEvent[]): string => {
  if (!tools || tools.length === 0) return ''
  const lines: string[] = []
  for (const t of tools) {
    if (t.status !== 'done' || !t.data) continue
    const d = t.data as Record<string, unknown>
    const lists: [string, unknown[]][] = []
    if (Array.isArray(d.top_molecules)) lists.push([t.name, d.top_molecules])
    if (Array.isArray(d.literature_matches)) lists.push(['269文献', d.literature_matches])
    if (Array.isArray(d.dft_library_matches)) lists.push(['821DFT库', d.dft_library_matches])
    if (Array.isArray(d.scored)) lists.push(['score_smiles', d.scored])
    if (Array.isArray(d.items) && (t.name === 'run_fast_dft' || t.name === 'predict_device_pv')) {
      lists.push([t.name, d.items])
    }
    if (Array.isArray(d.matches) && t.name === 'search_ref_kb') {
      lists.push(['search_ref_kb', d.matches])
    }
    for (const [tag, arr] of lists) {
      for (const raw of arr.slice(0, 6)) {
        if (!raw || typeof raw !== 'object') continue
        const it = raw as Record<string, unknown>
        if (it.error || typeof it.smiles !== 'string' || !it.smiles) continue
        const nm = it.name || it.core || it.backbone || 'SAM'
        const rk = it.rank ? `#${it.rank} ` : ''
        const homo = typeof it.HOMO_eV === 'number' ? ` HOMO=${it.HOMO_eV.toFixed(3)}` : ''
        const lumo = typeof it.LUMO_eV === 'number' ? ` LUMO=${it.LUMO_eV.toFixed(3)}` : ''
        const dip = typeof it.dipole_D === 'number' ? ` dip=${it.dipole_D.toFixed(2)}D` : ''
        lines.push(`- [${tag}] ${rk}${String(nm)}${homo}${lumo}${dip} SMILES=${it.smiles}`)
      }
    }
  }
  if (!lines.length) return ''
  return `\n\n[工具返回分子记忆（供后续轮直接引用 SMILES，不必向用户复述）：\n${lines.slice(0, 12).join('\n')}]`
}

const stripBulkyTools = (msgs: ChatMessage[]): ChatMessage[] =>
  msgs.slice(-40).map((m) =>
    m.tools
      ? {
          ...m,
          tools: m.tools.map((t) => {
            if (!t.data || !Array.isArray((t.data as { items?: unknown[] }).items)) return t
            const d = { ...t.data }
            d.items = (t.data.items as Record<string, unknown>[]).map((it) => {
              if (!it || typeof it !== 'object' || !('topology_graph' in it)) return it
              const { topology_graph: _drop, ...rest } = it
              return rest
            })
            return { ...t, data: d }
          }),
        }
      : m,
  )

const normalizeMathDelimiters = (md: string): string => {
  if (!md) return ''
  // Protect fenced code blocks and inline code spans before converting \[...\] and \(...\) to $$...$$ and $...$
  const parts = md.split(/(```[\s\S]*?```|`[^`\n]+`)/g)
  return parts
    .map((seg, i) => {
      if (i % 2 === 1) return seg
      return seg
        .replace(/\\\[([\s\S]*?)\\\]/g, (_m, body) => `\n$$\n${String(body).trim()}\n$$\n`)
        .replace(/\\\((.+?)\\\)/g, (_m, body) => `$${String(body).trim()}$`)
    })
    .join('')
}

const ReasoningBlock: React.FC<{ text: string; streaming: boolean }> = ({ text, streaming }) => {
  const [open, setOpen] = useState(streaming)
  useEffect(() => {
    if (streaming) setOpen(true)
  }, [streaming])

  if (!text.trim()) return null
  return (
    <div className="mb-2.5 rounded-xl border border-[#E4E9F0] bg-[#F7F9FB]/90 overflow-hidden">
      <button
        onClick={() => setOpen((v) => !v)}
        className="w-full px-3 py-1.5 flex items-center gap-2 text-[11px] font-medium text-slate-500 hover:text-slate-800 cursor-pointer"
      >
        <Brain className="w-3.5 h-3.5 text-[#0B57D0]" />
        <span>{streaming ? '正在推理思考…' : '已折叠推理过程'}</span>
        <span className="ml-auto">
          {open ? <ChevronDown className="w-3.5 h-3.5" /> : <ChevronRight className="w-3.5 h-3.5" />}
        </span>
      </button>
      {open && (
        <div className="px-3 pb-2.5 pt-1 text-[12px] text-slate-500 leading-relaxed whitespace-pre-wrap border-t border-slate-200/70 font-mono max-h-56 overflow-y-auto">
          {text}
        </div>
      )}
    </div>
  )
}

export default function App() {
  const [brief, setBrief] = useState<DesignBrief>(() => {
    try {
      const saved = localStorage.getItem('sams_brief_v2')
      return saved ? { ...DEFAULT_BRIEF, ...JSON.parse(saved) } : DEFAULT_BRIEF
    } catch {
      return DEFAULT_BRIEF
    }
  })
  const [sessionOnlyKeys, setSessionOnlyKeys] = useState<boolean>(
    () => localStorage.getItem('sams_session_only_keys_v1') === '1',
  )
  const [profiles, setProfiles] = useState<ModelProfile[]>(() => {
    try {
      const saved = localStorage.getItem('sams_model_profiles_v1')
      const sessKeysRaw = sessionStorage.getItem('sams_session_keys_v1')
      const sessKeys: Record<string, string> = sessKeysRaw ? JSON.parse(sessKeysRaw) : {}
      if (saved) {
        const parsed = JSON.parse(saved)
        if (Array.isArray(parsed) && parsed.length > 0) {
          return parsed.map((p: ModelProfile) => ({
            ...p,
            api_key: p.api_key || sessKeys[p.id] || '',
          }))
        }
      }
    } catch {
      // ignore
    }
    return [
      {
        id: 'deepseek-chat',
        label: 'DeepSeek Chat（官方 OpenAI 兼容）',
        model: 'deepseek-chat',
        provider: 'openai',
        base_url: 'https://api.deepseek.com/v1',
        api_key: '',
        temperature: 0.25,
        builtin: true,
      },
    ]
  })
  const [activeProfileId, setActiveProfileId] = useState<string>(
    () => localStorage.getItem('sams_active_profile_v1') || 'deepseek-chat',
  )

  const [threads, setThreads] = useState<ConversationThread[]>(() => {
    try {
      const s = localStorage.getItem('sams_threads_v1')
      return s ? JSON.parse(s) : []
    } catch {
      return []
    }
  })
  const [activeThreadId, setActiveThreadId] = useState<string>(
    () => localStorage.getItem('sams_active_thread_v1') || `th_${Date.now().toString(36)}`,
  )
  const [cores, setCores] = useState<CoreBenchmark[]>([])
  const [shortlist, setShortlist] = useState<MoleculeItem[]>(() => {
    try {
      const s = localStorage.getItem('sams_shortlist_v1')
      return s ? JSON.parse(s) : []
    } catch {
      return []
    }
  })
  const [sessionId, setSessionId] = useState<string | null>(() => localStorage.getItem('sams_session_id_v1'))
  const [messages, setMessages] = useState<ChatMessage[]>(() => {
    try {
      const s = localStorage.getItem('sams_messages_v1')
      return s ? JSON.parse(s) : []
    } catch {
      return []
    }
  })
  const [input, setInput] = useState('')
  const [isStreaming, setIsStreaming] = useState(false)

  const [drawerOpen, setDrawerOpen] = useState(false)
  const [drawerTab, setDrawerTab] = useState<DrawerTab>('cores')
  const [mol3dTarget, setMol3dTarget] = useState<MoleculeItem | null>(null)

  const abortRef = useRef<AbortController | null>(null)
  const bottomRef = useRef<HTMLDivElement | null>(null)
  const inputRef = useRef<HTMLTextAreaElement | null>(null)

  const scrollToLatestTurn = () => {
    requestAnimationFrame(() => {
      bottomRef.current?.scrollIntoView({ behavior: 'smooth' })
    })
  }

  useEffect(() => {
    fetchModels().then((ms) => {
      if (!ms.length) return
      setProfiles((prev) => {
        const byId = new Map(prev.map((p) => [p.id, p]))
        const merged: ModelProfile[] = ms.map((m) => {
          const old = byId.get(m.id)
          if (old) {
            const sameHost = (() => {
              try {
                return new URL(old.base_url).hostname === new URL(m.base_url).hostname
              } catch {
                return old.base_url === m.base_url
              }
            })()
            return { ...old, configured: sameHost ? m.configured : false, builtin: true }
          }
          return {
            id: m.id,
            label: m.label,
            model: m.id,
            provider: m.provider === 'ollama' ? 'ollama' : 'openai',
            base_url: m.base_url,
            api_key: '',
            temperature: 0.25,
            builtin: true,
            configured: m.configured,
          }
        })
        for (const p of prev) {
          if (!p.builtin) merged.push(p)
        }
        return merged
      })
    })
    fetchCoreBenchmarks().then(setCores)
  }, [])

  useEffect(() => {
    localStorage.setItem('sams_brief_v2', JSON.stringify(brief))
  }, [brief])

  useEffect(() => {
    localStorage.setItem('sams_session_only_keys_v1', sessionOnlyKeys ? '1' : '0')
    const keyMap: Record<string, string> = {}
    for (const p of profiles) {
      if (p.api_key) keyMap[p.id] = p.api_key
    }
    if (sessionOnlyKeys) {
      sessionStorage.setItem('sams_session_keys_v1', JSON.stringify(keyMap))
      localStorage.setItem(
        'sams_model_profiles_v1',
        JSON.stringify(profiles.map((p) => ({ ...p, api_key: '' }))),
      )
    } else {
      sessionStorage.removeItem('sams_session_keys_v1')
      localStorage.setItem('sams_model_profiles_v1', JSON.stringify(profiles))
    }
  }, [profiles, sessionOnlyKeys])

  useEffect(() => {
    localStorage.setItem('sams_active_profile_v1', activeProfileId)
  }, [activeProfileId])

  useEffect(() => {
    localStorage.setItem('sams_shortlist_v1', JSON.stringify(shortlist))
  }, [shortlist])

  useEffect(() => {
    if (sessionId) localStorage.setItem('sams_session_id_v1', sessionId)
    else localStorage.removeItem('sams_session_id_v1')
  }, [sessionId])

  const persistThreadNow = (
    curMessages: ChatMessage[],
    curShortlist: MoleculeItem[],
    curSessionId: string | null,
    curThreadId: string,
  ) => {
    try {
      const slim = stripBulkyTools(curMessages)
      localStorage.setItem('sams_messages_v1', JSON.stringify(slim))
      localStorage.setItem('sams_active_thread_v1', curThreadId)
      if (slim.length > 0) {
        const firstUser = slim.find((m) => m.role === 'user')?.content || '新设计对话'
        const title = firstUser.replace(/[`#*_]/g, '').trim().slice(0, 34)
        setThreads((prev) => {
          const rest = prev.filter((t) => t.id !== curThreadId)
          const cur: ConversationThread = {
            id: curThreadId,
            title,
            updatedAt: Date.now(),
            messages: slim,
            sessionId: curSessionId,
            shortlist: curShortlist,
          }
          const next = [cur, ...rest].slice(0, 20)
          try {
            localStorage.setItem('sams_threads_v1', JSON.stringify(next))
          } catch {
            // ignore quota
          }
          return next
        })
      }
    } catch {
      // ignore quota
    }
  }

  useEffect(() => {
    // 流式输出过程中跳过同步序列化，结束后防抖落盘以消除卡顿与配额抖动
    if (isStreaming) return
    const timer = window.setTimeout(() => {
      persistThreadNow(messages, shortlist, sessionId, activeThreadId)
    }, 500)
    return () => window.clearTimeout(timer)
  }, [messages, shortlist, sessionId, activeThreadId, isStreaming])

  const activeProfile = profiles.find((p) => p.id === activeProfileId) || profiles[0]

  const handleUpdateProfile = (updated: ModelProfile) => {
    setProfiles((prev) => prev.map((p) => (p.id === updated.id ? updated : p)))
  }

  const handleAddProfile = (np: ModelProfile) => {
    setProfiles((prev) => [...prev, np])
    setActiveProfileId(np.id)
  }

  const handleDeleteProfile = (id: string) => {
    setProfiles((prev) => {
      const next = prev.filter((p) => p.id !== id)
      if (activeProfileId === id && next.length > 0) setActiveProfileId(next[0].id)
      return next
    })
  }

  const pinnedSet = new Set(shortlist.map((s) => s.smiles))

  const handleTogglePin = async (item: MoleculeItem) => {
    const exists = pinnedSet.has(item.smiles)
    const next = exists
      ? shortlist.filter((x) => x.smiles !== item.smiles)
      : [...shortlist, item]
    setShortlist(next)
    if (sessionId) {
      try {
        await updateSessionShortlist(
          sessionId,
          exists ? { unpin_smiles: [item.smiles] } : { pin_smiles: [item.smiles] },
        )
      } catch {
        // local shortlist still preserved
      }
    }
  }

  const handleRemoveShortlist = async (smiles: string) => {
    setShortlist((prev) => prev.filter((x) => x.smiles !== smiles))
    if (sessionId) {
      try {
        await updateSessionShortlist(sessionId, { unpin_smiles: [smiles] })
      } catch {
        // ignore
      }
    }
  }

  const sendMessage = async (textOverride?: string) => {
    const text = (textOverride ?? input).trim()
    if (!text || isStreaming) return

    const userMsg: ChatMessage = {
      id: `u_${Date.now()}`,
      role: 'user',
      content: text,
      createdAt: Date.now(),
    }
    const assistantId = `a_${Date.now() + 1}`
    const assistantMsg: ChatMessage = {
      id: assistantId,
      role: 'assistant',
      content: '',
      reasoning: '',
      tools: [],
      createdAt: Date.now() + 1,
    }

    const historyPayload = [...messages, userMsg].map((m) => ({
      role: m.role,
      content: m.role === 'assistant' ? `${m.content}${summarizeToolsForHistory(m.tools)}` : m.content,
    }))
    setMessages((prev) => [...prev, userMsg, assistantMsg])
    if (!textOverride) setInput('')
    setIsStreaming(true)
    scrollToLatestTurn()

    const ctrl = new AbortController()
    abortRef.current = ctrl

    const updateAssistant = (fn: (m: ChatMessage) => ChatMessage) => {
      setMessages((prev) => prev.map((m) => (m.id === assistantId ? fn(m) : m)))
    }

    try {
      await streamChat(
        {
          messages: historyPayload,
          model: activeProfile?.model || 'deepseek-chat',
          provider: activeProfile?.provider || 'openai',
          baseUrl: activeProfile?.base_url || '',
          apiKey: activeProfile?.api_key || '',
          temperature: activeProfile?.temperature ?? 0.25,
          brief,
          sessionId,
        },
        {
          onReasoning: (delta) => {
            updateAssistant((m) => ({ ...m, reasoning: (m.reasoning || '') + delta }))
          },
          onContent: (delta) => {
            updateAssistant((m) => ({ ...m, content: m.content + delta }))
          },
          onToolStart: (name, args) => {
            const ev: ToolEvent = {
              id: `t_${Date.now()}_${Math.random().toString(36).slice(2, 6)}`,
              name,
              args,
              status: 'running',
            }
            updateAssistant((m) => ({ ...m, tools: [...(m.tools || []), ev] }))
          },
          onToolProgress: (name, message) => {
            updateAssistant((m) => {
              const tools = [...(m.tools || [])]
              const idx = [...tools].reverse().findIndex((t) => t.name === name && t.status === 'running')
              if (idx !== -1) {
                const realIdx = tools.length - 1 - idx
                tools[realIdx] = { ...tools[realIdx], progress: message }
              }
              return { ...m, tools }
            })
          },
          onToolResult: (name, data) => {
            if (typeof data.session_id === 'string' && data.session_id) {
              setSessionId(data.session_id)
            }
            if (Array.isArray(data.shortlist) && data.shortlist.length > 0) {
              const incoming = data.shortlist as MoleculeItem[]
              setShortlist((prev) => {
                const bySmi = new Map(prev.map((x) => [x.smiles, x]))
                for (const it of incoming) {
                  if (it?.smiles) bySmi.set(it.smiles, { ...(bySmi.get(it.smiles) || {}), ...it })
                }
                return Array.from(bySmi.values())
              })
            }
            if (name === 'list_core_benchmarks' && Array.isArray(data.cores)) {
              setCores(data.cores as CoreBenchmark[])
            }
            updateAssistant((m) => {
              const tools = [...(m.tools || [])]
              const idx = [...tools].reverse().findIndex((t) => t.name === name && t.status === 'running')
              if (idx !== -1) {
                const realIdx = tools.length - 1 - idx
                tools[realIdx] = {
                  ...tools[realIdx],
                  status: data.error ? 'error' : 'done',
                  data,
                }
              }
              return { ...m, tools }
            })
          },
          onDone: (sid) => {
            if (sid) setSessionId(sid)
          },
          onError: (errMsg) => {
            updateAssistant((m) => ({
              ...m,
              content: m.content
                ? `${m.content}\n\n> ⚠️ ${errMsg}`
                : `> ⚠️ ${errMsg}`,
            }))
          },
        },
        ctrl.signal,
      )
    } catch (err) {
      if ((err as Error).name !== 'AbortError') {
        updateAssistant((m) => ({ ...m, content: `${m.content}\n\n> ⚠️ 请求中断：${(err as Error).message}` }))
      }
    } finally {
      updateAssistant((m) => {
        if (!m.tools || !m.tools.some((t) => t.status === 'running')) return m
        return {
          ...m,
          tools: m.tools.map((t) =>
            t.status === 'running' ? { ...t, status: 'error', data: { error: '请求已中止' } } : t,
          ),
        }
      })
      setIsStreaming(false)
      abortRef.current = null
    }
  }

  const handleStop = () => {
    abortRef.current?.abort()
    setIsStreaming(false)
  }

  const handleLaunchCore = (core: string, chainCarbons: number, mode: SubstitutionMode) => {
    setDrawerOpen(false)
    const modeCn = mode === 'symmetric' ? '对称双取代' : mode === 'mono' ? '单取代' : '非对称双取代'
    const anchorCn =
      brief.anchor === 'carboxylic' ? '羧酸' : brief.anchor === 'any' ? '膦酸或羧酸' : '膦酸'
    sendMessage(
      `步进协同设计：选定母核 \`${core}\`，烷基链长 ${chainCarbons}C，${anchorCn}锚定，取代模式 ${mode}（${modeCn}），请基于当前 DesignBrief（VBM ${brief.perovskite_vbm} eV）生成 10 个候选并展示最优 4 个。`,
    )
  }

  const handleCheckRetroDirect = (smilesList: string[]) => {
    setDrawerOpen(false)
    const picked = smilesList.slice(0, 4)
    if (picked.length === 0) return
    const smiTxt = picked.map((s) => `\`${s}\``).join('、')
    sendMessage(
      `请对 ${smiTxt} 调用 check_synthesizability，结合 SA、结构风险标与结构化断键摘要给出简洁的合成可行性分级和 2–4 步关键偶联路线推断。`,
    )
  }

  const handleNewChat = () => {
    abortRef.current?.abort()
    setIsStreaming(false)
    if (messages.length > 0) {
      persistThreadNow(messages, shortlist, sessionId, activeThreadId)
    }
    setActiveThreadId(`th_${Date.now().toString(36)}`)
    setMessages([])
    setSessionId(null)
    setShortlist([])
    setDrawerOpen(false)
  }

  const handleSelectThread = (id: string) => {
    const th = threads.find((t) => t.id === id)
    if (!th) return
    abortRef.current?.abort()
    setIsStreaming(false)
    if (id !== activeThreadId && messages.length > 0) {
      persistThreadNow(messages, shortlist, sessionId, activeThreadId)
    }
    setActiveThreadId(th.id)
    setMessages(th.messages || [])
    setSessionId(th.sessionId || null)
    setShortlist(th.shortlist || [])
    setDrawerOpen(false)
  }

  const handleDeleteThread = (id: string) => {
    setThreads((prev) => {
      const next = prev.filter((t) => t.id !== id)
      try {
        localStorage.setItem('sams_threads_v1', JSON.stringify(next))
      } catch {
        // ignore
      }
      return next
    })
    if (id === activeThreadId) {
      setActiveThreadId(`th_${Date.now().toString(36)}`)
      setMessages([])
      setSessionId(null)
      setShortlist([])
    }
  }

  const handleRefineMolecule = (item: MoleculeItem) => {
    const homoStr = item.HOMO_eV != null && Number.isFinite(item.HOMO_eV) ? `HOMO ${item.HOMO_eV.toFixed(2)} eV` : ''
    const dipStr = item.dipole_D != null && Number.isFinite(item.dipole_D) ? `偶极 ${item.dipole_D.toFixed(2)} D` : ''
    const meta = [item.core, homoStr, dipStr].filter(Boolean).join('，')
    setInput(`基于候选分子 \`${item.smiles}\`（${meta}）：请帮我微调取代基或位点以 `)
    setDrawerOpen(false)
    requestAnimationFrame(() => {
      inputRef.current?.focus()
    })
  }

  const handleRunFastDft = (item: MoleculeItem) => {
    const label = item.name ? `${item.name}（${item.core}）` : item.core
    sendMessage(
      `请调用 run_fast_dft（mode=fast，即 RI-B3LYP/def2-SVP）对 ${label}（SMILES: \`${item.smiles}\`）做本机快速真 DFT 验真，并与原代理预测值对比。`,
    )
  }

  const handlePredictDevice = (item: MoleculeItem) => {
    const label = item.name ? `${item.name}（${item.core}）` : item.core
    const hlNote =
      item.HOMO_eV != null && Number.isFinite(item.HOMO_eV) && item.LUMO_eV != null && Number.isFinite(item.LUMO_eV)
        ? `（使用最新实算 HOMO=${item.HOMO_eV.toFixed(3)} eV、LUMO=${item.LUMO_eV.toFixed(3)} eV）`
        : ''
    sendMessage(
      `请调用 predict_device_pv（1D-PDD 偏微分方程）评估 ${label}（SMILES: \`${item.smiles}\`）${hlNote}在当前钙钛矿 VBM=${brief.perovskite_vbm} eV 下的 Voc/Jsc/FF/PCE、空穴势垒 Φ_b 与界面诊断徽章。`,
    )
  }

  const renderToolArtifact = (t: ToolEvent) => {
    if (!t.data) return null
    const d = t.data

    if (t.name === 'list_core_benchmarks' && Array.isArray(d.cores)) {
      return (
        <div className="my-2.5 rounded-2xl bg-white border border-[#E4E9F0] p-3.5 shadow-[0_1px_2px_rgba(15,23,42,0.04)]">
          <div className="text-xs font-semibold text-slate-800 mb-2.5 flex items-center justify-between">
            <span>主要骨架基准参考（共 {cores.length || 19} 个 · 点击直接生成）</span>
            <span className="font-mono text-[11px] text-slate-400">B3LYP/def2-SVP</span>
          </div>
          <CorePickerGrid cores={d.cores as CoreBenchmark[]} onLaunchCore={handleLaunchCore} />
        </div>
      )
    }

    if (t.name === 'quick_design') {
      const lit = (d.literature_matches as MoleculeItem[]) || []
      const dft = (d.dft_library_matches as MoleculeItem[]) || []
      return (
        <div className="my-2.5 space-y-3">
          {lit.length > 0 && (
            <div className="space-y-2">
              <div className="text-[11px] font-semibold text-slate-500 uppercase tracking-wider">
                269 只读文献库匹配（统一自算口径 · 原文献杂口径 HOMO 已隐藏）
              </div>
              <div className="grid grid-cols-1 md:grid-cols-2 gap-3">
                {lit.map((item) => (
                  <MoleculeCard
                    key={item.smiles}
                    item={item}
                    vbm={brief.perovskite_vbm}
                    isPinned={pinnedSet.has(item.smiles)}
                    onTogglePin={handleTogglePin}
                    onCheckRetro={(s) => handleCheckRetroDirect([s])}
                    onRefine={handleRefineMolecule}
                    onRunFastDft={handleRunFastDft} onPredictDevice={handlePredictDevice}
                    onView3D={setMol3dTarget}
                  />
                ))}
              </div>
            </div>
          )}
          {dft.length > 0 && (
            <div className="space-y-2">
              <div className="text-[11px] font-semibold text-slate-500 uppercase tracking-wider">
                821 B3LYP/def2-SVP DFT 库匹配
              </div>
              <div className="grid grid-cols-1 md:grid-cols-2 gap-3">
                {dft.map((item) => (
                  <MoleculeCard
                    key={item.smiles}
                    item={item}
                    vbm={brief.perovskite_vbm}
                    isPinned={pinnedSet.has(item.smiles)}
                    onTogglePin={handleTogglePin}
                    onCheckRetro={(s) => handleCheckRetroDirect([s])}
                    onRefine={handleRefineMolecule}
                    onRunFastDft={handleRunFastDft} onPredictDevice={handlePredictDevice}
                    onView3D={setMol3dTarget}
                  />
                ))}
              </div>
            </div>
          )}
        </div>
      )
    }

    if ((t.name === 'stepwise_design' || t.name === 'explore_sams') && Array.isArray(d.top_molecules)) {
      const mols = d.top_molecules as MoleculeItem[]
      const funnel = (d.funnel_summary || null) as {
        total_pool?: number
        selected_cores?: string[]
        skipped_count?: number
        scored_3d_limit?: number
      } | null
      return (
        <div className="my-2.5 space-y-2">
          {t.name === 'explore_sams' && funnel && Array.isArray(funnel.selected_cores) && (
            <div className="rounded-lg bg-[#F7F9FB] border border-[#E4E9F0] px-3 py-1.5 text-[11px] font-mono text-slate-600 flex flex-wrap items-center gap-x-2 gap-y-1">
              <span className="text-[#0B57D0] font-semibold">三段漏斗</span>
              <span>
                {funnel.total_pool || 19} 核 → VBM 预选 {funnel.selected_cores.length} 核（{funnel.selected_cores.join(', ')}）
              </span>
              {funnel.scored_3d_limit && <span>→ 2D 预筛 → {funnel.scored_3d_limit} 个 3D 精算</span>}
            </div>
          )}
          {t.name === 'stepwise_design' && Boolean(d.round) && (
            <div className="flex items-center justify-between text-[11px] text-slate-500 font-mono">
              <span>
                步进第 {String(d.round)} 轮 · 评估 {String(d.evaluated_count || mols.length)} 个新候选
              </span>
              {typeof d.session_id === 'string' && <span>会话 {d.session_id}</span>}
            </div>
          )}
          <div className="grid grid-cols-1 md:grid-cols-2 gap-3">
            {mols.map((item) => (
              <MoleculeCard
                key={item.smiles}
                item={item}
                vbm={brief.perovskite_vbm}
                isPinned={pinnedSet.has(item.smiles)}
                onTogglePin={handleTogglePin}
                onCheckRetro={(s) => handleCheckRetroDirect([s])}
                onRefine={handleRefineMolecule}
                onRunFastDft={handleRunFastDft} onPredictDevice={handlePredictDevice}
                onView3D={setMol3dTarget}
              />
            ))}
          </div>
        </div>
      )
    }

    if (t.name === 'score_smiles' && Array.isArray(d.scored)) {
      const raw = d.scored as (MoleculeItem & { error?: string })[]
      const mols = raw.filter((x) => !x.error)
      const errs = raw.filter((x) => x.error)
      return (
        <div className="my-2.5 space-y-2">
          {errs.length > 0 && (
            <div className="rounded-xl bg-[#FFE4E6]/70 border border-[#FECDD3] px-3 py-2 text-xs text-[#BE123C] space-y-0.5">
              {errs.map((e, i) => (
                <div key={i} className="font-mono">
                  计算失败（{e.smiles?.slice(0, 32) || `#${i + 1}`}）：{e.error}
                </div>
              ))}
            </div>
          )}
          {mols.length > 0 && (
            <div className="grid grid-cols-1 md:grid-cols-2 gap-3">
              {mols.map((item, idx) => (
                <MoleculeCard
                  key={item.smiles}
                  item={{ ...item, rank: idx + 1 }}
                  vbm={brief.perovskite_vbm}
                  isPinned={pinnedSet.has(item.smiles)}
                  onTogglePin={handleTogglePin}
                  onCheckRetro={(s) => handleCheckRetroDirect([s])}
                  onRefine={handleRefineMolecule}
                  onRunFastDft={handleRunFastDft} onPredictDevice={handlePredictDevice}
                  onView3D={setMol3dTarget}
                />
              ))}
            </div>
          )}
        </div>
      )
    }

    if (t.name === 'run_fast_dft' && Array.isArray(d.items)) {
      const raw = d.items as (MoleculeItem & { error?: string })[]
      const mols = raw.filter((x) => !x.error)
      const errs = raw.filter((x) => x.error)
      return (
        <div className="my-2.5 space-y-2">
          {errs.length > 0 && (
            <div className="rounded-xl bg-[#FFE4E6]/70 border border-[#FECDD3] px-3 py-2 text-xs text-[#BE123C] space-y-0.5">
              {errs.map((e, i) => (
                <div key={i} className="font-mono">
                  PySCF 验真异常（{e.core || e.smiles?.slice(0, 28) || `#${i + 1}`}）：{e.error}
                </div>
              ))}
            </div>
          )}
          {mols.length > 0 && (
            <>
              <div className="text-[11px] font-mono text-[#0F766E]">
                本机 PySCF 快速真 DFT 验真完成（已写入真值库 · 模式 {String(d.mode || 'fast')}）
              </div>
              <div className="grid grid-cols-1 md:grid-cols-2 gap-3">
                {mols.map((item, idx) => (
                  <MoleculeCard
                    key={item.smiles}
                    item={{ ...item, rank: idx + 1 }}
                    vbm={brief.perovskite_vbm}
                    isPinned={pinnedSet.has(item.smiles)}
                    onTogglePin={handleTogglePin}
                    onCheckRetro={(s) => handleCheckRetroDirect([s])}
                    onRefine={handleRefineMolecule}
                    onRunFastDft={handleRunFastDft} onPredictDevice={handlePredictDevice}
                    onView3D={setMol3dTarget}
                  />
                ))}
              </div>
            </>
          )}
        </div>
      )
    }

    if (t.name === 'check_synthesizability' && Array.isArray(d.items)) {
      return (
        <div className="my-2.5">
          <RetroCard items={d.items as SynthItem[]} />
        </div>
      )
    }

    if (t.name === 'search_mechanism_kb' && Array.isArray(d.matches)) {
      return (
        <div className="my-2.5">
          <MechanismCard
            matches={d.matches as MechanismMatch[]}
            latencyMs={typeof d.latency_ms === 'number' ? d.latency_ms : undefined}
            totalCorpus={typeof d.total_corpus === 'number' ? d.total_corpus : undefined}
            notice={typeof d.notice === 'string' ? d.notice : undefined}
          />
        </div>
      )
    }

    if (t.name === 'search_ref_kb' && Array.isArray(d.matches)) {
      const rows = d.matches as {
        name: string
        backbone: string
        anchor: string
        n_devices: number
        pce_median?: number | null
        pce_best?: number | null
        above_sq_limit?: boolean
        HOMO_eV?: number | null
        dipole_D?: number | null
        SA?: number | null
        logP?: number | null
        metric_source?: string
        smiles: string
      }[]
      const nearest = d.nearest as { nearest_known?: string; sim_max?: number | null } | undefined
      return (
        <div className="my-2.5 rounded-xl border border-[#E4E9F0] bg-white overflow-hidden shadow-[0_1px_2px_rgba(15,23,42,0.03)]">
          <div className="px-3.5 py-2 border-b border-slate-100 bg-[#FAFCFE] flex items-center justify-between gap-2 text-[11px]">
            <span className="font-semibold text-slate-800">269 只读文献库检索结果（统一 B3LYP/def2-SVP 真 DFT 优先）</span>
            {nearest?.nearest_known && (
              <span className="font-mono text-[10px] text-[#0B57D0]">最似文献：{nearest.nearest_known}</span>
            )}
          </div>
          {rows.length > 0 ? (
            <div className="overflow-x-auto">
              <table className="w-full text-left border-collapse text-[11px]">
                <thead>
                  <tr className="border-b border-slate-100 bg-slate-50/60 text-[10px] font-mono text-slate-500">
                    <th className="py-1.5 px-3">分子 / 母核</th>
                    <th className="py-1.5 px-2 text-right">器件数</th>
                    <th className="py-1.5 px-2 text-right">PCE 中位/最高</th>
                    <th className="py-1.5 px-2 text-right">HOMO (eV)</th>
                    <th className="py-1.5 px-2 text-right">偶极 (D)</th>
                    <th className="py-1.5 px-2 text-right">SA / logP</th>
                  </tr>
                </thead>
                <tbody className="divide-y divide-slate-100">
                  {rows.map((r, i) => {
                    const isDft = (r.metric_source || '').startsWith('dft_')
                    const overSq = Boolean(r.above_sq_limit || (r.pce_best != null && r.pce_best > 33.7))
                    return (
                      <tr key={`${r.smiles}_${i}`} className="hover:bg-[#FAFCFE]/80">
                        <td className="py-2 px-3">
                          <div className="font-semibold text-slate-800 flex items-center gap-1.5 flex-wrap">
                            <span>{r.name}</span>
                            <span
                              className={`text-[9px] font-mono px-1 rounded border ${
                                isDft
                                  ? 'bg-[#E6F7F5] text-[#0F766E] border-[#99F6E4]'
                                  : 'bg-slate-100 text-slate-600 border-slate-200'
                              }`}
                            >
                              {isDft ? 'DFT 真值' : '代理预测'}
                            </span>
                            {overSq && (
                              <span className="text-[9px] font-mono px-1 rounded bg-amber-100 text-amber-800 border border-amber-300">
                                叠层/超SQ限 (&gt;33.7%)
                              </span>
                            )}
                          </div>
                          <div className="text-[10px] font-mono text-slate-400">
                            {r.backbone} · {r.anchor}
                          </div>
                        </td>
                        <td className="py-2 px-2 text-right font-mono text-slate-700">{r.n_devices}</td>
                        <td className="py-2 px-2 text-right font-mono text-slate-700">
                          {r.pce_median != null ? `${r.pce_median}%` : '-'} / {r.pce_best != null ? `${r.pce_best}%` : '-'}
                        </td>
                        <td className="py-2 px-2 text-right font-mono text-slate-900">
                          {r.HOMO_eV != null && Number.isFinite(r.HOMO_eV) ? r.HOMO_eV.toFixed(2) : '-'}
                        </td>
                        <td className="py-2 px-2 text-right font-mono text-slate-700">
                          {r.dipole_D != null && Number.isFinite(r.dipole_D) ? r.dipole_D.toFixed(2) : '-'}
                        </td>
                        <td className="py-2 px-2 text-right font-mono text-slate-600">
                          {r.SA != null ? r.SA.toFixed(2) : '-'} / {r.logP != null ? r.logP.toFixed(2) : '-'}
                        </td>
                      </tr>
                    )
                  })}
                </tbody>
              </table>
            </div>
          ) : (
            <div className="px-3.5 py-3 text-xs text-slate-500">未命中符合条件的文献分子。</div>
          )}
        </div>
      )
    }

    if (t.name === 'predict_device_pv' && Array.isArray(d.items)) {
      return (
        <div className="my-2.5">
          <DevicePhysicsCard
            items={d.items as DevicePVItem[]}
            substrate={typeof d.substrate === 'string' ? d.substrate : 'ITO'}
            solver={typeof d.solver === 'string' ? d.solver : 'pdd'}
            egEv={typeof d.eg_eV === 'number' ? d.eg_eV : undefined}
            vbmEv={typeof d.pvsk_vbm_eV === 'number' ? d.pvsk_vbm_eV : undefined}
            calibrated={Boolean(d.calibrated)}
            calibration={(d.calibration as DeviceCalibrationSummary | null) || null}
            note={typeof d.note === 'string' ? d.note : undefined}
          />
        </div>
      )
    }

    return null
  }

  return (
    <div className="h-screen w-screen flex flex-col bg-[#F7F9FB] text-[#0F172A] overflow-hidden">
      {/* Top Instrument Bar */}
      <header className="h-14 shrink-0 bg-white/90 backdrop-blur-md border-b border-[#E4E9F0] px-4 sm:px-6 flex items-center justify-between gap-3 z-20">
        <div className="flex items-center gap-3 min-w-0">
          <div className="w-8 h-8 rounded-lg bg-[#0B57D0] text-white flex items-center justify-center shadow-xs shrink-0">
            <Atom className="w-4 h-4" />
          </div>
          <div className="min-w-0">
            <div className="flex items-center gap-2">
              <span className="font-semibold text-sm tracking-tight text-slate-900">SAMs Lab</span>
              <span className="hidden sm:inline-block text-[10px] font-mono px-1.5 py-0.5 rounded bg-slate-100 text-slate-500">
                B3LYP/def2-SVP · GFN2-xTB
              </span>
            </div>
          </div>
        </div>

        {/* Center live DesignBrief readout pill */}
        <button
          onClick={() => {
            setDrawerTab('settings')
            setDrawerOpen(true)
          }}
          className="hidden lg:flex items-center gap-2.5 px-3 py-1.5 rounded-full bg-[#F7F9FB] hover:bg-slate-100 border border-[#E4E9F0] text-[11px] font-mono text-slate-600 transition-colors cursor-pointer"
          title="点击调整设计任务书"
        >
          <span>
            VBM <strong className="text-slate-900">{brief.perovskite_vbm.toFixed(2)}</strong> eV
          </span>
          <span className="text-slate-300">|</span>
          <span>
            μ <strong className="text-slate-900">{brief.dipole_min}–{brief.dipole_max}</strong> D
          </span>
          <span className="text-slate-300">|</span>
          <span>
            logP <strong className="text-slate-900">{brief.logp_min}–{brief.logp_max}</strong>
          </span>
          <span className="text-slate-300">|</span>
          <span>
            SA ≤ <strong className="text-slate-900">{brief.sa_max}</strong>
          </span>
        </button>

        {/* Right controls */}
        <div className="flex items-center gap-1.5 sm:gap-2">
          <select
            value={activeProfile?.id || ''}
            onChange={(e) => {
              if (e.target.value === '__ADD_CUSTOM__') {
                setDrawerTab('settings')
                setDrawerOpen(true)
                return
              }
              setActiveProfileId(e.target.value)
            }}
            className="hidden sm:block text-xs font-medium bg-[#F7F9FB] border border-[#E4E9F0] rounded-lg px-2.5 py-1.5 text-slate-700 hover:border-slate-300 cursor-pointer max-w-[210px] truncate"
            title="切换推理大模型或自定义配置"
          >
            {profiles.map((p) => (
              <option key={p.id} value={p.id}>
                {p.label}
              </option>
            ))}
            <option value="__ADD_CUSTOM__">＋ 自定义 / 管理模型…</option>
          </select>

          <button
            onClick={handleNewChat}
            className="inline-flex items-center gap-1 px-2.5 py-1.5 rounded-lg text-xs font-medium text-slate-600 hover:text-slate-900 hover:bg-slate-100 border border-transparent hover:border-slate-200 transition-colors cursor-pointer"
            title="新建对话"
          >
            <Plus className="w-3.5 h-3.5" />
            <span className="hidden md:inline">新对话</span>
          </button>

          <button
            onClick={() => {
              setDrawerTab('history')
              setDrawerOpen(true)
            }}
            className="inline-flex items-center gap-1 px-2.5 py-1.5 rounded-lg text-xs font-medium bg-white border border-[#E4E9F0] text-slate-700 hover:border-[#0B57D0]/50 hover:text-[#0B57D0] transition-colors cursor-pointer"
            title="历史对话"
          >
            <History className="w-3.5 h-3.5" />
            <span className="hidden lg:inline">历史</span>
          </button>

          <button
            onClick={() => {
              setDrawerTab('cores')
              setDrawerOpen(true)
            }}
            className="inline-flex items-center gap-1 px-2.5 py-1.5 rounded-lg text-xs font-medium bg-white border border-[#E4E9F0] text-slate-700 hover:border-[#0B57D0]/50 hover:text-[#0B57D0] transition-colors cursor-pointer"
          >
            <Layers className="w-3.5 h-3.5" />
            <span className="hidden sm:inline">主要骨架</span>
          </button>

          <button
            onClick={() => {
              setDrawerTab('shortlist')
              setDrawerOpen(true)
            }}
            className="inline-flex items-center gap-1.5 px-2.5 py-1.5 rounded-lg text-xs font-medium bg-white border border-[#E4E9F0] text-slate-700 hover:border-[#0B57D0]/50 hover:text-[#0B57D0] transition-colors cursor-pointer"
          >
            <Star className={`w-3.5 h-3.5 ${shortlist.length > 0 ? 'text-[#0B57D0] fill-[#0B57D0]' : ''}`} />
            <span className="hidden sm:inline">Shortlist</span>
            {shortlist.length > 0 && (
              <span className="font-mono text-[10px] px-1.5 rounded-full bg-[#0B57D0] text-white">
                {shortlist.length}
              </span>
            )}
          </button>

          <button
            onClick={() => {
              setDrawerTab('settings')
              setDrawerOpen(true)
            }}
            className="p-1.5 rounded-lg bg-white border border-[#E4E9F0] text-slate-600 hover:text-slate-900 hover:border-slate-300 cursor-pointer"
            title="任务书与模型设置"
          >
            <SlidersHorizontal className="w-4 h-4" />
          </button>
        </div>
      </header>

      {/* Main Chat Canvas */}
      <main className="flex-1 overflow-y-auto px-4 sm:px-6">
        <div className="max-w-4xl mx-auto py-6 sm:py-8">
          {messages.length === 0 ? (
            /* Clean Precision Hero & 3 Explicit Design Routes */
            <div className="pt-8 sm:pt-14 pb-8 space-y-8">
              <div className="space-y-3 max-w-2xl">
                <div className="inline-flex items-center gap-1.5 px-2.5 py-1 rounded-full bg-[#0B57D0]/[0.07] text-[#0B57D0] text-[11px] font-medium">
                  <Sparkles className="w-3.5 h-3.5" />
                  钙钛矿自组装单分子层 · 物理指标驱动发现
                </div>
                <h1 className="text-2xl sm:text-3xl font-bold tracking-tight text-slate-900">
                  输入目标钙钛矿 VBM，开始定向分子设计
                </h1>
              </div>

              {/* 4 Main Recommended Starters (3 Design Routes + Mechanism Evidence QA) */}
              <div className="grid grid-cols-1 sm:grid-cols-2 gap-3.5">
                <button
                  onClick={() =>
                    sendMessage(
                      `走【快速设计】路线：按当前任务书（VBM ${brief.perovskite_vbm} eV，偶极 ${brief.dipole_min}–${brief.dipole_max} D，logP ${brief.logp_min}–${brief.logp_max}），检索 269 文献库与 821 DFT 库最匹配分子并给出微调建议。`,
                    )
                  }
                  className="text-left group rounded-2xl bg-white border border-[#E4E9F0] hover:border-[#0B57D0]/50 hover:shadow-[0_6px_20px_rgba(11,87,208,0.06)] p-4 space-y-2.5 transition-all cursor-pointer"
                >
                  <div className="w-9 h-9 rounded-xl bg-[#E6F7F5] text-[#0F766E] flex items-center justify-center">
                    <Zap className="w-4 h-4" />
                  </div>
                  <div className="font-semibold text-sm text-slate-900 group-hover:text-[#0B57D0] transition-colors">
                    ① 快速设计
                  </div>
                  <p className="text-xs text-slate-500 leading-relaxed">
                    秒查 269 文献库与 821 真 DFT 库（统一 B3LYP/def2-SVP 真值优先），直接选用或微调取代基。
                  </p>
                </button>

                <button
                  onClick={() =>
                    sendMessage(
                      `走【完整流程设计】路线：按当前任务书（VBM ${brief.perovskite_vbm} eV，偶极 ${brief.dipole_min}–${brief.dipole_max} D，logP ${brief.logp_min}–${brief.logp_max}），在多核空间探索一轮，呈现最优 4 个候选分子并分析结构-性质亮点。`,
                    )
                  }
                  className="text-left group rounded-2xl bg-white border border-[#E4E9F0] hover:border-[#0B57D0]/50 hover:shadow-[0_6px_20px_rgba(11,87,208,0.06)] p-4 space-y-2.5 transition-all cursor-pointer"
                >
                  <div className="w-9 h-9 rounded-xl bg-[#0B57D0]/[0.08] text-[#0B57D0] flex items-center justify-center">
                    <Compass className="w-4 h-4" />
                  </div>
                  <div className="font-semibold text-sm text-slate-900 group-hover:text-[#0B57D0] transition-colors">
                    ② 完整探索
                  </div>
                  <p className="text-xs text-slate-500 leading-relaxed">
                    在主要骨架 + 共轭片段空间自动批量寻优（新生成走代理预测并标明口径），直出 Top 候选卡片。
                  </p>
                </button>

                <button
                  onClick={() =>
                    sendMessage(
                      `我想走【步进协同设计】路线，请先展示全部母核的基准性质表，由我来选母核、烷基链长和取代模式。`,
                    )
                  }
                  className="text-left group rounded-2xl bg-white border border-[#E4E9F0] hover:border-[#0B57D0]/50 hover:shadow-[0_6px_20px_rgba(11,87,208,0.06)] p-4 space-y-2.5 transition-all cursor-pointer"
                >
                  <div className="w-9 h-9 rounded-xl bg-amber-50 text-amber-700 flex items-center justify-center">
                    <Layers className="w-4 h-4" />
                  </div>
                  <div className="font-semibold text-sm text-slate-900 group-hover:text-[#0B57D0] transition-colors">
                    ③ 步进协同设计
                  </div>
                  <p className="text-xs text-slate-500 leading-relaxed">
                    先看主要骨架真 DFT 基准表自选骨架、链长与取代模式，再每步出 10 个候选迭代沉淀 Shortlist。
                  </p>
                </button>

                <button
                  onClick={() =>
                    sendMessage(
                      '膦酸基团与羧酸基团在 ITO 上的锚定机理有什么区别？请检索 440 篇文献机理库给出带 DOI 与原文依据的对比分析。',
                    )
                  }
                  className="text-left group rounded-2xl bg-white border border-[#E4E9F0] hover:border-[#0B57D0]/50 hover:shadow-[0_6px_20px_rgba(11,87,208,0.06)] p-4 space-y-2.5 transition-all cursor-pointer"
                >
                  <div className="w-9 h-9 rounded-xl bg-indigo-50 text-indigo-700 flex items-center justify-center">
                    <BookOpen className="w-4 h-4" />
                  </div>
                  <div className="font-semibold text-sm text-slate-900 group-hover:text-[#0B57D0] transition-colors">
                    ④ 文献机理问答 · 膦酸 vs 羧酸锚定
                  </div>
                  <p className="text-xs text-slate-500 leading-relaxed">
                    膦酸基团与羧酸基团在 ITO 上的锚定机理有什么区别？毫秒检索 440 篇文献（2,766 条机理），附 DOI 与原文依据。
                  </p>
                </button>
              </div>
            </div>
          ) : (
            /* Chat Stream */
            <div className="space-y-6 pb-8">
              {messages.map((m, idx) => {
                const isLastAssistant = m.role === 'assistant' && idx === messages.length - 1
                if (m.role === 'user') {
                  return (
                    <div key={m.id} className="flex justify-end">
                      <div className="max-w-[82%] rounded-2xl rounded-tr-sm bg-[#0F172A] text-white px-4 py-2.5 text-sm leading-relaxed shadow-xs">
                        {m.content}
                      </div>
                    </div>
                  )
                }

                return (
                  <div key={m.id} className="flex items-start gap-3">
                    <div className="w-7 h-7 rounded-lg bg-[#0B57D0]/10 text-[#0B57D0] flex items-center justify-center shrink-0 mt-0.5">
                      <Atom className="w-4 h-4" />
                    </div>
                    <div className="min-w-0 flex-1 space-y-2">
                      {m.reasoning && (
                        <ReasoningBlock text={m.reasoning} streaming={isLastAssistant && isStreaming && !m.content} />
                      )}

                      {/* Tool execution pills + rich inline artifacts */}
                      {m.tools && m.tools.length > 0 && (
                        <div className="space-y-2">
                          {m.tools.map((t) => {
                            const roleBadge = TOOL_ROLES[t.name]
                            const errMsg =
                              t.status === 'error' && t.data && typeof t.data.error === 'string'
                                ? t.data.error
                                : null
                            return (
                              <div key={t.id}>
                                <div className="inline-flex flex-wrap items-center gap-2 px-3 py-1 rounded-full bg-white border border-[#E4E9F0] text-[11px] text-slate-600 shadow-[0_1px_2px_rgba(15,23,42,0.03)]">
                                  {t.status === 'running' ? (
                                    <Loader2 className="w-3.5 h-3.5 animate-spin text-[#0B57D0]" />
                                  ) : (
                                    <FlaskConical
                                      className={`w-3.5 h-3.5 ${t.status === 'error' ? 'text-rose-600' : 'text-[#0F766E]'}`}
                                    />
                                  )}
                                  {roleBadge && (
                                    <span className={`text-[10px] font-mono px-1.5 py-0.2 rounded border ${roleBadge.cls}`}>
                                      {roleBadge.label}
                                    </span>
                                  )}
                                  <span>{TOOL_LABELS[t.name] || t.name}</span>
                                  <span
                                    className={`font-mono text-[10px] ${t.status === 'error' ? 'text-rose-600 font-semibold' : 'text-slate-500'}`}
                                  >
                                    {t.status === 'running'
                                      ? t.progress || '运行中…'
                                      : t.status === 'error'
                                        ? '异常'
                                        : '完成'}
                                  </span>
                                </div>
                                {errMsg && (
                                  <div className="mt-1.5 rounded-xl bg-[#FFE4E6]/75 border border-[#FECDD3] px-3 py-2 text-xs text-[#BE123C]">
                                    工具执行异常：{errMsg}
                                  </div>
                                )}
                                {t.status === 'done' && renderToolArtifact(t)}
                              </div>
                            )
                          })}
                        </div>
                      )}

                      {/* Assistant Markdown Analysis */}
                      {m.content && (
                        <div className="lab-prose text-[14px] text-slate-800 bg-white rounded-2xl rounded-tl-sm border border-[#E4E9F0] px-4 py-3 shadow-[0_1px_2px_rgba(15,23,42,0.03)] overflow-x-auto">
                          <ReactMarkdown
                            remarkPlugins={[remarkGfm, remarkMath]}
                            rehypePlugins={[[rehypeKatex, { strict: false, throwOnError: false }]]}
                            components={{
                              table: ({ children }) => (
                                <div className="overflow-x-auto my-2">
                                  <table>{children}</table>
                                </div>
                              ),
                            }}
                          >
                            {normalizeMathDelimiters(m.content)}
                          </ReactMarkdown>
                        </div>
                      )}

                      {isLastAssistant && isStreaming && !m.content && !m.reasoning && (!m.tools || m.tools.length === 0) && (
                        <div className="inline-flex items-center gap-2 text-xs text-slate-400 py-1">
                          <Loader2 className="w-3.5 h-3.5 animate-spin" />
                          正在连接模型…
                        </div>
                      )}
                    </div>
                  </div>
                )
              })}
              <div ref={bottomRef} />
            </div>
          )}
        </div>
      </main>

      {/* Bottom Composer */}
      <footer className="shrink-0 bg-white/90 backdrop-blur-md border-t border-[#E4E9F0] px-4 sm:px-6 py-3">
        <div className="max-w-4xl mx-auto">
          <div className="rounded-2xl bg-[#F7F9FB] border border-[#DCE3EC] focus-within:border-[#0B57D0] focus-within:bg-white focus-within:ring-2 focus-within:ring-[#0B57D0]/12 transition-all p-2 flex items-end gap-2">
            <textarea
              ref={inputRef}
              rows={1}
              value={input}
              onChange={(e) => setInput(e.target.value)}
              onKeyDown={(e) => {
                if (e.key === 'Enter' && !e.shiftKey) {
                  e.preventDefault()
                  sendMessage()
                }
              }}
              placeholder="描述你的钙钛矿体系、贴入 SMILES 验算，或说明想换的母核与取代基…（Enter 发送，Shift+Enter 换行）"
              className="flex-1 resize-none bg-transparent px-2.5 py-1.5 text-sm text-slate-900 placeholder:text-slate-400 focus:outline-none max-h-36"
            />
            {isStreaming ? (
              <button
                onClick={handleStop}
                className="inline-flex items-center gap-1 px-3 py-2 rounded-xl bg-slate-900 hover:bg-slate-800 text-white text-xs font-medium cursor-pointer shrink-0"
              >
                <Square className="w-3.5 h-3.5 fill-white" />
                停止
              </button>
            ) : (
              <button
                onClick={() => sendMessage()}
                disabled={!input.trim()}
                className="inline-flex items-center gap-1 px-3.5 py-2 rounded-xl bg-[#0B57D0] hover:bg-[#0947AD] disabled:bg-slate-200 disabled:text-slate-400 text-white text-xs font-medium transition-colors cursor-pointer shrink-0"
              >
                <Send className="w-3.5 h-3.5" />
                发送
              </button>
            )}
          </div>
          <div className="mt-1.5 flex items-center justify-between text-[11px] text-slate-400 px-1">
            <span>
              {sessionId ? `步进会话已绑定：${sessionId}（自动跨轮去重）` : '锚定硬约束：膦酸 / 羧酸 · 全母核远端优先'}
            </span>
            <span className="font-mono">SAMs Lab · 物理指标视图</span>
          </div>
        </div>
      </footer>

      {/* Glassmorphic Right Drawer */}
      <GlassDrawer
        open={drawerOpen}
        tab={drawerTab}
        onTabChange={setDrawerTab}
        onClose={() => setDrawerOpen(false)}
        cores={cores}
        shortlist={shortlist}
        brief={brief}
        onBriefChange={setBrief}
        profiles={profiles}
        activeProfileId={activeProfile?.id || ''}
        onSelectProfile={setActiveProfileId}
        onUpdateProfile={handleUpdateProfile}
        onAddProfile={handleAddProfile}
        onDeleteProfile={handleDeleteProfile}
        sessionOnlyKeys={sessionOnlyKeys}
        onToggleSessionOnlyKeys={setSessionOnlyKeys}
        onLaunchCore={handleLaunchCore}
        onRemoveShortlist={handleRemoveShortlist}
        onBatchRetro={handleCheckRetroDirect}
        onView3D={setMol3dTarget}
        threads={threads}
        activeThreadId={activeThreadId}
        onSelectThread={handleSelectThread}
        onDeleteThread={handleDeleteThread}
        onNewThread={handleNewChat}
      />

      {/* Interactive 3D Conformer Modal */}
      <Mol3DModal item={mol3dTarget} onClose={() => setMol3dTarget(null)} />
    </div>
  )
}
