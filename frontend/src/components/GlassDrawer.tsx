import React, { useState } from 'react'
import {
  Box,
  CheckCircle2,
  Download,
  Eye,
  EyeOff,
  FileSpreadsheet,
  FlaskConical,
  History,
  KeyRound,
  Layers,
  Loader2,
  MessageSquare,
  Plus,
  RefreshCw,
  SlidersHorizontal,
  Star,
  Trash2,
  X,
} from 'lucide-react'
import { discoverModels, downloadShortlistExport } from '../api'
import type {
  AnchorType,
  ConversationThread,
  CoreBenchmark,
  DesignBrief,
  ModelProfile,
  MoleculeItem,
  SubstitutionMode,
} from '../types'
import { CorePickerGrid } from './CorePickerGrid'
import { EnergyAlignmentBar } from './EnergyAlignmentBar'

export type DrawerTab = 'cores' | 'shortlist' | 'history' | 'settings'

const QUICK_ENDPOINTS: { label: string; provider: 'openai' | 'ollama'; base_url: string; sampleModel: string }[] = [
  { label: 'Intern-S1 书生科学大模型', provider: 'openai', base_url: 'https://chat.intern-ai.org.cn/api/v1', sampleModel: 'intern-s1' },
  { label: 'DeepSeek 官方 Chat', provider: 'openai', base_url: 'https://api.deepseek.com/v1', sampleModel: 'deepseek-chat' },
  { label: 'DeepSeek 思考模型', provider: 'openai', base_url: 'https://api.deepseek.com/v1', sampleModel: 'deepseek-reasoner' },
  { label: 'OpenAI 官方', provider: 'openai', base_url: 'https://api.openai.com/v1', sampleModel: 'gpt-4o' },
  { label: 'OpenRouter', provider: 'openai', base_url: 'https://openrouter.ai/api/v1', sampleModel: 'deepseek/deepseek-chat-v3-0324' },
  { label: '本机 Ollama (/v1)', provider: 'openai', base_url: 'http://127.0.0.1:11434/v1', sampleModel: 'qwen3:14b' },
  { label: 'Ollama Cloud', provider: 'ollama', base_url: 'https://ollama.com', sampleModel: 'deepseek-v4.1-flash:1017' },
]

interface Props {
  open: boolean
  tab: DrawerTab
  onTabChange: (t: DrawerTab) => void
  onClose: () => void
  cores: CoreBenchmark[]
  shortlist: MoleculeItem[]
  brief: DesignBrief
  onBriefChange: (b: DesignBrief) => void
  profiles: ModelProfile[]
  activeProfileId: string
  onSelectProfile: (id: string) => void
  onUpdateProfile: (profile: ModelProfile) => void
  onAddProfile: (profile: ModelProfile) => void
  onDeleteProfile: (id: string) => void
  sessionOnlyKeys: boolean
  onToggleSessionOnlyKeys: (v: boolean) => void
  onLaunchCore: (core: string, chainC: number, mode: SubstitutionMode) => void
  onRemoveShortlist: (smiles: string) => void
  onBatchRetro: (smilesList: string[]) => void
  onView3D?: (item: MoleculeItem) => void
  threads: ConversationThread[]
  activeThreadId: string
  onSelectThread: (id: string) => void
  onDeleteThread: (id: string) => void
  onNewThread: () => void
}

export const GlassDrawer: React.FC<Props> = ({
  open,
  tab,
  onTabChange,
  onClose,
  cores,
  shortlist,
  brief,
  onBriefChange,
  profiles,
  activeProfileId,
  onSelectProfile,
  onUpdateProfile,
  onAddProfile,
  onDeleteProfile,
  sessionOnlyKeys,
  onToggleSessionOnlyKeys,
  onLaunchCore,
  onRemoveShortlist,
  onBatchRetro,
  onView3D,
  threads,
  activeThreadId,
  onSelectThread,
  onDeleteThread,
  onNewThread,
}) => {
  const [exported, setExported] = useState(false)
  const [exportingFmt, setExportingFmt] = useState<'csv' | 'sdf' | null>(null)
  const [showKey, setShowKey] = useState(false)
  const [discovering, setDiscovering] = useState(false)
  const [discoverResult, setDiscoverResult] = useState<{
    ok: boolean
    models: string[]
    latency_ms?: number
    error?: string
  } | null>(null)

  if (!open) return null

  const activeProfile = profiles.find((p) => p.id === activeProfileId) || profiles[0]

  const handleCreateCustom = () => {
    const id = `custom_${Date.now().toString(36)}`
    const np: ModelProfile = {
      id,
      label: `自定义模型 ${profiles.filter((p) => !p.builtin).length + 1}`,
      model: 'deepseek-reasoner',
      provider: 'openai',
      base_url: 'https://api.deepseek.com/v1',
      api_key: '',
      temperature: 0.25,
      builtin: false,
    }
    onAddProfile(np)
    setDiscoverResult(null)
  }

  const handleDiscover = async () => {
    if (!activeProfile) return
    setDiscovering(true)
    setDiscoverResult(null)
    try {
      const res = await discoverModels({
        provider: activeProfile.provider,
        baseUrl: activeProfile.base_url,
        apiKey: activeProfile.api_key,
      })
      setDiscoverResult(res)
    } catch (err) {
      setDiscoverResult({ ok: false, models: [], error: (err as Error).message })
    } finally {
      setDiscovering(false)
    }
  }

  const exportMarkdown = async () => {
    const lines = [
      `# SAMs 钦点短名单（Shortlist）`,
      `- 钙钛矿 VBM: ${brief.perovskite_vbm.toFixed(2)} eV（紧对齐窗 [${(brief.perovskite_vbm + 0.01).toFixed(2)}, ${(brief.perovskite_vbm + 0.10).toFixed(2)}] eV）`,
      `- 偶极窗: ${brief.dipole_min}–${brief.dipole_max} D | logP 窗: ${brief.logp_min}–${brief.logp_max} | SA <= ${brief.sa_max}`,
      '',
      '| # | 母核 | 取代基 | HOMO (eV) | 偶极 (D) | logP | SA | SMILES |',
      '|---|---|---|---:|---:|---:|---:|---|',
      ...shortlist.map(
        (m, i) =>
          `| ${i + 1} | ${m.core} | ${m.subs || '-'} | ${m.HOMO_eV ?? '-'} | ${m.dipole_D ?? '-'} | ${m.logP ?? '-'} | ${m.SA ?? '-'} | \`${m.smiles}\` |`,
      ),
    ]
    try {
      await navigator.clipboard.writeText(lines.join('\n'))
      setExported(true)
      setTimeout(() => setExported(false), 1800)
    } catch {
      // ignore
    }
  }

  const clampNum = (v: number, lo: number, hi: number, digits = 2) =>
    Number(Math.min(hi, Math.max(lo, v)).toFixed(digits))

  const handleDownload = async (fmt: 'csv' | 'sdf') => {
    if (!shortlist.length || exportingFmt) return
    setExportingFmt(fmt)
    try {
      await downloadShortlistExport(shortlist, fmt)
    } catch {
      // ignore
    } finally {
      setExportingFmt(null)
    }
  }

  return (
    <aside className="fixed inset-y-0 right-0 z-40 w-full max-w-[450px] bg-white/88 backdrop-blur-xl border-l border-[#E4E9F0] shadow-[-8px_0_32px_rgba(15,23,42,0.08)] flex flex-col">
      {/* Header + Tabs */}
      <div className="px-3.5 pt-3.5 pb-2.5 border-b border-[#E4E9F0] flex items-center justify-between gap-2">
        <div className="flex items-center gap-0.5 bg-slate-100/90 p-1 rounded-xl">
          <button
            onClick={() => onTabChange('cores')}
            className={`inline-flex items-center gap-1 px-2 py-1.5 rounded-lg text-[11px] font-medium transition-colors cursor-pointer ${
              tab === 'cores' ? 'bg-white text-slate-900 shadow-xs' : 'text-slate-600 hover:text-slate-900'
            }`}
          >
            <Layers className="w-3.5 h-3.5" />
            主要骨架
          </button>
          <button
            onClick={() => onTabChange('shortlist')}
            className={`inline-flex items-center gap-1 px-2 py-1.5 rounded-lg text-[11px] font-medium transition-colors cursor-pointer ${
              tab === 'shortlist' ? 'bg-white text-slate-900 shadow-xs' : 'text-slate-600 hover:text-slate-900'
            }`}
          >
            <Star className="w-3.5 h-3.5" />
            短名单
            {shortlist.length > 0 && (
              <span className="font-mono text-[10px] px-1 rounded-full bg-[#0B57D0] text-white">
                {shortlist.length}
              </span>
            )}
          </button>
          <button
            onClick={() => onTabChange('history')}
            className={`inline-flex items-center gap-1 px-2 py-1.5 rounded-lg text-[11px] font-medium transition-colors cursor-pointer ${
              tab === 'history' ? 'bg-white text-slate-900 shadow-xs' : 'text-slate-600 hover:text-slate-900'
            }`}
          >
            <History className="w-3.5 h-3.5" />
            历史
          </button>
          <button
            onClick={() => onTabChange('settings')}
            className={`inline-flex items-center gap-1 px-2 py-1.5 rounded-lg text-[11px] font-medium transition-colors cursor-pointer ${
              tab === 'settings' ? 'bg-white text-slate-900 shadow-xs' : 'text-slate-600 hover:text-slate-900'
            }`}
          >
            <SlidersHorizontal className="w-3.5 h-3.5" />
            设置
          </button>
        </div>
        <button
          onClick={onClose}
          className="p-1.5 rounded-lg text-slate-400 hover:text-slate-700 hover:bg-slate-100 transition-colors cursor-pointer"
          aria-label="关闭抽屉"
        >
          <X className="w-4 h-4" />
        </button>
      </div>

      {/* Body */}
      <div className="flex-1 overflow-y-auto p-4">
        {tab === 'cores' && (
          <div className="space-y-3">
            <div className="text-xs text-slate-500 leading-relaxed">
              主要骨架库（共 {cores.length || 19} 个）均已完成统一 B3LYP/def2-SVP 基准计算。点选任意骨架即可设定链长与取代模式并直接生成。
            </div>
            <CorePickerGrid cores={cores} compact onLaunchCore={onLaunchCore} />
          </div>
        )}

        {tab === 'shortlist' && (
          <div className="space-y-3">
            {shortlist.length === 0 ? (
              <div className="rounded-xl border border-dashed border-slate-300 bg-white/60 p-8 text-center space-y-2">
                <Star className="w-6 h-6 text-slate-300 mx-auto" />
                <div className="text-sm font-medium text-slate-700">Shortlist 还是空的</div>
                <div className="text-xs text-slate-500">
                  在对话中的任意候选分子卡片上点击「收入 Shortlist」，即可在此对比物理指标并一键发起合成审查。
                </div>
              </div>
            ) : (
              <>
                <div className="space-y-2">
                  <button
                    onClick={() => onBatchRetro(shortlist.map((m) => m.smiles))}
                    className="w-full inline-flex items-center justify-center gap-1.5 px-3 py-2 rounded-lg bg-[#0B57D0] hover:bg-[#0947AD] text-white text-xs font-medium cursor-pointer"
                  >
                    <FlaskConical className="w-3.5 h-3.5" />
                    批量合成审查（最多 4 个）
                  </button>
                  <div className="grid grid-cols-3 gap-1.5">
                    <button
                      onClick={() => handleDownload('csv')}
                      disabled={exportingFmt !== null}
                      className="inline-flex items-center justify-center gap-1 px-2.5 py-1.5 rounded-lg bg-white border border-slate-200 hover:border-[#0B57D0]/50 hover:text-[#0B57D0] text-slate-700 text-[11px] font-medium cursor-pointer"
                    >
                      {exportingFmt === 'csv' ? <Loader2 className="w-3.5 h-3.5 animate-spin" /> : <FileSpreadsheet className="w-3.5 h-3.5" />}
                      导出 CSV
                    </button>
                    <button
                      onClick={() => handleDownload('sdf')}
                      disabled={exportingFmt !== null}
                      className="inline-flex items-center justify-center gap-1 px-2.5 py-1.5 rounded-lg bg-white border border-slate-200 hover:border-[#0B57D0]/50 hover:text-[#0B57D0] text-slate-700 text-[11px] font-medium cursor-pointer"
                      title="导出带 GFN2-xTB 3D 构象和物理指标标签的 SDF 文件"
                    >
                      {exportingFmt === 'sdf' ? <Loader2 className="w-3.5 h-3.5 animate-spin" /> : <Box className="w-3.5 h-3.5" />}
                      3D SDF
                    </button>
                    <button
                      onClick={exportMarkdown}
                      className="inline-flex items-center justify-center gap-1 px-2.5 py-1.5 rounded-lg bg-white border border-slate-200 hover:border-slate-300 text-slate-700 text-[11px] font-medium cursor-pointer"
                    >
                      <Download className="w-3.5 h-3.5" />
                      {exported ? '已复制' : '复制 MD'}
                    </button>
                  </div>
                </div>

                <div className="space-y-2.5">
                  {shortlist.map((m) => (
                    <div key={m.smiles} className="rounded-xl bg-white border border-[#E4E9F0] p-3 space-y-2">
                      <div className="flex items-center justify-between gap-2">
                        <div className="text-xs font-semibold text-slate-900 truncate">
                          {m.name ? `${m.name} · ${m.core}` : m.core}
                          {m.site && m.site !== '-' ? ` @${m.site}` : ''}
                        </div>
                        <div className="flex items-center gap-1 shrink-0">
                          {onView3D && (
                            <button
                              onClick={() => onView3D(m)}
                              className="p-1 rounded text-slate-400 hover:text-[#0B57D0] hover:bg-blue-50 cursor-pointer"
                              title="交互式 3D 构象预览"
                            >
                              <Box className="w-3.5 h-3.5" />
                            </button>
                          )}
                          <button
                            onClick={() => onRemoveShortlist(m.smiles)}
                            className="p-1 rounded text-slate-400 hover:text-rose-600 hover:bg-rose-50 cursor-pointer"
                            title="移出 Shortlist"
                          >
                            <Trash2 className="w-3.5 h-3.5" />
                          </button>
                        </div>
                      </div>
                      {m.image_url && (
                        <img src={m.image_url} alt={m.core} className="h-24 mx-auto object-contain" />
                      )}
                      <EnergyAlignmentBar vbm={brief.perovskite_vbm} homo={m.HOMO_eV} />
                      <div className="grid grid-cols-4 gap-1 font-mono text-[11px] text-center bg-[#F7F9FB] rounded-lg p-1.5 border border-slate-100">
                        <div>
                          <div className="text-[9px] text-slate-400">HOMO</div>
                          <div className="font-semibold text-slate-800">{m.HOMO_eV?.toFixed(2) ?? '-'}</div>
                        </div>
                        <div>
                          <div className="text-[9px] text-slate-400">偶极 D</div>
                          <div className="font-semibold text-slate-800">{m.dipole_D?.toFixed(2) ?? '-'}</div>
                        </div>
                        <div>
                          <div className="text-[9px] text-slate-400">logP</div>
                          <div className="font-semibold text-slate-800">{m.logP?.toFixed(2) ?? '-'}</div>
                        </div>
                        <div>
                          <div className="text-[9px] text-slate-400">SA</div>
                          <div className="font-semibold text-slate-800">{m.SA?.toFixed(2) ?? '-'}</div>
                        </div>
                      </div>
                    </div>
                  ))}
                </div>
              </>
            )}
          </div>
        )}

        {tab === 'history' && (
          <div className="space-y-3">
            <div className="flex items-center justify-between">
              <div className="text-xs text-slate-500">本机已保存的历史设计对话（点击即时恢复）</div>
              <button
                onClick={onNewThread}
                className="inline-flex items-center gap-1 px-2.5 py-1 rounded-lg bg-[#0B57D0] hover:bg-[#0947AD] text-white text-[11px] font-medium cursor-pointer"
              >
                <Plus className="w-3 h-3" />
                新对话
              </button>
            </div>
            {threads.length === 0 ? (
              <div className="rounded-xl border border-dashed border-slate-300 bg-white/60 p-8 text-center space-y-2">
                <MessageSquare className="w-6 h-6 text-slate-300 mx-auto" />
                <div className="text-sm font-medium text-slate-700">暂无历史对话</div>
                <div className="text-xs text-slate-500">发起对话后会自动保存在这里，随时可切换回顾。</div>
              </div>
            ) : (
              <div className="space-y-2">
                {threads.map((th) => {
                  const isCur = th.id === activeThreadId
                  const dt = new Date(th.updatedAt)
                  const timeStr = `${dt.getMonth() + 1}/${dt.getDate()} ${String(dt.getHours()).padStart(2, '0')}:${String(dt.getMinutes()).padStart(2, '0')}`
                  return (
                    <div
                      key={th.id}
                      onClick={() => onSelectThread(th.id)}
                      className={`p-3 rounded-xl border transition-colors cursor-pointer flex items-start justify-between gap-2 ${
                        isCur
                          ? 'bg-[#0B57D0]/[0.06] border-[#0B57D0]'
                          : 'bg-white border-[#E4E9F0] hover:border-slate-300'
                      }`}
                    >
                      <div className="min-w-0 space-y-1">
                        <div className="text-xs font-medium text-slate-900 truncate">{th.title || '未命名对话'}</div>
                        <div className="flex items-center gap-2 font-mono text-[10px] text-slate-400">
                          <span>{timeStr}</span>
                          <span>· {th.messages.length} 条消息</span>
                          {th.shortlist.length > 0 && <span className="text-[#0B57D0]">· ★{th.shortlist.length}</span>}
                        </div>
                      </div>
                      <button
                        onClick={(e) => {
                          e.stopPropagation()
                          onDeleteThread(th.id)
                        }}
                        className="p-1 rounded text-slate-400 hover:text-rose-600 hover:bg-rose-50 cursor-pointer shrink-0"
                        title="删除对话"
                      >
                        <Trash2 className="w-3.5 h-3.5" />
                      </button>
                    </div>
                  )
                })}
              </div>
            )}
          </div>
        )}

        {tab === 'settings' && (
          <div className="space-y-5">
            {/* Flexible Model Profile Manager */}
            <section className="space-y-2.5">
              <div className="flex items-center justify-between">
                <div className="text-xs font-semibold text-slate-900 uppercase tracking-wider flex items-center gap-1.5">
                  <KeyRound className="w-3.5 h-3.5 text-[#0B57D0]" />
                  推理模型配置（支持自由自定义）
                </div>
                <button
                  onClick={handleCreateCustom}
                  className="inline-flex items-center gap-1 px-2.5 py-1 rounded-lg bg-[#0B57D0] hover:bg-[#0947AD] text-white text-[11px] font-medium cursor-pointer"
                >
                  <Plus className="w-3 h-3" />
                  新增自定义
                </button>
              </div>

              {/* Saved profiles selector */}
              <div className="space-y-1.5">
                {profiles.map((p) => {
                  const isActive = p.id === activeProfile?.id
                  const ready = Boolean(p.api_key.trim() || p.configured || p.base_url.includes('127.0.0.1') || p.base_url.includes('localhost'))
                  return (
                    <div
                      key={p.id}
                      onClick={() => {
                        onSelectProfile(p.id)
                        setDiscoverResult(null)
                      }}
                      className={`px-3 py-2 rounded-xl border text-xs transition-colors cursor-pointer flex items-center justify-between gap-2 ${
                        isActive
                          ? 'bg-[#0B57D0]/[0.06] border-[#0B57D0] text-slate-900'
                          : 'bg-white border-[#E4E9F0] text-slate-700 hover:border-slate-300'
                      }`}
                    >
                      <div className="min-w-0">
                        <div className="font-medium truncate">{p.label}</div>
                        <div className="text-[10px] font-mono text-slate-400 truncate">
                          {p.provider.toUpperCase()} · {p.model}
                        </div>
                      </div>
                      <div className="flex items-center gap-1.5 shrink-0">
                        <span
                          className={`text-[10px] px-1.5 py-0.5 rounded font-mono ${
                            ready ? 'bg-[#E6F7F5] text-[#0F766E]' : 'bg-amber-50 text-amber-700'
                          }`}
                        >
                          {ready ? '就绪' : '需填 Key'}
                        </span>
                        {!p.builtin && (
                          <button
                            onClick={(e) => {
                              e.stopPropagation()
                              onDeleteProfile(p.id)
                            }}
                            className="p-1 rounded text-slate-400 hover:text-rose-600 hover:bg-rose-50 cursor-pointer"
                            title="删除配置"
                          >
                            <Trash2 className="w-3 h-3" />
                          </button>
                        )}
                      </div>
                    </div>
                  )
                })}
              </div>

              {/* Active profile full editor */}
              {activeProfile && (
                <div className="rounded-xl bg-white border border-[#E4E9F0] p-3.5 space-y-3">
                  <div className="flex items-center justify-between text-[11px] font-medium text-slate-500">
                    <span>编辑当前配置</span>
                    <div className="flex items-center gap-1 bg-slate-100 p-0.5 rounded-lg">
                      {(['openai', 'ollama'] as const).map((prov) => (
                        <button
                          key={prov}
                          onClick={() => onUpdateProfile({ ...activeProfile, provider: prov })}
                          className={`px-2 py-0.5 rounded-md text-[10px] font-mono transition-colors cursor-pointer ${
                            activeProfile.provider === prov
                              ? 'bg-white text-slate-900 shadow-2xs font-semibold'
                              : 'text-slate-500 hover:text-slate-800'
                          }`}
                        >
                          {prov === 'openai' ? 'OpenAI 兼容' : 'Ollama'}
                        </button>
                      ))}
                    </div>
                  </div>

                  {/* Quick endpoint fill pills */}
                  <div className="flex flex-wrap gap-1">
                    {QUICK_ENDPOINTS.map((q) => (
                      <button
                        key={q.label}
                        onClick={() =>
                          onUpdateProfile({
                            ...activeProfile,
                            provider: q.provider,
                            base_url: q.base_url,
                            model: q.sampleModel,
                          })
                        }
                        className="text-[10px] px-2 py-0.5 rounded-full bg-[#F7F9FB] hover:bg-slate-100 border border-slate-200 text-slate-600 cursor-pointer"
                      >
                        快填：{q.label}
                      </button>
                    ))}
                  </div>

                  <div className="grid grid-cols-2 gap-2">
                    <div>
                      <label className="block text-[11px] text-slate-500 mb-1">显示名称</label>
                      <input
                        type="text"
                        value={activeProfile.label}
                        onChange={(e) => onUpdateProfile({ ...activeProfile, label: e.target.value })}
                        className="w-full px-2.5 py-1.5 text-xs rounded-lg border border-slate-200 bg-[#F7F9FB]"
                      />
                    </div>
                    <div>
                      <label className="block text-[11px] text-slate-500 mb-1">模型 ID（任意填写）</label>
                      <input
                        type="text"
                        placeholder="如 deepseek-reasoner / gpt-4o"
                        value={activeProfile.model}
                        onChange={(e) => onUpdateProfile({ ...activeProfile, model: e.target.value })}
                        className="w-full px-2.5 py-1.5 text-xs font-mono rounded-lg border border-slate-200 bg-[#F7F9FB]"
                      />
                    </div>
                  </div>

                  <div>
                    <label className="block text-[11px] text-slate-500 mb-1">API Base URL</label>
                    <input
                      type="text"
                      placeholder={activeProfile.provider === 'ollama' ? 'http://127.0.0.1:11434' : 'https://api.deepseek.com/v1'}
                      value={activeProfile.base_url}
                      onChange={(e) => onUpdateProfile({ ...activeProfile, base_url: e.target.value })}
                      className="w-full px-2.5 py-1.5 text-xs font-mono rounded-lg border border-slate-200 bg-[#F7F9FB]"
                    />
                  </div>

                  <div>
                    <div className="flex items-center justify-between gap-2 mb-1">
                      <label className="text-[11px] text-slate-500">
                        API Key（{sessionOnlyKeys ? '仅存当前会话，关闭标签即清' : '仅存本机浏览器'}）
                      </label>
                      <label className="inline-flex items-center gap-1 text-[10px] text-slate-500 cursor-pointer select-none">
                        <input
                          type="checkbox"
                          checked={sessionOnlyKeys}
                          onChange={(e) => onToggleSessionOnlyKeys(e.target.checked)}
                          className="accent-[#0B57D0] w-3 h-3"
                        />
                        仅本次会话
                      </label>
                    </div>
                    <div className="flex items-center gap-1.5">
                      <input
                        type={showKey ? 'text' : 'password'}
                        placeholder="sk-... / ak-...（本机 Ollama 可留空）"
                        value={activeProfile.api_key}
                        onChange={(e) => onUpdateProfile({ ...activeProfile, api_key: e.target.value })}
                        className="flex-1 px-2.5 py-1.5 text-xs font-mono rounded-lg border border-slate-200 bg-[#F7F9FB]"
                      />
                      <button
                        onClick={() => setShowKey((v) => !v)}
                        className="p-1.5 rounded-lg border border-slate-200 bg-[#F7F9FB] text-slate-500 hover:text-slate-800 cursor-pointer"
                        title={showKey ? '隐藏 Key' : '显示 Key'}
                      >
                        {showKey ? <EyeOff className="w-3.5 h-3.5" /> : <Eye className="w-3.5 h-3.5" />}
                      </button>
                    </div>
                  </div>

                  <div className="flex items-center justify-between gap-3">
                    <div className="flex-1">
                      <div className="flex justify-between text-[11px] text-slate-500 mb-0.5">
                        <span>采样温度</span>
                        <span className="font-mono text-slate-700">{activeProfile.temperature.toFixed(2)}</span>
                      </div>
                      <input
                        type="range"
                        min={0}
                        max={1}
                        step={0.05}
                        value={activeProfile.temperature}
                        onChange={(e) =>
                          onUpdateProfile({ ...activeProfile, temperature: Number(parseFloat(e.target.value).toFixed(2)) })
                        }
                        className="w-full accent-[#0B57D0]"
                      />
                    </div>
                    <button
                      onClick={handleDiscover}
                      disabled={discovering}
                      className="inline-flex items-center gap-1.5 px-3 py-1.5 rounded-lg bg-[#F7F9FB] hover:bg-slate-100 border border-slate-200 text-slate-700 text-[11px] font-medium cursor-pointer shrink-0"
                    >
                      {discovering ? <Loader2 className="w-3.5 h-3.5 animate-spin" /> : <RefreshCw className="w-3.5 h-3.5" />}
                      测试并拉取模型
                    </button>
                  </div>

                  {discoverResult && (
                    <div
                      className={`rounded-lg p-2.5 text-[11px] border space-y-1.5 ${
                        discoverResult.ok
                          ? 'bg-[#E6F7F5]/70 border-[#99F6E4] text-[#0F766E]'
                          : 'bg-[#FFE4E6]/70 border-[#FECDD3] text-[#BE123C]'
                      }`}
                    >
                      <div className="flex items-center gap-1.5 font-medium">
                        {discoverResult.ok && <CheckCircle2 className="w-3.5 h-3.5" />}
                        <span>
                          {discoverResult.ok
                            ? `连通成功（${discoverResult.latency_ms} ms，共发现 ${discoverResult.models.length} 个模型，点击填入）：`
                            : `探测失败：${discoverResult.error}`}
                        </span>
                      </div>
                      {discoverResult.models.length > 0 && (
                        <div className="flex flex-wrap gap-1 max-h-28 overflow-y-auto pt-0.5">
                          {discoverResult.models.map((mid) => (
                            <button
                              key={mid}
                              onClick={() => onUpdateProfile({ ...activeProfile, model: mid })}
                              className={`px-2 py-0.5 rounded font-mono text-[10px] border cursor-pointer ${
                                activeProfile.model === mid
                                  ? 'bg-[#0B57D0] text-white border-[#0B57D0]'
                                  : 'bg-white text-slate-700 border-slate-200 hover:border-[#0B57D0]'
                              }`}
                            >
                              {mid}
                            </button>
                          ))}
                        </div>
                      )}
                    </div>
                  )}
                </div>
              )}
            </section>

            {/* DesignBrief editor */}
            <section className="space-y-2.5">
              <div className="text-xs font-semibold text-slate-900 uppercase tracking-wider">
                设计任务书（DesignBrief）
              </div>
              <div className="rounded-xl bg-white border border-[#E4E9F0] p-3.5 space-y-3">
                <div>
                  <div className="flex items-center justify-between gap-2 text-xs mb-1.5">
                    <span className="text-slate-600 font-medium">钙钛矿 VBM (eV)</span>
                    <div className="flex items-center gap-1">
                      <input
                        type="number"
                        min={-6.8}
                        max={-4.5}
                        step={0.01}
                        defaultValue={brief.perovskite_vbm}
                        key={`vbm_${brief.perovskite_vbm}`}
                        onBlur={(e) => {
                          const v = parseFloat(e.target.value)
                          if (Number.isFinite(v)) {
                            onBriefChange({ ...brief, perovskite_vbm: clampNum(v, -6.8, -4.5, 2) })
                          } else {
                            e.target.value = String(brief.perovskite_vbm)
                          }
                        }}
                        onKeyDown={(e) => {
                          if (e.key === 'Enter') (e.target as HTMLInputElement).blur()
                        }}
                        className="w-20 px-2 py-0.5 text-right text-xs font-mono font-semibold text-[#0B57D0] rounded-md border border-slate-200 bg-[#F7F9FB]"
                      />
                      <span className="font-mono text-[11px] text-slate-400">eV</span>
                    </div>
                  </div>
                  <input
                    type="range"
                    min={-6.8}
                    max={-4.5}
                    step={0.01}
                    value={brief.perovskite_vbm}
                    onChange={(e) => onBriefChange({ ...brief, perovskite_vbm: clampNum(parseFloat(e.target.value), -6.8, -4.5, 2) })}
                    className="w-full accent-[#0B57D0]"
                  />
                  <div className="text-[11px] font-mono text-slate-400 mt-0.5">
                    HOMO 先中紧窗：[{(brief.perovskite_vbm + 0.01).toFixed(2)}, {(brief.perovskite_vbm + 0.10).toFixed(2)}] eV
                  </div>
                </div>

                <div className="grid grid-cols-2 gap-2.5">
                  <div>
                    <label className="block text-[11px] text-slate-500 mb-1">偶极下限 (D)</label>
                    <input
                      type="number"
                      min={0}
                      max={8}
                      step={0.2}
                      defaultValue={brief.dipole_min}
                      key={`dmin_${brief.dipole_min}`}
                      onBlur={(e) => {
                        const v = parseFloat(e.target.value)
                        if (Number.isFinite(v)) onBriefChange({ ...brief, dipole_min: clampNum(v, 0, 8, 2) })
                        else e.target.value = String(brief.dipole_min)
                      }}
                      className="w-full px-2.5 py-1.5 text-xs font-mono rounded-lg border border-slate-200 bg-[#F7F9FB]"
                    />
                  </div>
                  <div>
                    <label className="block text-[11px] text-slate-500 mb-1">偶极上限 (D)</label>
                    <input
                      type="number"
                      min={0}
                      max={10}
                      step={0.2}
                      defaultValue={brief.dipole_max}
                      key={`dmax_${brief.dipole_max}`}
                      onBlur={(e) => {
                        const v = parseFloat(e.target.value)
                        if (Number.isFinite(v)) onBriefChange({ ...brief, dipole_max: clampNum(v, 0, 10, 2) })
                        else e.target.value = String(brief.dipole_max)
                      }}
                      className="w-full px-2.5 py-1.5 text-xs font-mono rounded-lg border border-slate-200 bg-[#F7F9FB]"
                    />
                  </div>
                </div>

                <div className="grid grid-cols-2 gap-2.5">
                  <div>
                    <label className="block text-[11px] text-slate-500 mb-1">logP 下限</label>
                    <input
                      type="number"
                      min={-2}
                      max={8}
                      step={0.2}
                      defaultValue={brief.logp_min}
                      key={`lpmin_${brief.logp_min}`}
                      onBlur={(e) => {
                        const v = parseFloat(e.target.value)
                        if (Number.isFinite(v)) onBriefChange({ ...brief, logp_min: clampNum(v, -2, 8, 2) })
                        else e.target.value = String(brief.logp_min)
                      }}
                      className="w-full px-2.5 py-1.5 text-xs font-mono rounded-lg border border-slate-200 bg-[#F7F9FB]"
                    />
                  </div>
                  <div>
                    <label className="block text-[11px] text-slate-500 mb-1">logP 上限</label>
                    <input
                      type="number"
                      min={-1}
                      max={10}
                      step={0.2}
                      defaultValue={brief.logp_max}
                      key={`lpmax_${brief.logp_max}`}
                      onBlur={(e) => {
                        const v = parseFloat(e.target.value)
                        if (Number.isFinite(v)) onBriefChange({ ...brief, logp_max: clampNum(v, -1, 10, 2) })
                        else e.target.value = String(brief.logp_max)
                      }}
                      className="w-full px-2.5 py-1.5 text-xs font-mono rounded-lg border border-slate-200 bg-[#F7F9FB]"
                    />
                  </div>
                </div>

                <div className="grid grid-cols-2 gap-2.5">
                  <div>
                    <label className="block text-[11px] text-slate-500 mb-1">锚定基团</label>
                    <select
                      value={brief.anchor}
                      onChange={(e) => onBriefChange({ ...brief, anchor: e.target.value as AnchorType })}
                      className="w-full px-2.5 py-1.5 text-xs rounded-lg border border-slate-200 bg-[#F7F9FB]"
                    >
                      <option value="phosphonic">膦酸 (-PO3H2)</option>
                      <option value="carboxylic">羧酸 (-COOH)</option>
                      <option value="any">不限（膦酸/羧酸）</option>
                    </select>
                  </div>
                  <div>
                    <label className="block text-[11px] text-slate-500 mb-1">SA 易合成线</label>
                    <input
                      type="number"
                      step={0.1}
                      min={1.5}
                      max={5.0}
                      defaultValue={brief.sa_max}
                      key={`sa_${brief.sa_max}`}
                      onBlur={(e) => {
                        const v = parseFloat(e.target.value)
                        if (Number.isFinite(v)) onBriefChange({ ...brief, sa_max: clampNum(v, 1.5, 5.0, 2) })
                        else e.target.value = String(brief.sa_max)
                      }}
                      className="w-full px-2.5 py-1.5 text-xs font-mono rounded-lg border border-slate-200 bg-[#F7F9FB]"
                    />
                  </div>
                </div>
              </div>
            </section>
          </div>
        )}
      </div>
    </aside>
  )
}
