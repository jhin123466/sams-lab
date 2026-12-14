import React, { useState } from 'react'
import { BookOpen, ChevronDown, ChevronRight, ExternalLink, Quote } from 'lucide-react'
import type { MechanismMatch } from '../types'

interface Props {
  matches: MechanismMatch[]
  latencyMs?: number
  totalCorpus?: number
  notice?: string
}

const basisStyle = (basis: string) => {
  if (basis === 'this_work_measured' || basis === 'this_work_calculated') {
    return 'bg-[#E6F7F5] text-[#0F766E] border-[#99F6E4]'
  }
  if (basis === 'author_derived' || basis === 'figure_read') {
    return 'bg-[#EFF6FF] text-[#1D4ED8] border-[#BFDBFE]'
  }
  return 'bg-[#FEF3C7] text-[#B45309] border-[#FDE68A]'
}

export const MechanismCard: React.FC<Props> = ({ matches, latencyMs, totalCorpus, notice }) => {
  const [openQuote, setOpenQuote] = useState<Record<string, boolean>>({})

  if (!matches.length) {
    return (
      <div className="rounded-xl border border-[#E4E9F0] bg-white p-3.5 text-xs text-slate-500">
        {notice || '未在 440 篇文献机理库中检索到匹配条目。'}
      </div>
    )
  }

  return (
    <div className="rounded-xl border border-[#E4E9F0] bg-white overflow-hidden shadow-[0_1px_2px_rgba(15,23,42,0.03)]">
      <div className="px-3.5 py-2 border-b border-slate-100 bg-[#FAFCFE] flex items-center justify-between gap-2 text-[11px]">
        <div className="flex items-center gap-1.5 font-medium text-slate-700">
          <BookOpen className="w-3.5 h-3.5 text-[#0B57D0]" />
          <span>文献机理证据（440 篇 · {totalCorpus ?? 2766} 条）</span>
        </div>
        <div className="flex items-center gap-2 text-slate-400 font-mono">
          {notice && <span className="text-[#0B57D0]">{notice}</span>}
          {latencyMs !== undefined && <span>{latencyMs.toFixed(1)} ms</span>}
        </div>
      </div>

      <div className="divide-y divide-slate-100">
        {matches.map((m) => {
          const isOpen = !!openQuote[m.id]
          const doiUrl = m.doi ? `https://doi.org/${m.doi}` : ''
          return (
            <div key={m.id} className="p-3 space-y-1.5 hover:bg-[#FAFCFE]/60 transition-colors">
              <div className="flex items-center justify-between gap-2 flex-wrap">
                <div className="flex items-center gap-1.5 min-w-0 flex-wrap">
                  <span className="inline-flex items-center justify-center w-4 h-4 rounded bg-slate-900 text-white font-mono text-[10px] font-semibold shrink-0">
                    {m.rank}
                  </span>
                  <span className="text-[11px] font-mono font-semibold text-slate-800">{m.paper_id}</span>
                  {m.entities.slice(0, 3).map((e) => (
                    <span
                      key={e}
                      className="text-[10px] font-mono px-1.5 py-0.5 rounded bg-slate-100 text-slate-700"
                    >
                      {e}
                    </span>
                  ))}
                  <span className="text-[10px] px-1.5 py-0.5 rounded bg-slate-50 text-slate-500 border border-slate-200/70">
                    {m.claim_type_cn}
                  </span>
                </div>
                <div className="flex items-center gap-1.5 shrink-0">
                  <span className={`text-[10px] font-medium px-1.5 py-0.5 rounded border ${basisStyle(m.basis)}`}>
                    {m.basis_cn}
                  </span>
                  {doiUrl && (
                    <a
                      href={doiUrl}
                      target="_blank"
                      rel="noreferrer"
                      className="inline-flex items-center gap-0.5 text-[10px] font-mono text-[#0B57D0] hover:underline"
                      title={m.title}
                    >
                      DOI
                      <ExternalLink className="w-2.5 h-2.5" />
                    </a>
                  )}
                </div>
              </div>

              <div className="text-[12.5px] text-slate-800 leading-relaxed">{m.claim}</div>

              <div className="flex items-center justify-between gap-2 text-[10.5px] text-slate-400">
                <span className="truncate font-mono" title={m.title}>
                  {m.doi}
                  {m.locator ? ` · ${m.locator}` : ''}
                </span>
                {m.quote && (
                  <button
                    onClick={() => setOpenQuote((prev) => ({ ...prev, [m.id]: !prev[m.id] }))}
                    className="inline-flex items-center gap-0.5 text-slate-500 hover:text-slate-800 shrink-0 cursor-pointer"
                  >
                    <Quote className="w-3 h-3" />
                    原文
                    {isOpen ? <ChevronDown className="w-3 h-3" /> : <ChevronRight className="w-3 h-3" />}
                  </button>
                )}
              </div>

              {isOpen && m.quote && (
                <div className="mt-1 rounded-lg bg-[#F7F9FB] border border-slate-200/80 px-2.5 py-2 text-[11px] text-slate-600 leading-relaxed italic">
                  “{m.quote}”
                  {m.system_context && (
                    <div className="not-italic font-mono text-[10px] text-slate-400 mt-1">
                      体系：{m.system_context}
                    </div>
                  )}
                </div>
              )}
            </div>
          )
        })}
      </div>
    </div>
  )
}
