import React, { useState } from 'react'
import { AlertCircle, CheckCircle2, ChevronDown, ChevronRight, FlaskConical, GitBranch } from 'lucide-react'
import type { SynthItem } from '../types'

interface Props {
  items: SynthItem[]
}

export const RetroCard: React.FC<Props> = ({ items }) => {
  const [openGraphs, setOpenGraphs] = useState<Record<string, boolean>>({})

  return (
    <div className="grid grid-cols-1 md:grid-cols-2 gap-3">
      {items.map((it, idx) => {
        if (it.error) {
          return (
            <div
              key={`${it.smiles || idx}_err`}
              className="rounded-xl bg-[#FFE4E6]/60 border border-[#FECDD3] p-3.5 text-xs text-[#BE123C] space-y-1"
            >
              <div className="font-semibold flex items-center gap-1.5">
                <AlertCircle className="w-3.5 h-3.5 shrink-0" />
                <span>合成审查失败</span>
              </div>
              <div className="font-mono text-[11px] break-all">
                {(it.smiles || `#${idx + 1}`).slice(0, 48)}：{it.error}
              </div>
            </div>
          )
        }
        const graphOpen = !!openGraphs[it.smiles]
        const hasSa = it.SA != null && Number.isFinite(it.SA)
        return (
          <div
            key={`${it.smiles}_${idx}`}
            className="rounded-xl bg-white border border-[#E4E9F0] overflow-hidden shadow-[0_1px_2px_rgba(15,23,42,0.04)]"
          >
            <div className="px-3.5 py-2 border-b border-slate-100 bg-[#FAFCFE] flex items-center justify-between gap-2">
              <div className="flex items-center gap-1.5 text-xs font-semibold text-slate-900">
                <FlaskConical className="w-3.5 h-3.5 text-[#0B57D0]" />
                <span>{it.core || 'unknown'}</span>
                {it.site && <span className="font-mono text-[11px] text-slate-500">@{it.site}</span>}
              </div>
              <span
                className={`inline-flex items-center gap-1 text-[11px] font-mono px-2 py-0.5 rounded-md border ${
                  it.sa_pass_2_5
                    ? 'bg-[#E6F7F5] text-[#0F766E] border-[#99F6E4]'
                    : 'bg-[#FFE4E6] text-[#BE123C] border-[#FECDD3]'
                }`}
              >
                {it.sa_pass_2_5 ? <CheckCircle2 className="w-3 h-3" /> : <AlertCircle className="w-3 h-3" />}
                SA {hasSa ? it.SA!.toFixed(2) : '-'}
              </span>
            </div>

            <div className="p-3 space-y-2.5">
              {it.image_url && (
                <div className="flex justify-center bg-white">
                  <img src={it.image_url} alt={it.core} className="max-h-[110px] object-contain" />
                </div>
              )}

              {/* Risk flags */}
              {it.risk_flags && it.risk_flags.length > 0 ? (
                <div className="space-y-1">
                  {it.risk_flags.map((rf, i) => (
                    <div
                      key={i}
                      className="text-[11px] px-2 py-1 rounded-md bg-[#FEF3C7] text-[#B45309] border border-[#FDE68A]"
                    >
                      {rf}
                    </div>
                  ))}
                </div>
              ) : (
                <div className="text-[11px] px-2 py-1 rounded-md bg-[#E6F7F5] text-[#0F766E] border border-[#99F6E4]/70">
                  SA 达标且未命中高危合成结构标
                </div>
              )}

              {/* Key coupling / retrosynthesis hints */}
              {it.retrosynthesis_hints && it.retrosynthesis_hints.length > 0 && (
                <div className="rounded-lg bg-[#F7F9FB] border border-slate-200/80 p-2.5 space-y-1.5">
                  <div className="text-[11px] font-medium text-slate-700 flex items-center gap-1.5">
                    <GitBranch className="w-3.5 h-3.5 text-[#0B57D0]" />
                    关键断键与偶联线索
                  </div>
                  <ul className="space-y-1 text-[11px] text-slate-600 leading-relaxed list-disc pl-4">
                    {it.retrosynthesis_hints.map((h, i) => (
                      <li key={i}>{h}</li>
                    ))}
                  </ul>
                </div>
              )}

              {/* Optional collapsible explicit molecular graph topology */}
              {it.topology_graph && (
                <div className="border border-slate-200/70 rounded-lg overflow-hidden">
                  <button
                    onClick={() => setOpenGraphs((prev) => ({ ...prev, [it.smiles]: !prev[it.smiles] }))}
                    className="w-full px-2.5 py-1.5 bg-[#FAFCFE] text-[11px] text-slate-500 hover:text-slate-800 flex items-center justify-between cursor-pointer"
                  >
                    <span>显式分子图拓扑（供模型断键推断）</span>
                    {graphOpen ? <ChevronDown className="w-3.5 h-3.5" /> : <ChevronRight className="w-3.5 h-3.5" />}
                  </button>
                  {graphOpen && (
                    <pre className="p-2 text-[10px] font-mono bg-slate-900 text-slate-200 max-h-36 overflow-auto m-0">
                      {it.topology_graph}
                    </pre>
                  )}
                </div>
              )}
            </div>
          </div>
        )
      })}
    </div>
  )
}
