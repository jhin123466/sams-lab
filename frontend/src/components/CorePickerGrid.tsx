import React, { useState } from 'react'
import { ArrowRight, Layers } from 'lucide-react'
import type { CoreBenchmark, SubstitutionMode } from '../types'

interface Props {
  cores: CoreBenchmark[]
  compact?: boolean
  onLaunchCore: (core: string, chainCarbons: number, mode: SubstitutionMode) => void
}

const MODE_LABELS: { id: SubstitutionMode; label: string }[] = [
  { id: 'symmetric', label: '对称双取代' },
  { id: 'mono', label: '单取代' },
  { id: 'asymmetric', label: '非对称双取代' },
]

export const CorePickerGrid: React.FC<Props> = ({ cores, compact = false, onLaunchCore }) => {
  const [selected, setSelected] = useState<string>(cores[0]?.core || 'carbazole')
  const [chainC, setChainC] = useState<number>(4)
  const [mode, setMode] = useState<SubstitutionMode>('symmetric')

  const activeCore = cores.find((c) => c.core === selected)

  return (
    <div className="space-y-3">
      <div className={`grid gap-2 ${compact ? 'grid-cols-1' : 'grid-cols-2 sm:grid-cols-3'}`}>
        {cores.map((c) => {
          const isSel = c.core === selected
          const homo = c.dft_homo_eV ?? c.est_homo_eV ?? null
          const dip = c.dft_dipole_D ?? c.est_dipole_D ?? null
          const isProxy = c.dft_homo_eV === null
          return (
            <button
              key={c.core}
              onClick={() => setSelected(c.core)}
              className={`text-left rounded-xl p-2.5 border transition-all cursor-pointer flex ${
                compact ? 'items-center gap-3' : 'flex-col gap-1.5'
              } ${
                isSel
                  ? 'bg-[#0B57D0]/[0.05] border-[#0B57D0] ring-1 ring-[#0B57D0]/30'
                  : 'bg-white border-[#E4E9F0] hover:border-slate-300'
              }`}
            >
              {c.thumb_url && (
                <img
                  src={c.thumb_url}
                  alt={c.core}
                  className={`${compact ? 'w-20 h-14' : 'w-full h-20'} object-contain bg-white rounded-lg border border-slate-100 p-1 shrink-0`}
                  loading="lazy"
                />
              )}
              <div className="min-w-0 flex-1 space-y-1">
                <div className="flex items-center justify-between gap-1">
                  <span className="text-[12px] font-semibold text-slate-900 truncate">{c.name_cn}</span>
                </div>
                <div className="flex items-center gap-1.5 flex-wrap">
                  <span className="text-[10px] font-mono px-1.5 py-0.5 rounded bg-slate-100 text-slate-600">
                    {c.geometry_class || '平面并环'}
                  </span>
                  {isProxy ? (
                    <span className="text-[10px] font-mono px-1.5 py-0.5 rounded bg-amber-50 text-amber-700 border border-amber-200/80">
                      代理估算 (待补 DFT)
                    </span>
                  ) : (
                    <span className="text-[10px] font-mono px-1.5 py-0.5 rounded bg-[#E6F7F5] text-[#0F766E]">
                      DFT
                    </span>
                  )}
                </div>
                <div className="grid grid-cols-2 gap-x-2 gap-y-0.5 font-mono text-[11px] text-slate-600 tabular-nums pt-0.5">
                  <span>HOMO {homo != null && Number.isFinite(homo) ? `${homo.toFixed(2)}` : '-'}</span>
                  <span>μ {dip != null && Number.isFinite(dip) ? `${dip.toFixed(2)}D` : '-'}</span>
                  <span>LUMO {c.dft_lumo_eV != null && Number.isFinite(c.dft_lumo_eV) ? `${c.dft_lumo_eV.toFixed(2)}` : '-'}</span>
                  <span>Gap {c.dft_gap_eV != null && Number.isFinite(c.dft_gap_eV) ? `${c.dft_gap_eV.toFixed(2)}` : '-'}</span>
                </div>
                {c.bare_sa != null && Number.isFinite(c.bare_sa) && (
                  <div className="font-mono text-[10px] text-slate-400">裸核 SA {c.bare_sa.toFixed(2)}</div>
                )}
              </div>
            </button>
          )
        })}
      </div>

      {/* Stepwise launch bar */}
      <div className="rounded-xl bg-[#F7F9FB] border border-[#E4E9F0] p-3 space-y-2.5">
        <div className="flex items-center justify-between gap-2 text-xs">
          <div className="flex items-center gap-1.5 text-slate-700 font-medium">
            <Layers className="w-3.5 h-3.5 text-[#0B57D0]" />
            已选母核：<span className="font-mono text-slate-900">{activeCore?.name_cn || selected}</span>
          </div>
          <span className="font-mono text-[11px] text-slate-400">{selected}</span>
        </div>

        <div className="flex flex-wrap items-center gap-2">
          <div className="flex items-center gap-1 bg-white border border-slate-200 rounded-lg p-0.5">
            {[2, 3, 4, 6].map((n) => (
              <button
                key={n}
                onClick={() => setChainC(n)}
                className={`px-2 py-1 text-[11px] font-mono rounded-md transition-colors cursor-pointer ${
                  chainC === n ? 'bg-slate-900 text-white' : 'text-slate-600 hover:bg-slate-100'
                }`}
              >
                {n}C
              </button>
            ))}
          </div>

          <div className="flex items-center gap-1 bg-white border border-slate-200 rounded-lg p-0.5">
            {MODE_LABELS.map((m) => (
              <button
                key={m.id}
                onClick={() => setMode(m.id)}
                className={`px-2 py-1 text-[11px] rounded-md transition-colors cursor-pointer ${
                  mode === m.id ? 'bg-[#0B57D0] text-white' : 'text-slate-600 hover:bg-slate-100'
                }`}
              >
                {m.label}
              </button>
            ))}
          </div>

          <button
            onClick={() => onLaunchCore(selected, chainC, mode)}
            className="ml-auto inline-flex items-center gap-1.5 px-3 py-1.5 rounded-lg bg-[#0B57D0] hover:bg-[#0947AD] text-white text-xs font-medium shadow-xs transition-colors cursor-pointer"
          >
            生成 10 个候选
            <ArrowRight className="w-3.5 h-3.5" />
          </button>
        </div>
      </div>
    </div>
  )
}
