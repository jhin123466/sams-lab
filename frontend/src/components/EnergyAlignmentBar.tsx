import React from 'react'

interface Props {
  vbm: number
  homo: number | null
}

/**
 * Signature visual element: precision energy-level alignment ruler
 * showing Perovskite VBM, the [VBM+0.01, VBM+0.10] barrier-free window,
 * and the molecule's exact HOMO pin.
 */
export const EnergyAlignmentBar: React.FC<Props> = ({ vbm, homo }) => {
  const minE = vbm - 0.30
  const maxE = vbm + 0.40
  const span = maxE - minE
  const pct = (e: number) => Math.max(2, Math.min(98, ((e - minE) / span) * 100))

  const vbmPct = pct(vbm)
  const idealStart = pct(vbm + 0.01)
  const idealEnd = pct(vbm + 0.10)
  const hasHomo = homo != null && Number.isFinite(homo)
  const homoPct = hasHomo ? pct(homo) : null
  const delta = hasHomo ? homo - vbm : null

  const dotColor =
    delta === null
      ? 'bg-slate-300'
      : delta >= 0.01 && delta <= 0.10
        ? 'bg-[#0F766E] ring-4 ring-[#0F766E]/20'
        : delta < 0.01
          ? 'bg-[#BE123C] ring-4 ring-[#BE123C]/20'
          : 'bg-[#B45309] ring-4 ring-[#B45309]/20'

  return (
    <div className="space-y-1.5">
      <div className="flex items-center justify-between text-[11px] text-slate-500 font-mono">
        <span>VBM {vbm.toFixed(2)} eV</span>
        <span>
          {delta !== null ? (
            <span
              className={
                delta >= 0.01 && delta <= 0.10
                  ? 'text-[#0F766E] font-medium'
                  : delta < 0.01
                    ? 'text-[#BE123C] font-medium'
                    : 'text-[#B45309] font-medium'
              }
            >
              ΔE {delta >= 0 ? '+' : ''}
              {delta.toFixed(2)} eV
            </span>
          ) : (
            'HOMO 待测'
          )}
        </span>
      </div>
      <div className="relative h-2.5 w-full rounded-full bg-slate-100 overflow-visible border border-slate-200/80">
        {/* Extraction barrier zone (< VBM + 0.01) */}
        <div
          className="absolute inset-y-0 left-0 rounded-l-full bg-[#FFE4E6]/85"
          style={{ width: `${idealStart}%` }}
        />
        {/* Ideal alignment plateau [VBM+0.01, VBM+0.10] */}
        <div
          className="absolute inset-y-0 bg-[#CCFBF1]"
          style={{ left: `${idealStart}%`, width: `${Math.max(4, idealEnd - idealStart)}%` }}
        />
        {/* Perovskite VBM hairline */}
        <div
          className="absolute -top-0.5 -bottom-0.5 w-[1.5px] bg-slate-600/80"
          style={{ left: `${vbmPct}%` }}
          title={`钙钛矿 VBM: ${vbm.toFixed(2)} eV`}
        />
        {/* Molecule HOMO pin */}
        {homoPct !== null && (
          <div
            className={`absolute top-1/2 -translate-y-1/2 -translate-x-1/2 w-2.5 h-2.5 rounded-full transition-all ${dotColor}`}
            style={{ left: `${homoPct}%` }}
            title={`分子 HOMO: ${homo?.toFixed(3)} eV`}
          />
        )}
      </div>
    </div>
  )
}
