import React, { useState } from 'react'
import { AlertTriangle, Box, Check, Copy, Cpu, FlaskConical, Star, Wand2, Zap } from 'lucide-react'
import { copyTextSafe } from '../api'
import type { MoleculeItem } from '../types'
import { EnergyAlignmentBar } from './EnergyAlignmentBar'

interface Props {
  item: MoleculeItem
  vbm: number
  isPinned: boolean
  onTogglePin: (item: MoleculeItem) => void
  onCheckRetro: (smiles: string) => void
  onRefine: (item: MoleculeItem) => void
  onRunFastDft?: (item: MoleculeItem) => void
  onPredictDevice?: (item: MoleculeItem) => void
  onView3D?: (item: MoleculeItem) => void
}

const badgeStyle = (state?: string) => {
  if (state === 'pass') return 'bg-[#E6F7F5] text-[#0F766E] border-[#99F6E4]/80'
  if (state === 'barrier_risk' || state === 'hard') return 'bg-[#FFE4E6] text-[#BE123C] border-[#FECDD3]'
  if (state === 'too_shallow' || state === 'out_of_window' || state === 'too_hydrophobic' || state === 'too_hydrophilic') {
    return 'bg-[#FEF3C7] text-[#B45309] border-[#FDE68A]'
  }
  return 'bg-slate-100 text-slate-500 border-slate-200'
}

const statusLabel: Record<string, string> = {
  pass: '达标',
  barrier_risk: '势垒风险',
  too_shallow: '略偏浅',
  out_of_window: '窗外',
  too_hydrophobic: '过疏水',
  too_hydrophilic: '过亲水',
  hard: '偏难',
  missing: '-',
}

export const MoleculeCard: React.FC<Props> = ({
  item,
  vbm,
  isPinned,
  onTogglePin,
  onCheckRetro,
  onRefine,
  onRunFastDft,
  onPredictDevice,
  onView3D,
}) => {
  const [copied, setCopied] = useState(false)

  const handleCopy = async () => {
    const ok = await copyTextSafe(item.smiles)
    if (ok) {
      setCopied(true)
      setTimeout(() => setCopied(false), 1500)
    }
  }

  const st = item.status
  const title = item.name ? `${item.name} · ${item.core}` : item.core
  const isDft =
    item.metric_source === 'dft_B3LYP_def2SVP' ||
    item.metric_source === 'dft_B3LYP_def2TZVP' ||
    item.source === '821_dft_B3LYP_def2SVP'
  const dftBadge = item.metric_source === 'dft_B3LYP_def2TZVP' ? 'DFT TZVP' : 'DFT 真值'

  return (
    <div className="group rounded-xl bg-white border border-[#E4E9F0] shadow-[0_1px_2px_rgba(15,23,42,0.04)] hover:border-[#0B57D0]/40 hover:shadow-[0_4px_14px_rgba(15,23,42,0.06)] transition-all overflow-hidden flex flex-col">
      {/* Header */}
      <div className="px-3.5 py-2.5 border-b border-slate-100 flex items-center justify-between gap-2 bg-[#FAFCFE]">
        <div className="flex items-center gap-2 min-w-0">
          {item.rank !== undefined && (
            <span className="inline-flex items-center justify-center w-5 h-5 rounded-md bg-slate-900 text-white font-mono text-[11px] font-semibold shrink-0">
              {item.rank}
            </span>
          )}
          <span className="text-[13px] font-semibold text-slate-900 truncate" title={title}>
            {title}
          </span>
          {item.site && item.site !== '-' && (
            <span className="text-[11px] font-mono px-1.5 py-0.5 rounded bg-slate-100 text-slate-600 shrink-0">
              @{item.site}
            </span>
          )}
        </div>
        <div className="flex items-center gap-1.5 shrink-0">
          {isDft ? (
            <span
              className="text-[10px] font-mono font-medium px-1.5 py-0.5 rounded-md bg-[#E6F7F5] text-[#0F766E] border border-[#99F6E4]"
              title="统一 B3LYP 真 DFT 实算指标（非代理模型预测）"
            >
              {dftBadge}
            </span>
          ) : (
            <span
              className="text-[10px] font-mono font-medium px-1.5 py-0.5 rounded-md bg-slate-100 text-slate-600 border border-slate-200"
              title="新生成分子采用代理模型预测（tm-homo + MACE ft821），入围后建议用 B3LYP/def2-SVP 验真"
            >
              代理预测
            </span>
          )}
          {!isDft && item.homo_ood && (
            <span
              className="inline-flex items-center gap-1 text-[11px] font-medium px-1.5 py-0.5 rounded-md bg-[#FEF3C7] text-[#B45309] border border-[#FDE68A]"
              title="属于代理模型高偏差/外域取代基族，建议用 B3LYP/def2-SVP 验真"
            >
              <AlertTriangle className="w-3 h-3" />
              OOD
            </span>
          )}
          {st?.all_pass && (
            <span className="text-[11px] font-medium px-1.5 py-0.5 rounded-md bg-[#0B57D0]/10 text-[#0B57D0] border border-[#0B57D0]/25">
              全达标
            </span>
          )}
        </div>
      </div>

      {/* 2D Structure */}
      <div className="relative bg-white px-3 pt-2 pb-1 flex items-center justify-center min-h-[138px]">
        {item.image_url ? (
          <img
            src={item.image_url}
            alt={title}
            className="max-h-[134px] w-auto object-contain select-none"
            loading="lazy"
          />
        ) : (
          <div className="text-xs text-slate-400 font-mono">无 2D 结构预览</div>
        )}
        {item.source === '269_ref_self_scored' && (
          <div className="absolute top-2 right-2 flex flex-col items-end gap-1">
            <span className="text-[10px] font-mono px-1.5 py-0.5 rounded bg-slate-900/80 text-white">
              文献 · {item.n_devices ?? 0}器件
              {item.pce_best ? ` · ${item.pce_best}%` : ''}
            </span>
            {(item.above_sq_limit || (item.pce_best !== null && item.pce_best !== undefined && item.pce_best > 33.7)) && (
              <span
                className="text-[9px] font-mono px-1.5 py-0.5 rounded bg-amber-100 text-amber-800 border border-amber-300"
                title="超过单结钙钛矿 Shockley-Queisser 理论极限（33.7%），原始文献记录含叠层/多结器件数据"
              >
                叠层/超SQ限 (&gt;33.7%)
              </span>
            )}
          </div>
        )}
        {item.source === '821_dft_B3LYP_def2SVP' && (
          <span className="absolute top-2 right-2 text-[10px] font-mono px-1.5 py-0.5 rounded bg-[#0B57D0]/90 text-white">
            DFT 821 库
          </span>
        )}
      </div>

      {/* Substituent + Energy Alignment Ruler */}
      <div className="px-3.5 py-2 space-y-2.5 flex-1">
        {item.subs && item.subs !== '-' && (
          <div className="text-[11px] text-slate-500 truncate font-mono" title={item.subs}>
            取代基：{item.subs}
          </div>
        )}

        <EnergyAlignmentBar vbm={vbm} homo={item.HOMO_eV} />

        {/* 4 Physical Readouts (Zero black-box fitness!) */}
        <div className="grid grid-cols-4 gap-1.5 pt-0.5">
          <div className="rounded-lg bg-[#F7F9FB] border border-slate-200/70 px-2 py-1.5">
            <div className="text-[10px] text-slate-400 uppercase tracking-wide">HOMO</div>
            <div className="font-mono text-[12px] font-semibold text-slate-900 tabular-nums">
              {item.HOMO_eV != null && Number.isFinite(item.HOMO_eV) ? item.HOMO_eV.toFixed(2) : '-'}
            </div>
            <span className={`inline-block mt-0.5 text-[10px] px-1 rounded border ${badgeStyle(st?.homo)}`}>
              {statusLabel[st?.homo || 'missing']}
            </span>
          </div>

          <div className="rounded-lg bg-[#F7F9FB] border border-slate-200/70 px-2 py-1.5">
            <div className="text-[10px] text-slate-400 uppercase tracking-wide">偶极 D</div>
            <div className="font-mono text-[12px] font-semibold text-slate-900 tabular-nums">
              {item.dipole_D != null && Number.isFinite(item.dipole_D) ? item.dipole_D.toFixed(2) : '-'}
            </div>
            <span className={`inline-block mt-0.5 text-[10px] px-1 rounded border ${badgeStyle(st?.dipole)}`}>
              {statusLabel[st?.dipole || 'missing']}
            </span>
          </div>

          <div className="rounded-lg bg-[#F7F9FB] border border-slate-200/70 px-2 py-1.5">
            <div className="text-[10px] text-slate-400 uppercase tracking-wide">logP</div>
            <div className="font-mono text-[12px] font-semibold text-slate-900 tabular-nums">
              {item.logP != null && Number.isFinite(item.logP) ? item.logP.toFixed(2) : '-'}
            </div>
            <span className={`inline-block mt-0.5 text-[10px] px-1 rounded border ${badgeStyle(st?.logP)}`}>
              {statusLabel[st?.logP || 'missing']}
            </span>
          </div>

          <div className="rounded-lg bg-[#F7F9FB] border border-slate-200/70 px-2 py-1.5">
            <div className="text-[10px] text-slate-400 uppercase tracking-wide">SA</div>
            <div className="font-mono text-[12px] font-semibold text-slate-900 tabular-nums">
              {item.SA != null && Number.isFinite(item.SA) ? item.SA.toFixed(2) : '-'}
            </div>
            <span className={`inline-block mt-0.5 text-[10px] px-1 rounded border ${badgeStyle(st?.sa)}`}>
              {statusLabel[st?.sa || 'missing']}
            </span>
          </div>
        </div>

        {item.LUMO_eV != null && Number.isFinite(item.LUMO_eV) && (
          <div className="text-[11px] text-[#0F766E] font-mono bg-[#E6F7F5]/60 border border-[#99F6E4]/60 rounded-lg px-2 py-1 flex items-center justify-between gap-2">
            <span>
              LUMO {item.LUMO_eV.toFixed(2)} eV
              {item.gap_eV != null && Number.isFinite(item.gap_eV) ? ` · Gap ${item.gap_eV.toFixed(2)} eV` : ''}
            </span>
            <span className="text-[10px] text-[#0F766E]/80">
              {item.wall_s != null && item.wall_s > 0
                ? `PySCF ${item.wall_s}s`
                : item.from_cache || item.metric_source === 'dft_B3LYP_def2SVP'
                  ? 'DFT 真值'
                  : 'PySCF'}
            </span>
          </div>
        )}

        {item.nearest_known && (
          <div className="text-[11px] text-slate-400 truncate">
            最像文献：<span className="text-slate-600 font-mono">{item.nearest_known}</span>
          </div>
        )}
      </div>

      {/* Action Footer */}
      <div className="px-3 py-2 bg-[#FAFCFE] border-t border-slate-100 flex items-center justify-between gap-1.5">
        <button
          onClick={() => onTogglePin(item)}
          className={`inline-flex items-center gap-1 text-[11px] font-medium px-2.5 py-1 rounded-lg border transition-colors cursor-pointer ${
            isPinned
              ? 'bg-[#0B57D0] text-white border-[#0B57D0]'
              : 'bg-white text-slate-700 border-slate-200 hover:border-[#0B57D0]/50 hover:text-[#0B57D0]'
          }`}
        >
          <Star className={`w-3.5 h-3.5 ${isPinned ? 'fill-white' : ''}`} />
          {isPinned ? '已在收藏夹' : '加入收藏夹'}
        </button>

        <div className="flex items-center gap-1">
          {onView3D && (
            <button
              onClick={() => onView3D(item)}
              className="inline-flex items-center gap-1 text-[11px] font-medium px-2 py-1 rounded-lg bg-white text-slate-600 border border-slate-200 hover:border-[#0B57D0]/50 hover:text-[#0B57D0] transition-colors cursor-pointer"
              title="打开交互式 GFN2-xTB 3D 构象预览"
            >
              <Box className="w-3.5 h-3.5" />
              3D
            </button>
          )}
          {onPredictDevice && (
            <button
              onClick={() => onPredictDevice(item)}
              className="inline-flex items-center gap-1 text-[11px] font-medium px-2 py-1 rounded-lg bg-[#EFF6FF] text-[#1D4ED8] border border-[#BFDBFE] hover:bg-[#DBEAFE] transition-colors cursor-pointer"
              title="运行分子 → 器件多尺度物理评估（1D-PDD PDE + 界面诊断徽章）"
            >
              <Zap className="w-3.5 h-3.5" />
              器件
            </button>
          )}
          {!isDft && onRunFastDft && (
            <button
              onClick={() => onRunFastDft(item)}
              className="inline-flex items-center gap-1 text-[11px] font-medium px-2 py-1 rounded-lg bg-[#E6F7F5] text-[#0F766E] border border-[#99F6E4] hover:bg-[#CCFBF1] transition-colors cursor-pointer"
              title="使用本机 PySCF (RI-B3LYP/def2-SVP) 执行快速真 DFT 验真"
            >
              <Cpu className="w-3.5 h-3.5" />
              DFT验真
            </button>
          )}
          <button
            onClick={() => onRefine(item)}
            className="inline-flex items-center gap-1 text-[11px] font-medium px-2 py-1 rounded-lg bg-white text-slate-600 border border-slate-200 hover:border-[#0B57D0]/50 hover:text-[#0B57D0] transition-colors cursor-pointer"
            title="基于此分子微调取代基或位点"
          >
            <Wand2 className="w-3.5 h-3.5" />
            微调
          </button>
          <button
            onClick={() => onCheckRetro(item.smiles)}
            className="inline-flex items-center gap-1 text-[11px] font-medium px-2 py-1 rounded-lg bg-white text-slate-600 border border-slate-200 hover:border-slate-300 hover:text-slate-900 transition-colors cursor-pointer"
            title="显式图拓扑与合成可行性审查"
          >
            <FlaskConical className="w-3.5 h-3.5" />
            合成
          </button>
          <button
            onClick={handleCopy}
            className="inline-flex items-center gap-1 text-[11px] px-2 py-1 rounded-lg bg-white text-slate-500 border border-slate-200 hover:text-slate-900 transition-colors cursor-pointer"
            title="复制 SMILES"
          >
            {copied ? <Check className="w-3.5 h-3.5 text-[#0F766E]" /> : <Copy className="w-3.5 h-3.5" />}
          </button>
        </div>
      </div>
    </div>
  )
}
