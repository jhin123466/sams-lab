import React from 'react'
import { AlertTriangle, Layers, Zap } from 'lucide-react'
import type { DeviceCalibrationSummary, DeviceDiagBadge, DevicePVItem } from '../types'

interface Props {
  items: DevicePVItem[]
  substrate?: string
  solver?: string
  egEv?: number
  vbmEv?: number
  calibrated?: boolean
  calibration?: DeviceCalibrationSummary | null
  note?: string
}

const diagCls = (b?: DeviceDiagBadge) => {
  if (!b || b.level === 'unknown') return 'bg-slate-100 text-slate-500 border-slate-200'
  if (b.level === 'good') return 'bg-[#E6F7F5] text-[#0F766E] border-[#99F6E4]'
  if (b.level === 'mid') return 'bg-[#EFF6FF] text-[#1D4ED8] border-[#BFDBFE]'
  return 'bg-[#FEF3C7] text-[#B45309] border-[#FDE68A]'
}

const solverLabel = (_s?: string) => '1B · 1D-PDD PDE'

export const DevicePhysicsCard: React.FC<Props> = ({
  items,
  substrate = 'ITO',
  solver = 'pdd',
  egEv,
  vbmEv,
  calibrated,
  calibration,
  note,
}) => {
  const valid = items.filter((x) => !x.error && x.device)
  const errs = items.filter((x) => x.error)

  return (
    <div className="rounded-xl border border-[#E4E9F0] bg-white overflow-hidden shadow-[0_1px_2px_rgba(15,23,42,0.03)]">
      {/* Header Bar */}
      <div className="px-3.5 py-2.5 border-b border-slate-100 bg-[#FAFCFE] flex items-center justify-between gap-2 flex-wrap text-[11px]">
        <div className="flex items-center gap-1.5 font-semibold text-slate-800">
          <Zap className="w-3.5 h-3.5 text-[#0B57D0]" />
          <span>分子 → 器件多尺度物理评估</span>
          <span className="font-mono text-[10px] px-1.5 py-0.5 rounded bg-[#EFF6FF] text-[#1D4ED8] border border-[#BFDBFE]">
            {substrate}
          </span>
          <span className="font-mono text-[10px] px-1.5 py-0.5 rounded bg-slate-100 text-slate-600 border border-slate-200">
            {solverLabel(solver)}
          </span>
          {calibrated && (
            <span className="font-mono text-[10px] px-1.5 py-0.5 rounded bg-[#E6F7F5] text-[#0F766E] border border-[#99F6E4]">
              单实验室 3参标定
            </span>
          )}
        </div>
        <div className="flex items-center gap-2 font-mono text-[10px] text-slate-500">
          {egEv !== undefined && <span>Eg {egEv.toFixed(2)} eV</span>}
          {vbmEv !== undefined && <span>VBM {vbmEv.toFixed(2)} eV</span>}
        </div>
      </div>

      {/* Optional Single-Lab LOSO Calibration Strip */}
      {calibrated && calibration && !calibration.error && (
        <div className="px-3.5 py-2 border-b border-[#99F6E4]/60 bg-[#E6F7F5]/40 flex items-center justify-between gap-2 flex-wrap text-[11px] text-[#0F766E]">
          <div className="flex items-center gap-1.5 font-medium">
            <Layers className="w-3.5 h-3.5" />
            <span>留一法外推误差 ({calibration.n_calibrated} 分子 LOSO)</span>
          </div>
          <div className="font-mono text-[10px] flex items-center gap-2.5 flex-wrap">
            <span>Voc RMSE {calibration.loso_rmse.Voc_mV} mV</span>
            <span>FF RMSE {calibration.loso_rmse.FF_pct}%</span>
            {calibration.loso_rmse.PCE_pct !== null && <span>PCE RMSE {calibration.loso_rmse.PCE_pct}%</span>}
            <span className="text-slate-500">
              (s_pin={calibration.fitted_params.s_pin}, R_s={calibration.fitted_params.R_s_ext_ohm_cm2} Ω·cm²)
            </span>
          </div>
        </div>
      )}

      {/* Errors */}
      {errs.length > 0 && (
        <div className="px-3.5 py-2 bg-[#FFE4E6]/60 border-b border-[#FECDD3] text-[11px] text-[#BE123C] space-y-0.5 font-mono">
          {errs.map((e, i) => (
            <div key={i}>
              {e.name || e.smiles.slice(0, 24)}：{e.error}
            </div>
          ))}
        </div>
      )}

      {/* Main Comparison Table */}
      {valid.length > 0 && (
        <div className="overflow-x-auto">
          <table className="w-full text-left border-collapse text-[11px]">
            <thead>
              <tr className="border-b border-slate-100 bg-slate-50/60 text-[10px] font-mono text-slate-500 uppercase">
                <th className="py-2 px-3">SAM</th>
                <th className="py-2 px-2 text-right">Voc (V)</th>
                <th className="py-2 px-2 text-right">Jsc</th>
                <th className="py-2 px-2 text-right">FF (%)</th>
                <th className="py-2 px-2 text-right">PCE (%)</th>
                <th className="py-2 px-2 text-right">HOMO_s / Φ_b / R_ct</th>
                <th className="py-2 px-3">独立界面诊断徽章 (不乘入 PCE)</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-slate-100">
              {valid.map((it) => {
                const dev = it.device!
                const ifc = it.interface
                const dg = it.diagnostics
                const isDft = (it.metric_source || '').startsWith('dft_')
                const hasBarrier = (ifc?.Phi_b_eV ?? 0) > 0.15
                return (
                  <tr key={it.smiles + it.input_index} className="hover:bg-[#FAFCFE]/80 align-top">
                    <td className="py-2.5 px-3">
                      <div className="flex items-center gap-2">
                        {it.image_url && (
                          <img
                            src={it.image_url}
                            alt={it.name}
                            className="w-11 h-8 object-contain rounded border border-slate-100 bg-white shrink-0"
                          />
                        )}
                        <div className="min-w-0">
                          <div className="flex items-center gap-1.5">
                            {it.rank && (
                              <span className="inline-flex items-center justify-center w-4 h-4 rounded bg-slate-900 text-white font-mono text-[9px] font-semibold shrink-0">
                                {it.rank}
                              </span>
                            )}
                            <span className="font-semibold text-slate-800 truncate">{it.name}</span>
                          </div>
                          <div className="mt-0.5 flex items-center gap-1 flex-wrap">
                            <span
                              className={`text-[9px] font-mono px-1 py-0.2 rounded border ${
                                isDft
                                  ? 'bg-[#E6F7F5] text-[#0F766E] border-[#99F6E4]'
                                  : 'bg-[#EFF6FF] text-[#1D4ED8] border-[#BFDBFE]'
                              }`}
                            >
                              {it.dft_source === 'explicit_input' ? 'DFT 实算覆盖' : isDft ? 'DFT 真值' : '代理预测'}
                            </span>
                            {ifc && (
                              <span className="text-[9px] font-mono text-slate-400" title="输入分子气相 HOMO / LUMO 与刚性头基轴向偶极">
                                H/L {ifc.HOMO_gas_eV.toFixed(2)}/{ifc.LUMO_gas_eV.toFixed(2)} · μ∥ {ifc.mu_head_par_D.toFixed(1)} D
                              </span>
                            )}
                          </div>
                        </div>
                      </div>
                    </td>
                    <td className="py-2.5 px-2 text-right font-mono font-semibold text-slate-900">
                      {dev.Voc_V.toFixed(3)}
                    </td>
                    <td className="py-2.5 px-2 text-right font-mono text-slate-700">
                      {dev.Jsc_mA_cm2.toFixed(2)}
                    </td>
                    <td className={`py-2.5 px-2 text-right font-mono font-medium ${hasBarrier ? 'text-[#BE123C]' : 'text-slate-800'}`}>
                      {dev.FF_pct.toFixed(1)}
                    </td>
                    <td className="py-2.5 px-2 text-right font-mono font-bold text-[#0B57D0]">
                      {dev.PCE_pct.toFixed(2)}
                    </td>
                    <td className="py-2.5 px-2 text-right font-mono text-[10px] text-slate-600 whitespace-nowrap">
                      {ifc ? (
                        <>
                          <div>{ifc.HOMO_solid_eV.toFixed(2)} eV</div>
                          <div className={hasBarrier ? 'text-[#BE123C] font-semibold' : 'text-slate-400'}>
                            Φb {ifc.Phi_b_eV.toFixed(2)} · {ifc.R_contact_ohm_cm2.toFixed(2)} Ω
                          </div>
                        </>
                      ) : (
                        '-'
                      )}
                    </td>
                    <td className="py-2.5 px-3">
                      {dg && (
                        <div className="flex flex-wrap gap-1">
                          <span className={`text-[9px] px-1.5 py-0.5 rounded border ${diagCls(dg.area_badge)}`}>
                            位阻 {dg.area_mol_A2 ?? '-'} Å² · {dg.area_badge.label}
                          </span>
                          <span className={`text-[9px] px-1.5 py-0.5 rounded border ${diagCls(dg.esp_badge)}`}>
                            顶面ESP {dg.esp_min_top_kcal ?? '-'} · {dg.esp_badge.label}
                          </span>
                          <span className={`text-[9px] px-1.5 py-0.5 rounded border ${diagCls(dg.wetting_badge)}`}>
                            润湿 {dg.dg_h2o_per_ha ?? '-'} · {dg.wetting_badge.label}
                          </span>
                        </div>
                      )}
                      {it.warnings && it.warnings.length > 0 && (
                        <div className="mt-1 space-y-0.5">
                          {it.warnings.slice(0, 2).map((w, wi) => (
                            <div key={wi} className="flex items-start gap-1 text-[10px] text-[#B45309]">
                              <AlertTriangle className="w-3 h-3 shrink-0 mt-0.5" />
                              <span>{w}</span>
                            </div>
                          ))}
                        </div>
                      )}
                    </td>
                  </tr>
                )
              })}
            </tbody>
          </table>
        </div>
      )}

      {note && (
        <div className="px-3.5 py-2 border-t border-slate-100 bg-slate-50/50 text-[10px] text-slate-500">
          {note}
        </div>
      )}
    </div>
  )
}
