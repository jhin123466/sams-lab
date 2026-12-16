import React, { useEffect, useRef, useState } from 'react'
import { Box, Download, Eye, EyeOff, Loader2, RotateCcw, X } from 'lucide-react'
import { fetchMol3D, type Mol3DResponse } from '../api'
import type { MoleculeItem } from '../types'

interface Props {
  item: MoleculeItem | null
  onClose: () => void
}

type RenderStyle = 'ballstick' | 'stick' | 'surface'

export const Mol3DModal: React.FC<Props> = ({ item, onClose }) => {
  const hostRef = useRef<HTMLDivElement | null>(null)
  const viewerRef = useRef<any>(null)
  const threeDmolRef = useRef<any>(null)

  const [loading, setLoading] = useState(false)
  const [error, setError] = useState<string | null>(null)
  const [data, setData] = useState<Mol3DResponse | null>(null)
  const [style, setStyle] = useState<RenderStyle>('ballstick')
  const [showH, setShowH] = useState(true)

  useEffect(() => {
    if (!item) return
    const onKey = (e: KeyboardEvent) => {
      if (e.key === 'Escape') onClose()
    }
    window.addEventListener('keydown', onKey)
    return () => window.removeEventListener('keydown', onKey)
  }, [item, onClose])

  useEffect(() => {
    if (!item) {
      setData(null)
      setError(null)
      return
    }
    let cancelled = false
    setLoading(true)
    setError(null)
    setData(null)

    const title = item.name ? `${item.name} · ${item.core}` : item.core
    fetchMol3D(item.smiles, title)
      .then((res) => {
        if (cancelled) return
        if (res.error || !res.sdf) {
          setError(res.error || '未能生成 3D 构象')
        } else {
          setData(res)
        }
      })
      .catch((err) => {
        if (!cancelled) setError((err as Error).message || '请求 3D 构象失败')
      })
      .finally(() => {
        if (!cancelled) setLoading(false)
      })

    return () => {
      cancelled = true
    }
  }, [item])

  const applyRenderStyle = (viewer: any, $3Dmol: any, mode: RenderStyle, includeH: boolean) => {
    if (!viewer) return
    viewer.removeAllSurfaces()
    viewer.setStyle({}, {})

    const sel = includeH ? {} : { elem: 'H', invert: true }
    if (mode === 'stick') {
      viewer.setStyle(sel, {
        stick: { radius: 0.16, colorscheme: 'Jmol' },
      })
    } else {
      viewer.setStyle(sel, {
        stick: { radius: 0.13, colorscheme: 'Jmol' },
        sphere: { scale: 0.24, colorscheme: 'Jmol' },
      })
    }
    if (mode === 'surface' && $3Dmol?.SurfaceType) {
      try {
        viewer.addSurface($3Dmol.SurfaceType.VDW, {
          opacity: 0.62,
          color: '#E2E8F0',
        }, sel)
      } catch {
        // ignore WebGL surface fallback
      }
    }
    viewer.render()
  }

  useEffect(() => {
    if (!data?.sdf || !hostRef.current) return
    let disposed = false
    const container = hostRef.current

    const releaseCanvas = () => {
      try {
        viewerRef.current?.clear?.()
      } catch {
        // ignore
      }
      try {
        const canvases = container.querySelectorAll('canvas')
        canvases.forEach((cv) => {
          const gl = cv.getContext('webgl2') || cv.getContext('webgl')
          gl?.getExtension('WEBGL_lose_context')?.loseContext()
        })
      } catch {
        // ignore
      }
      container.innerHTML = ''
      viewerRef.current = null
    }

    ;(async () => {
      const mod: any = await import('3dmol')
      if (disposed || !hostRef.current) return
      const $3Dmol = mod.default || mod
      threeDmolRef.current = $3Dmol
      releaseCanvas()
      const viewer = $3Dmol.createViewer(container, {
        backgroundColor: '#F7F9FB',
        antialias: true,
      })
      viewer.addModel(data.sdf, 'sdf')
      applyRenderStyle(viewer, $3Dmol, style, showH)
      viewer.zoomTo()
      viewer.zoom(0.92)
      viewer.render()
      viewerRef.current = viewer
    })().catch((err) => {
      if (!disposed) setError(`3D 引擎初始化失败：${(err as Error).message}`)
    })

    return () => {
      disposed = true
      releaseCanvas()
    }
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [data])

  useEffect(() => {
    if (viewerRef.current && threeDmolRef.current) {
      applyRenderStyle(viewerRef.current, threeDmolRef.current, style, showH)
    }
  }, [style, showH])

  if (!item) return null

  const title = item.name ? `${item.name} · ${item.core}` : item.core

  const handleReset = () => {
    if (!viewerRef.current) return
    viewerRef.current.zoomTo()
    viewerRef.current.zoom(0.92)
    viewerRef.current.render()
  }

  const handleDownloadSdf = () => {
    if (!data?.sdf) return
    const blob = new Blob([data.sdf], { type: 'chemical/x-mdl-sdfile;charset=utf-8' })
    const url = URL.createObjectURL(blob)
    const a = document.createElement('a')
    a.href = url
    a.download = `${(item.name || item.core || 'sam').replace(/[^a-zA-Z0-9_-]+/g, '_')}_3d.sdf`
    document.body.appendChild(a)
    a.click()
    a.remove()
    URL.revokeObjectURL(url)
  }

  return (
    <div
      className="fixed inset-0 z-50 flex items-center justify-center bg-slate-900/45 backdrop-blur-xs p-4"
      onClick={onClose}
    >
      <div
        className="w-full max-w-2xl rounded-2xl bg-white border border-[#E4E9F0] shadow-2xl overflow-hidden flex flex-col"
        onClick={(e) => e.stopPropagation()}
      >
        {/* Header */}
        <div className="px-4 py-3 border-b border-slate-100 bg-[#FAFCFE] flex items-center justify-between gap-3">
          <div className="flex items-center gap-2 min-w-0">
            <span className="inline-flex items-center justify-center w-7 h-7 rounded-lg bg-[#0B57D0]/10 text-[#0B57D0] shrink-0">
              <Box className="w-4 h-4" />
            </span>
            <div className="min-w-0">
              <div className="text-sm font-semibold text-slate-900 truncate">{title}</div>
              <div className="text-[11px] font-mono text-slate-400 truncate">
                {data
                  ? `${data.geom_source} 平衡构象 · ${data.n_atoms} 原子${data.cached ? ' · 命中缓存' : ''}`
                  : 'GFN2-xTB 3D 交互构象预览'}
              </div>
            </div>
          </div>
          <button
            onClick={onClose}
            className="p-1.5 rounded-lg text-slate-400 hover:text-slate-700 hover:bg-slate-100 cursor-pointer"
            aria-label="关闭 3D 预览"
          >
            <X className="w-4 h-4" />
          </button>
        </div>

        {/* Toolbar */}
        <div className="px-4 py-2 border-b border-slate-100 bg-white flex flex-wrap items-center justify-between gap-2 text-[11px]">
          <div className="flex items-center gap-1 bg-slate-100 p-0.5 rounded-lg">
            {([
              ['ballstick', '球棍'],
              ['stick', '棍状'],
              ['surface', '范德华表面'],
            ] as const).map(([k, label]) => (
              <button
                key={k}
                onClick={() => setStyle(k)}
                className={`px-2.5 py-1 rounded-md font-medium transition-colors cursor-pointer ${
                  style === k ? 'bg-white text-slate-900 shadow-2xs' : 'text-slate-500 hover:text-slate-800'
                }`}
              >
                {label}
              </button>
            ))}
          </div>

          <div className="flex items-center gap-1.5">
            <button
              onClick={() => setShowH((v) => !v)}
              className="inline-flex items-center gap-1 px-2.5 py-1 rounded-lg border border-slate-200 bg-[#F7F9FB] hover:bg-slate-100 text-slate-700 cursor-pointer"
              title="切换氢原子显隐，便于观察母核扭角与锚定链取向"
            >
              {showH ? <Eye className="w-3.5 h-3.5" /> : <EyeOff className="w-3.5 h-3.5" />}
              {showH ? '显示 H' : '隐藏 H'}
            </button>
            <button
              onClick={handleReset}
              className="inline-flex items-center gap-1 px-2.5 py-1 rounded-lg border border-slate-200 bg-[#F7F9FB] hover:bg-slate-100 text-slate-700 cursor-pointer"
            >
              <RotateCcw className="w-3.5 h-3.5" />
              重置视角
            </button>
            <button
              onClick={handleDownloadSdf}
              disabled={!data?.sdf}
              className="inline-flex items-center gap-1 px-2.5 py-1 rounded-lg bg-[#0B57D0] hover:bg-[#0947AD] disabled:opacity-40 text-white font-medium cursor-pointer"
            >
              <Download className="w-3.5 h-3.5" />
              下载 SDF
            </button>
          </div>
        </div>

        {/* 3D Canvas */}
        <div className="relative h-[400px] bg-[#F7F9FB] select-none">
          <div ref={hostRef} className="w-full h-full relative" />
          {loading && (
            <div className="absolute inset-0 flex flex-col items-center justify-center gap-2 bg-[#F7F9FB]/90 text-slate-600 text-xs">
              <Loader2 className="w-5 h-5 animate-spin text-[#0B57D0]" />
              <span>正在读取 / 优化 GFN2-xTB 3D 构象…</span>
            </div>
          )}
          {error && (
            <div className="absolute inset-0 flex items-center justify-center p-6 text-center text-xs text-rose-600 bg-rose-50/70">
              {error}
            </div>
          )}
          {!loading && !error && (
            <div className="pointer-events-none absolute bottom-2.5 left-3 px-2 py-0.5 rounded bg-white/80 border border-slate-200/80 text-[10px] text-slate-500">
              左键拖拽旋转 · 滚轮缩放 · 右键平移
            </div>
          )}
        </div>

        {/* Metrics Footer */}
        <div className="px-4 py-2.5 border-t border-slate-100 bg-[#FAFCFE] flex flex-wrap items-center justify-between gap-2 text-[11px] font-mono text-slate-600">
          <div className="flex flex-wrap items-center gap-3">
            <span>HOMO: <strong className="text-slate-900">{item.HOMO_eV?.toFixed(2) ?? '-'} eV</strong></span>
            <span>偶极: <strong className="text-slate-900">{item.dipole_D?.toFixed(2) ?? '-'} D</strong></span>
            <span>logP: <strong className="text-slate-900">{item.logP?.toFixed(2) ?? '-'}</strong></span>
            <span>SA: <strong className="text-slate-900">{item.SA?.toFixed(2) ?? '-'}</strong></span>
          </div>
          <span className="text-[10px] text-slate-400 truncate max-w-[260px]" title={item.smiles}>
            {item.smiles}
          </span>
        </div>
      </div>
    </div>
  )
}
