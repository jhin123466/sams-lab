import React from 'react'
import ReactDOM from 'react-dom/client'
import App from './App'
import './index.css'

class ErrorBoundary extends React.Component<
  { children: React.ReactNode },
  { hasError: boolean; message: string }
> {
  constructor(props: { children: React.ReactNode }) {
    super(props)
    this.state = { hasError: false, message: '' }
  }

  static getDerivedStateFromError(error: Error) {
    return { hasError: true, message: error?.message || '界面渲染异常' }
  }

  render() {
    if (this.state.hasError) {
      return (
        <div className="min-h-screen flex items-center justify-center bg-[#F7F9FB] p-6">
          <div className="max-w-md w-full rounded-2xl bg-white border border-[#FECDD3] p-6 space-y-3 shadow-sm">
            <div className="text-sm font-semibold text-[#BE123C]">SAMs Lab 界面渲染遇到异常</div>
            <div className="text-xs font-mono text-slate-600 break-all bg-slate-50 rounded-lg p-2.5 border border-slate-200">
              {this.state.message}
            </div>
            <div className="flex items-center gap-2 pt-1">
              <button
                onClick={() => window.location.reload()}
                className="px-3 py-1.5 rounded-lg bg-[#0B57D0] text-white text-xs font-medium cursor-pointer"
              >
                刷新页面
              </button>
              <button
                onClick={() => {
                  try {
                    localStorage.removeItem('sams_messages_v1')
                  } catch {
                    // ignore
                  }
                  window.location.reload()
                }}
                className="px-3 py-1.5 rounded-lg bg-white border border-slate-200 text-slate-700 text-xs font-medium cursor-pointer"
              >
                重置当前会话并刷新
              </button>
            </div>
          </div>
        </div>
      )
    }
    return this.props.children
  }
}

ReactDOM.createRoot(document.getElementById('root')!).render(
  <React.StrictMode>
    <ErrorBoundary>
      <App />
    </ErrorBoundary>
  </React.StrictMode>,
)
