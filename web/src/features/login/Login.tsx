import { Eye, EyeOff } from 'lucide-react'
import scene from '../../assets/shot.svg'
import './login.css'
import { useState } from 'react'
import { api } from '../../api/client'
import { BrandMark, PRODUCT_NAME, PRODUCT_TAGLINE } from '../../ui/Brand'

export function Login() {
  const [visible, setVisible] = useState(false)
  const [pw, setPw] = useState('')
  const [err, setErr] = useState('')
  const [busy, setBusy] = useState(false)
  const submit = async (e: React.FormEvent) => {
    e.preventDefault()
    if (!pw || busy) return
    setBusy(true); setErr('')
    try {
      await api.login(pw)
      const view = new URLSearchParams(location.hash.slice('#login?'.length))
      const target = view.has('monitor') ? '#' + new URLSearchParams({ monitor: view.get('monitor')! }) : ''
      history.replaceState(null, '', location.pathname + location.search + target)
      location.reload()
    } catch (error) {
      setErr(error instanceof Error ? error.message : '连不上服务')
    }
    setBusy(false)
  }
  return (
    <main className="login">
      <div className="login-panel">
        <div className="login-shot">
          <img src={scene} alt="" />
          <p>{PRODUCT_TAGLINE}</p>
        </div>
        <form className="login-card" onSubmit={submit}>
          <BrandMark large />
          <h1>{PRODUCT_NAME}</h1>
          <label htmlFor="password">工作台访问密码</label>
          <div className="login-password">
            <input id="password" type={visible ? 'text' : 'password'} autoFocus value={pw}
              onChange={e => setPw(e.target.value)} placeholder="访问密码" aria-label="访问密码" autoComplete="current-password" />
            <button type="button" className="iconbtn" onClick={() => setVisible(!visible)} aria-label={visible ? '隐藏密码' : '显示密码'}>
              {visible ? <EyeOff size={17} /> : <Eye size={17} />}
            </button>
          </div>
          {err && <span className="bad-text" role="alert">{err}</span>}
          <button className="btn primary go" disabled={busy || !pw}>{busy ? '正在登录…' : '进入工作台'}</button>
          {__MOCK__ && <small className="dim">演示模式，输入任意密码即可体验。</small>}
        </form>
      </div>
    </main>
  )
}
