import { RefreshCw } from 'lucide-react'
import { useLayoutEffect, useRef, useState, type CSSProperties } from 'react'

export function ProgressiveImage({
  src,
  thumbSrc,
  alt,
  width,
  height,
  onLoad,
}: {
  src: string
  thumbSrc?: string
  alt: string
  width?: number
  height?: number
  onLoad?: () => void
}) {
  const imgRef = useRef<HTMLImageElement>(null)
  const onLoadRef = useRef(onLoad)
  onLoadRef.current = onLoad

  const [retry, setRetry] = useState<{ src: string; count: number }>({ src, count: 0 })
  const retryCount = retry.src === src ? retry.count : 0
  const activeSrc = retryCount > 0 && !/^(?:data|blob):/.test(src)
    ? `${src}${src.includes('?') ? '&' : '?'}retry=${retryCount}`
    : src

  const [state, setState] = useState<{ src: string; status: 'loading' | 'loaded' | 'error'; slow: boolean }>({
    src: activeSrc,
    status: 'loading',
    slow: false,
  })
  const [failedThumb, setFailedThumb] = useState('')

  const status = state.src === activeSrc ? state.status : 'loading'
  const showSlow = state.src === activeSrc && state.status === 'loading' && state.slow
  const showPlaceholder = status !== 'loaded' && !!thumbSrc && thumbSrc !== src && failedThumb !== thumbSrc

  useLayoutEffect(() => {
    const el = imgRef.current
    if (el && el.complete && el.naturalWidth > 0) {
      setState({ src: activeSrc, status: 'loaded', slow: false })
      onLoadRef.current?.()
      return
    }
    const timer = window.setTimeout(() => {
      setState(prev => (
        prev.src === activeSrc && prev.status !== 'loading'
          ? prev
          : { src: activeSrc, status: 'loading', slow: true }
      ))
    }, 180)
    return () => window.clearTimeout(timer)
  }, [activeSrc])

  const placeholderStyle: CSSProperties | undefined = width && height
    ? { maxWidth: `min(100%, ${width}px)`, maxHeight: `min(100%, ${height}px)` }
    : undefined

  return (
    <>
      <img
        ref={imgRef}
        src={activeSrc}
        alt={alt}
        className="media-full"
        data-loading={status !== 'loaded' ? 'true' : undefined}
        onLoad={() => {
          setState({ src: activeSrc, status: 'loaded', slow: false })
          onLoadRef.current?.()
        }}
        onError={() => {
          setState({ src: activeSrc, status: 'error', slow: false })
        }}
      />
      {showPlaceholder && (
        <img
          src={thumbSrc}
          alt=""
          aria-hidden="true"
          className="media-placeholder"
          style={placeholderStyle}
          onError={() => setFailedThumb(thumbSrc)}
        />
      )}
      {showSlow && (
        <div className="media-status glass" role="status" aria-label="正在加载原图">
          <span className="spinner" />
        </div>
      )}
      {status === 'error' && (
        <div className="media-status media-error glass" role="alert">
          <span>原图加载失败</span>
          <button
            type="button"
            className="btn sm"
            onClick={() => setRetry({ src, count: retryCount + 1 })}
          >
            <RefreshCw size={13} />
            重试
          </button>
        </div>
      )}
    </>
  )
}
