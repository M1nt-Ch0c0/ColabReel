import { memo } from 'react'
import Markdown, { type Components } from 'react-markdown'

const components: Components = {
  a: ({ href, children }) => href
    ? <a href={href} target="_blank" rel="noopener noreferrer">{children}</a>
    : <>{children}</>,
  img: ({ alt }) => <>{alt}</>,
}

function externalLink(url: string) {
  if (!/^https?:\/\//i.test(url)) return undefined
  try { return new URL(url).href } catch { return undefined }
}

export const ChatMarkdown = memo(function ChatMarkdown({ text }: { text: string }) {
  return <div className="agent-markdown"><Markdown skipHtml urlTransform={externalLink} components={components}>{text}</Markdown></div>
})
