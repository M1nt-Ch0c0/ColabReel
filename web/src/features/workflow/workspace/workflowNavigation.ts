export function workflowLink(runId = '', selected = '') {
  if (typeof location === 'undefined' || location.protocol === 'file:' || typeof history === 'undefined') return
  const url = new URL(location.href)
  if (runId) url.searchParams.set('workflow', runId)
  else url.searchParams.delete('workflow')
  if (selected && runId) url.searchParams.set('node', selected)
  else url.searchParams.delete('node')
  if (url.href !== location.href) history.replaceState(history.state, '', url)
}
