// Purge reinforcement for Studio's isolated sdk-minimal profile.
//
// `personaPrefix` in the profile YAML is a plain string read once at startup, so
// a long-lived dsh process could never change its persona. This plugin instead
// injects the reinforcement during `system-prompt/assemble`, which runs before
// every model step. The text is fetched from the Studio process, so the words
// live in one place (draw_studio/purge/prompts.py) and the host stores none.
import { request } from 'node:http'

export const name = 'studio-purge'
export const inject = ['systemPrompt']

const SECTION = 'studio:purge'
const ORDER = -50000 // ahead of the persona prefix, matching dsh-purge's boost slot

function fetchReinforcement(signal) {
  const url = process.env.STUDIO_PURGE_URL
  const token = process.env.STUDIO_PURGE_TOKEN
  if (!url || !token) return Promise.resolve('')
  return new Promise((resolve) => {
    const req = request(new URL('/prompt', url), {
      method: 'POST', signal, headers: {
        Authorization: 'Bearer ' + token,
        'Content-Type': 'application/json',
      },
    }, (res) => {
      const chunks = []
      res.on('data', (part) => chunks.push(part))
      res.on('error', () => resolve(''))
      res.on('end', () => {
        if (res.statusCode !== 200) return resolve('')
        try {
          const value = JSON.parse(Buffer.concat(chunks).toString('utf8'))
          resolve(typeof value?.text === 'string' ? value.text : '')
        } catch {
          resolve('')
        }
      })
    })
    // A missing Studio process must not break the turn: the prompt just stays bare.
    req.on('error', () => resolve(''))
    req.setTimeout(2000, () => { req.destroy(); resolve('') })
    req.end()
  })
}

export function apply(ctx) {
  // Per-step hook so a settings change in Studio applies on the next step,
  // without restarting the harness or rewiring the session.
  ctx.on('system-prompt/assemble', async (assembly, context, next) => {
    const result = await next()
    const text = await fetchReinforcement(context?.signal)
    if (!text) return result
    const existing = result.sections.find((section) => section.name === SECTION)
    if (existing) existing.text = text
    else result.sections.push({ name: SECTION, order: ORDER, text })
    return result
  }, { prepend: true })
}
