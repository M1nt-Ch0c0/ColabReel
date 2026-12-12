// 离线演示用分镜，按种子绘制天际线、远山和水面倒影。
// 每张图带固定种子，刷新后保持一致，方便截图验收。

function mulberry(seed: number) {
  let s = seed >>> 0
  return () => { s = (s * 1664525 + 1013904223) >>> 0; return s / 4294967296 }
}

interface ArtOpts { w: number; h: number; seed: number; label?: string; video?: boolean }

export function makeArt({ w, h, seed, label, video }: ArtOpts): string {
  const c = document.createElement('canvas')
  const scale = Math.min(1, 720 / Math.max(w, h))
  c.width = Math.round(w * scale); c.height = Math.round(h * scale)
  const g = c.getContext('2d')!
  const rnd = mulberry(seed * 997 + 17)
  const { width, height } = c
  const city = seed % 3 === 0
  const hue = [222, 185, 345, 255, 207, 22][Math.abs(seed) % 6]
  const skyline = height * (.58 + rnd() * .16)
  const sun = width * (.25 + rnd() * .5)
  const bg = g.createLinearGradient(0, 0, 0, height)
  bg.addColorStop(0, `hsl(${hue} 52% 29%)`)
  bg.addColorStop(.38, `hsl(${hue + 14} 63% 72%)`)
  bg.addColorStop(.61, seed % 2 ? '#ffa989' : '#ffdfb2')
  bg.addColorStop(1, `hsl(${hue} 48% 20%)`)
  g.fillStyle = bg
  g.fillRect(0, 0, width, height)
  g.fillStyle = '#fff1c8'
  g.beginPath()
  g.arc(sun, skyline - height * .26, Math.min(width, height) * (.09 + rnd() * .1), 0, 2 * Math.PI)
  g.fill()
  for (let layer = 0; layer < 4; layer++) {
    const ink = `hsla(${hue + layer * 3} 47% ${46 - layer * 11}% / ${.54 + .15 * layer})`
    g.fillStyle = ink
    g.beginPath()
    g.moveTo(0, skyline)
    for (let x = 0; x < width; ) {
      const span = width * (.012 + rnd() * .057)
      const rise = Math.abs(x - sun) / width
      const y = skyline - height * ((3 - layer) * .046 + (rise * .55 + .12) * (.3 + rnd() * .7))
      g.lineTo(x, y)
      if (city) {
        g.lineTo(x + span, y)
        g.fillStyle = '#ffedbe'
        for (let i = 0; i < 14; i++) g.fillRect(x + rnd() * span, y + rnd() * (skyline - y), 2, 2)
        g.fillStyle = ink
      }
      x += span
    }
    g.lineTo(width, skyline - height * .24)
    g.lineTo(width, skyline)
    g.fill()
  }
  g.save()
  g.translate(0, skyline)
  g.scale(1, -1)
  g.globalAlpha = .58
  g.drawImage(c, 0, 0, width, skyline, 0, -skyline, width, skyline)
  g.restore()
  for (let i = 0; i < 120; i++) {
    const y = rnd() * (height - skyline)
    g.fillStyle = i % 2 ? '#ffe29b8a' : '#fff0da'
    g.fillRect(sun + (rnd() - .5) * (12 + y * .68), skyline + y, 1 + rnd() * 21, 1.3)
  }
  if (video) {
    g.fillStyle = 'rgba(0,0,0,.45)'; g.beginPath()
    const r = Math.min(c.width, c.height) * 0.09
    g.arc(c.width / 2, c.height / 2, r, 0, Math.PI * 2); g.fill()
    g.fillStyle = '#fff'; g.beginPath()
    g.moveTo(c.width / 2 - r * 0.3, c.height / 2 - r * 0.45)
    g.lineTo(c.width / 2 + r * 0.5, c.height / 2)
    g.lineTo(c.width / 2 - r * 0.3, c.height / 2 + r * 0.45); g.closePath(); g.fill()
  }
  if (label) {
    g.font = `600 ${Math.round(c.width / 28)}px ui-sans-serif`
    g.fillStyle = 'rgba(255,255,255,.85)'
    g.fillText(label, 14, c.height - 16)
  }
  return c.toDataURL('image/jpeg', 0.72)
}

export function makeThumb(src: string, max = 240): Promise<string> {
  return new Promise(resolve => {
    const img = new Image()
    img.onload = () => {
      const k = max / Math.max(img.width, img.height)
      const c = document.createElement('canvas')
      c.width = Math.round(img.width * k); c.height = Math.round(img.height * k)
      c.getContext('2d')!.drawImage(img, 0, 0, c.width, c.height)
      resolve(c.toDataURL('image/jpeg', 0.7))
    }
    img.src = src
  })
}
