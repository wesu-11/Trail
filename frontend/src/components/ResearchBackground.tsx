import { useEffect, useRef } from 'react'

/**
 * Ambient research-ecosystem background: a slowly drifting citation graph
 * (nodes, faint edges) with small signals travelling along the edges. Drawn on
 * a canvas with plain 2D primitives so it stays cheap.
 *
 * - `intensity="full"` is used on Discover; content-heavy pages use `"subtle"`.
 * - Respects `prefers-reduced-motion`: renders a single static frame.
 * - Pauses while the tab is hidden and on unmount; caps DPR and node counts.
 */

export type BackgroundIntensity = 'full' | 'subtle'

interface Node {
  x: number
  y: number
  vx: number
  vy: number
  r: number
}

interface Edge {
  a: number
  b: number
  /** Signal position along the edge (0..1) and speed, or null for a plain edge. */
  signal: { t: number; speed: number } | null
}

interface Scene {
  nodes: Node[]
  edges: Edge[]
  width: number
  height: number
}

/** Deterministic pseudo-random generator so the scene is stable per size. */
function mulberry32(seed: number): () => number {
  let a = seed
  return () => {
    a |= 0
    a = (a + 0x6d2b79f5) | 0
    let t = Math.imul(a ^ (a >>> 15), 1 | a)
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296
  }
}

function buildScene(width: number, height: number, intensity: BackgroundIntensity): Scene {
  const area = width * height
  const density = intensity === 'full' ? 1 : 0.45
  const count = Math.round(Math.max(14, Math.min(area / 26000, 64)) * density)
  const random = mulberry32(1337)
  const nodes: Node[] = []

  // Rejection sampling keeps nodes from clumping.
  for (let attempts = 0; nodes.length < count && attempts < count * 30; attempts++) {
    const x = random() * width
    const y = random() * height
    const minDist = Math.min(width, height) * 0.09
    if (nodes.every((n) => Math.hypot(n.x - x, n.y - y) > minDist)) {
      nodes.push({
        x,
        y,
        vx: (random() - 0.5) * 0.9,
        vy: (random() - 0.5) * 0.9,
        r: 1 + random() * 1.6,
      })
    }
  }

  // Connect each node to a nearby node, plus a few longer "citation" jumps.
  const edges: Edge[] = []
  const connected = new Set<number>()
  nodes.forEach((node, i) => {
    let nearest = -1
    let nearestDist = Infinity
    nodes.forEach((other, j) => {
      if (i === j) return
      const dist = Math.hypot(node.x - other.x, node.y - other.y)
      if (dist < nearestDist) {
        nearestDist = dist
        nearest = j
      }
    })
    if (nearest >= 0 && !(connected.has(i) && connected.has(nearest))) {
      connected.add(i)
      connected.add(nearest)
      edges.push({
        a: i,
        b: nearest,
        signal: random() < 0.5 ? { t: random(), speed: 0.0006 + random() * 0.0012 } : null,
      })
    }
  })
  for (let k = 0; k < Math.round(nodes.length * 0.25); k++) {
    const a = Math.floor(random() * nodes.length)
    const b = Math.floor(random() * nodes.length)
    if (a !== b) {
      edges.push({ a, b, signal: random() < 0.35 ? { t: random(), speed: 0.0004 + random() * 0.001 } : null })
    }
  }

  return { nodes, edges, width, height }
}

function draw(ctx: CanvasRenderingContext2D, scene: Scene, intensity: BackgroundIntensity) {
  const { nodes, edges, width, height } = scene
  ctx.clearRect(0, 0, width, height)

  const lineAlpha = intensity === 'full' ? 0.1 : 0.05
  const nodeAlpha = intensity === 'full' ? 0.32 : 0.16
  const signalAlpha = intensity === 'full' ? 0.38 : 0.18

  ctx.lineWidth = 1
  for (const edge of edges) {
    const a = nodes[edge.a]
    const b = nodes[edge.b]
    ctx.strokeStyle = `rgba(161, 161, 170, ${lineAlpha})`
    ctx.beginPath()
    ctx.moveTo(a.x, a.y)
    ctx.lineTo(b.x, b.y)
    ctx.stroke()

    if (edge.signal) {
      const { t } = edge.signal
      const x = a.x + (b.x - a.x) * t
      const y = a.y + (b.y - a.y) * t
      const tail = Math.max(0, t - 0.08)
      const tx = a.x + (b.x - a.x) * tail
      const ty = a.y + (b.y - a.y) * tail
      const gradient = ctx.createLinearGradient(tx, ty, x, y)
      gradient.addColorStop(0, 'rgba(165, 180, 252, 0)')
      gradient.addColorStop(1, `rgba(165, 180, 252, ${signalAlpha})`)
      ctx.strokeStyle = gradient
      ctx.beginPath()
      ctx.moveTo(tx, ty)
      ctx.lineTo(x, y)
      ctx.stroke()
    }
  }

  for (const node of nodes) {
    ctx.fillStyle = `rgba(212, 212, 216, ${nodeAlpha})`
    ctx.beginPath()
    ctx.arc(node.x, node.y, node.r, 0, Math.PI * 2)
    ctx.fill()
  }
}

export function ResearchBackground({ intensity = 'full' }: { intensity?: BackgroundIntensity }) {
  const canvasRef = useRef<HTMLCanvasElement | null>(null)

  useEffect(() => {
    const canvas = canvasRef.current
    if (!canvas) return
    const ctx = canvas.getContext('2d')
    if (!ctx) return

    const reduceMotion = window.matchMedia?.('(prefers-reduced-motion: reduce)').matches ?? false
    let scene = buildScene(canvas.clientWidth || 1, canvas.clientHeight || 1, intensity)
    let frame = 0
    let running = true

    const resize = () => {
      const dpr = Math.min(window.devicePixelRatio || 1, 2)
      const width = canvas.clientWidth || window.innerWidth
      const height = canvas.clientHeight || window.innerHeight
      canvas.width = Math.round(width * dpr)
      canvas.height = Math.round(height * dpr)
      ctx.setTransform(dpr, 0, 0, dpr, 0, 0)
      scene = buildScene(width, height, intensity)
      if (reduceMotion) draw(ctx, scene, intensity)
    }

    const step = () => {
      if (!running) return
      const { nodes, edges } = scene
      for (const node of nodes) {
        node.x += node.vx
        node.y += node.vy
        if (node.x < 0 || node.x > scene.width) node.vx *= -1
        if (node.y < 0 || node.y > scene.height) node.vy *= -1
      }
      for (const edge of edges) {
        if (!edge.signal) continue
        edge.signal.t += edge.signal.speed
        if (edge.signal.t > 1) edge.signal.t = 0
      }
      draw(ctx, scene, intensity)
      frame = window.requestAnimationFrame(step)
    }

    resize()
    window.addEventListener('resize', resize)

    const onVisibility = () => {
      if (document.hidden) {
        running = false
        window.cancelAnimationFrame(frame)
      } else if (!reduceMotion) {
        running = true
        frame = window.requestAnimationFrame(step)
      }
    }
    document.addEventListener('visibilitychange', onVisibility)

    if (reduceMotion) {
      draw(ctx, scene, intensity)
    } else {
      frame = window.requestAnimationFrame(step)
    }

    return () => {
      running = false
      window.cancelAnimationFrame(frame)
      window.removeEventListener('resize', resize)
      document.removeEventListener('visibilitychange', onVisibility)
    }
  }, [intensity])

  return (
    <div className="pointer-events-none fixed inset-0 -z-10 overflow-hidden" aria-hidden="true">
      <canvas ref={canvasRef} className="h-full w-full" data-testid="research-background" />
    </div>
  )
}
