import { label, type Layer, type Model } from "./model.ts"
import { overviewBands } from "./overview.ts"
import { cedSection, sharing } from "./mechanisms/flash.ts"

export type Dependency = { from: number; to: number; kind: "kv" | "index" | "candidate" }
export function backbone(m: Model) {
  const order = ["embedding", ...m.layers.map(label), "norm", "head", "logits"]
  const flow = order.slice(1).map((to, i) => ({ from: order[i], to }))
  const dependencies: Dependency[] = []
  for (const layer of m.layers) {
    const s = sharing(m, layer)
    if (!s.indexed) continue
    const link = (from: number | null, kind: Dependency["kind"]) => {
      if (from !== null && from !== layer.index) dependencies.push({ from, to: layer.index, kind })
    }
    link(s.kv, "kv")
    link(s.index, "index")
    if (s.reselect) link(s.candidate, "candidate")
  }
  return { flow, dependencies, taps: m.spark?.targets ?? [] }
}

export type Tile = { l: Layer; x: number; y: number; w: number; h: number }
export type Panorama = ReturnType<typeof overviewLayout>

// Fit whole repetitions of an alternating attention pattern when possible.
// Explicit sharing groups have priority over visual alignment.
function wrapRows(rows: Layer[][], capacity: number) {
  const layers = rows.flat()
  if (layers.some((l) => l.kv !== null || l.selection !== null)) return rows
  if (new Set(layers.map((l) => l.attention)).size > 1) {
    for (let period = 2; period <= capacity && period * 2 <= layers.length; period++) {
      if (!layers.every((l, i) => l.attention === layers[i % period].attention)) continue
      const n = capacity - (capacity % period)
      if (n >= capacity * 0.75) {
        return Array.from({ length: Math.ceil(layers.length / n) }, (_, i) =>
          layers.slice(i * n, (i + 1) * n),
        )
      }
      break
    }
  }
  const last = rows.at(-1)!,
    before = rows.at(-2)
  if (!before || last.length >= capacity / 2) return rows
  const pair = [...before, ...last],
    half = Math.ceil(pair.length / 2)
  return [...rows.slice(0, -2), pair.slice(0, half), pair.slice(half)]
}

export function overviewLayout(m: Model, available: number) {
  const compact = available < 840
  const gutter = compact ? 24 : 202
  const gap = compact ? 18 : 24
  const capacity = Math.max(2, Math.min(12, Math.floor((available - gutter + gap) / (compact ? 116 : 126))))
  const rows = overviewBands(m, capacity).map((group) => wrapRows(group.rows, capacity))
  const count = rows.reduce((n, group) => n + group.length, 0)
  const columns = Math.max(...rows.flat().map((r) => r.length))
  const w = Math.max(
    104,
    Math.min(compact ? 134 : 161, Math.floor((available - gutter - 26 + gap) / columns) - gap),
  )
  const narrowSharing = w < 136
  const h = m.candidate && narrowSharing ? 56 : compact ? 52 : count > 9 ? 38 : count > 7 ? 40 : 52
  const pitch = h + (compact ? 20 : count > 9 ? 13 : count > 7 ? 16 : 25)
  const left = compact ? Math.max(gutter, (398 - ((gap + w) * columns - gap)) / 2) : gutter,
    right = left + (gap + w) * columns - gap
  const width = Math.max(398, right + 26)
  const graph = backbone(m)
  let cursor = compact ? 106 : 70
  const bands = rows.map((group, i) => {
    if (i) cursor += compact ? 36 : 6
    const section = cedSection(m, group[0][0])
    const heading = section?.first === group[0][0].index ? section : undefined
    if (heading?.decoder) cursor += 32
    const y = cursor
    const lines = group.map((row) => {
      const line = row.map((l, j) => ({ l, x: left + w / 2 + j * (w + gap), y: cursor, w, h }))
      cursor += pitch
      return line
    })
    const layers = group.flat()
    return {
      lines,
      heading,
      y,
      first: layers[0],
      last: layers.at(-1)!,
      kinds: [...new Set(layers.map((l) => l.attention))],
    }
  })
  const tiles = bands.flatMap((b) => b.lines.flat())
  const last = tiles.at(-1)!
  const stacked = width < 940
  const tail = last.y + h / 2 + (graph.taps.length ? 61 : 47)
  const stageY = tail + (stacked ? 80 : 0)
  const draftX = stacked ? 56 : width - 491
  const out = compact || m.draft.length ? 69 : left + 51
  const taps = graph.taps.map((i) => {
    const t = tiles[i]
    return { index: i, x: t.x - w / 2 - gap * 0.62, y: t.y }
  })
  const nodes = new Map(tiles.map((tile) => [label(tile.l), tile]))
  const paths = graph.flow.map((edge) => {
    const { from, to } = edge
    let d: string
    if (from === "embedding") {
      d = `M${left + 1} 24H${left - 11}q-7 0 -7 7V${tiles[0].y - 7}q0 7 7 7H${left - 1}`
    } else if (to === "head") d = `M${out + 51} ${tail}h46`
    else if (to === "logits") d = `M${out + 193} ${tail}h44`
    else {
      const a = nodes.get(from)!
      const b = nodes.get(to)
      const start = a.x + w / 2,
        end = b ? b.x - w / 2 : out - 51,
        next = b?.y ?? tail
      if (a.y === next) d = `M${start} ${a.y}H${end - 1}`
      else {
        const turn = a.y + pitch / 2
        d = `M${start} ${a.y}h7q8 0 8 8V${turn - 7}q0 7 -7 7H${end - 10}q-7 0 -7 7V${next - 7}q0 7 7 7H${end - 1}`
      }
    }
    return { ...edge, d }
  })
  return {
    bands,
    tiles,
    paths,
    dependencies: graph.dependencies,
    width,
    height: (m.draft.length ? stageY : tail) + 49,
    left,
    right,
    last: last.y,
    tail,
    stageY,
    draftX,
    out,
    taps,
    stacked,
    compact,
    narrowSharing,
  }
}
