import { range, type Model, type Layer, inLoop, attnRes } from "./model.ts"
import type { Tile } from "./panorama.ts"

export type Focus = "all" | "closed" | number | null
type Region = { label: string; start: number; end: number; kind: "once" | "loop" | "block" }

// Physical layer ranges are half-open. Repetition changes execution, not ownership.
export function regions(m: Model): Region[] {
  if (m.loop) {
    const { start, length } = m.loop,
      end = start + length
    return [
      { label: "Prelude", start: 0, end: start, kind: "once" },
      { label: "Loop", start, end, kind: "loop" },
      { label: "Coda", start: end, end: m.layers.length, kind: "once" },
    ]
  }
  if (m.kimi) {
    const size = m.kimi.block
    return range(Math.ceil(m.layers.length / size)).map((i) => ({
      label: "B" + i,
      start: size * i,
      end: Math.min(m.layers.length, size * (i + 1)),
      kind: "block",
    }))
  }
  return []
}

export function parseFocus(m: Model, value: string | null): Focus {
  if (!value || !regions(m).length) return null
  if (value === "all" || value === "closed") return value
  return /^\d+$/.test(value) && Number(value) < m.layers.length ? Number(value) : null
}

export function executionSlots(m: Model, l: Layer) {
  const loop = m.loop
  if (!loop || l.index < loop.start) return [l.index]
  if (!inLoop(m, l)) return [l.index + loop.length * (loop.cycles - 1)]
  return range(loop.cycles).map((i) => l.index + i * loop.length)
}

export function residualSources(m: Model, l: Layer, ffn: boolean) {
  const { blocks, boundary } = attnRes(m, l, ffn)
  if (!blocks) return ["Embedding"]
  return [
    "Embedding",
    ...range(blocks - 1).map((i) => "B" + i),
    `B${blocks - 1} ${boundary ? "完整前缀" : "当前前缀"}`,
  ]
}

function balancedColumns(count: number, limit: number) {
  return Math.ceil(count / Math.ceil(count / limit))
}

export function regionLayout(m: Model, available: number, focus: Focus) {
  const groups = regions(m)
  if (!groups.length || focus === "all") return
  const index = typeof focus === "number" ? focus : (m.loop?.start ?? 1)
  const active = focus === "closed" ? undefined : groups.find((r) => index >= r.start && index < r.end)
  const width = Math.max(385, Math.min(1200, Math.floor(available)))
  const stacked = width < 880,
    small = width < 600
  const inlineOutput = width >= (m.loop ? 960 : 850)
  const endSpace = inlineOutput ? 280 : 24
  const blockPitchWidth = width - 112 - endSpace
  const groupCols = m.loop ? 3 : balancedColumns(groups.length, Math.max(2, Math.floor(blockPitchWidth / 99)))
  const groupRows = Math.ceil(groups.length / groupCols)
  const groupPitch = 88
  const loopY = width < 640 ? 96 : 60
  const top = m.loop
    ? loopY + (inlineOutput ? 82 : 168)
    : (groupRows - 1) * groupPitch + (inlineOutput ? 92 : 170)
  const layers = active ? m.layers.slice(active.start, active.end) : []
  const limit = Math.max(2, Math.floor((width - 16) / 129))
  const capacity = active?.kind === "block" ? balancedColumns(layers.length, limit) : limit
  // Prefer complete index groups. A narrow screen may split a group but never changes its source.
  const runs: Layer[][] = []
  for (const l of layers) {
    const last = runs.at(-1)
    if (last && l.selection !== null && last[0].selection === l.selection) last.push(l)
    else runs.push([l])
  }
  const rows: Layer[][] = []
  for (const group of runs) {
    let row = rows.at(-1)
    if (!row || row.length + group.length > capacity) {
      row = []
      rows.push(row)
    }
    for (const l of group) {
      if (row.length === capacity) {
        row = []
        rows.push(row)
      }
      row.push(l)
    }
  }
  const cols = Math.max(1, ...rows.map((r) => r.length))
  const gap = 20,
    w = Math.min(162, (width - 48 + gap) / cols - gap)
  const left = (width - (w + gap) * cols + gap) / 2
  const pitch = stacked ? 74 : 65,
    h = stacked ? 52 : 48
  const tiles: Tile[] = rows.flatMap((row, i) =>
    row.map((l, j) => ({ l, x: left + w / 2 + (w + gap) * j, y: top + 69 + i * pitch, w, h })),
  )
  const detail = top + rows.length * pitch + 42
  const panelWidth = stacked ? width - 32 : (width - 48) / 2
  const scale = Math.min(1, (panelWidth - 24) / 620)
  const panelPitch = 65 + scale * 148
  const panels = [0, 1].map((i) => ({
    w: panelWidth,
    scale,
    x: i && !stacked ? panelWidth + 32 : 16,
    y: detail + 44 + (i && stacked ? panelPitch : 0),
  }))
  const height = !active ? top + 32 : detail + 48 + (stacked ? 2 : 1) * panelPitch
  return {
    width,
    height,
    groups,
    groupCols,
    groupPitch,
    blockPitchWidth,
    inlineOutput,
    loopY,
    pitch,
    top,
    active,
    tiles,
    detail,
    panels,
    small,
    index,
  }
}
export type RegionLayout = NonNullable<ReturnType<typeof regionLayout>>
