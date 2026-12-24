import { range, type Layer } from "../domain/model"
import { Matrix } from "./Glyphs"

export const color = (a: string) => (["SWA", "GDN", "KDA", "HCA"].includes(a) ? "#10857c" : "#4176ca")
export const accents: Record<string, string> = {
  "计算 KV": "#245eb7",
  "计算 Top-K": "#245eb7",
  生成候选池: "#5254b2",
  "重算 Top-K": "#a45b0d",
  "复用 KV": "#7390b7",
  "复用 Top-K": "#7390b7",
  PLE: "#7649be",
  Engram: "#7649be",
  DSpark: "#af732f",
  全复用: "#7390b7",
  Loop: "#245eb7",
  Hash: "#a53761",
}
export function AttentionGlyph(p: { kind: Layer["attention"] }) {
  const a = p.kind,
    ink = color(a)
  return (
    <Matrix
      x={0}
      y={0}
      size={4}
      rows={4}
      cols={6}
      fill={(i, j) => {
        const faint = "#e1e9f3"
        if (a === "GDN" || a === "KDA") return i === j % 4 ? ink : "#b9dfda"
        if (a === "GQA") return j >> 1 === i % 3 ? ink : faint
        if (j > i + 2) return faint
        if (a === "QSA" || a === "MSA") return j >= i + 1 || (j >> 1) % 2 === 0 ? ink : faint
        return a === "MLA" || a === "HCA" || j >= i || (a !== "SWA" && (i + j) % 3 === 0) ? ink : faint
      }}
    />
  )
}
export function FeedForwardGlyph(p: { l: Layer }) {
  const n = p.l.top + p.l.shared
  return p.l.experts ? (
    <g>
      {range(n).map((i) => (
        <rect
          x={(i * 28) / n}
          y="2"
          width={28 / n - Math.min(0.85, 7 / n)}
          height="11"
          rx=".65"
          fill={i >= p.l.top ? "#92264f" : p.l.hash ? "#b86280" : "#dd92aa"}
        />
      ))}
    </g>
  ) : (
    <path d="M0 2L12 0V15L0 13ZM16 0L28 2V13L16 15Z" fill="#e2a4b8" stroke="#b2617f" stroke-width=".8" />
  )
}
export function ResidualGlyph(p: { streams: number; width: number }) {
  return (
    <g stroke={p.streams > 1 ? "#26998e" : "#869bb7"} stroke-width={p.streams > 1 ? 1.1 : 1.4}>
      {range(p.streams).map((i) => (
        <path d={`M0 ${(i - (p.streams - 1) / 2) * 2.65}h${p.width}`} />
      ))}
    </g>
  )
}
export function LayerGlyph(p: { l: Layer; streams: number }) {
  return (
    <g aria-hidden="true">
      <AttentionGlyph kind={p.l.attention} />
      <g transform="translate(30 0)">
        <FeedForwardGlyph l={p.l} />
      </g>
      <g transform={p.streams > 1 ? "translate(0 22)" : "translate(0 19)"}>
        <ResidualGlyph streams={p.streams} width={58} />
      </g>
    </g>
  )
}
