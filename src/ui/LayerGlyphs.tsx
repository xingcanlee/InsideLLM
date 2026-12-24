import { latentWidth, range, type Layer, type Model } from "../domain/model"
import { sharing } from "../domain/mechanisms/flash"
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
// The bottom row is a long-cache slot scale, independent of the attention mask.
export function CacheGlyph(p: { ratio: number; reuse: boolean }) {
  const slots = 6 / p.ratio
  return (
    <g data-cache-slots={slots} data-cache-role={p.reuse ? "shared" : "local"}>
      <g opacity={p.reuse ? 0.5 : 1}>
        <Matrix
          x={0}
          y={0}
          size={4}
          rows={3}
          cols={6}
          fill={(i, j) => (j <= i + 3 && (j >= i + 1 || j === 0) ? color("CSA2") : "#e1e9f3")}
        />
      </g>
      {range(slots).map((i) => (
        <rect
          x={i * 4 * p.ratio}
          y="12.75"
          width={4 * p.ratio - 1.45}
          height="3.5"
          rx=".5"
          fill={p.reuse ? "#6487b7" : "#164caa"}
        />
      ))}
    </g>
  )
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
export function FeedForwardGlyph(p: { l: Layer; m: Model }) {
  if (latentWidth(p.m) && p.l.experts)
    return (
      <g data-glyph="latent">
        <path d="M0 1L7 4V9L0 12Z M21 4L28 1V12L21 9Z" fill="#bb527a" />
        <path d="M9 3H19V10H9Z" fill="#e795b2" />
        <path d="M2 12V15H26V12" fill="none" stroke="#92264f" stroke-width="1.6" />
      </g>
    )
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
export function ResidualGlyph(p: { m: Model; width: number }) {
  const streams = p.m.streams
  if (p.m.kimi)
    return (
      <g data-glyph="attnres" stroke="#158579" stroke-width="1.6" fill="none">
        <path d={`M0 2H${p.width}M${p.width * 0.2} -3q1 5 6 5M${p.width * 0.48} -3q1 5 6 5`} />
      </g>
    )
  return (
    <g stroke={streams > 1 ? "#26998e" : "#869bb7"} stroke-width={streams > 1 ? 1.1 : 1.4}>
      {range(streams).map((i) => (
        <path d={`M0 ${(i - (streams - 1) / 2) * 2.65}h${p.width}`} />
      ))}
    </g>
  )
}
export function LayerGlyph(p: { l: Layer; m: Model }) {
  return (
    <g aria-hidden="true">
      {p.l.attention === "CSA2" ? (
        <CacheGlyph ratio={p.l.ratio} reuse={sharing(p.m, p.l).reuseTopK} />
      ) : (
        <AttentionGlyph kind={p.l.attention} />
      )}
      <g transform="translate(30 0)">
        <FeedForwardGlyph l={p.l} m={p.m} />
      </g>
      <g transform={p.m.streams > 1 ? "translate(0 22)" : "translate(0 19)"}>
        <ResidualGlyph m={p.m} width={58} />
      </g>
    </g>
  )
}
