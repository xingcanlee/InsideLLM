import { residualName, latentWidth, range, type Layer, type Model } from "../domain/model"
import { sharing } from "../domain/mechanisms/flash"
import { Matrix } from "./Glyphs"
import { attentionColor, mechanismAccents } from "./tokens"

export const color = attentionColor
export const accents = mechanismAccents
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
          fill={(i, j) =>
            j <= i + 3 && (j >= i + 1 || j === 0) ? color("CSA2") : "var(--color-matrix-empty)"
          }
        />
      </g>
      {range(slots).map((i) => (
        <rect
          x={i * 4 * p.ratio}
          y="12.75"
          width={4 * p.ratio - 1.45}
          height="3.5"
          rx=".5"
          fill={p.reuse ? "var(--color-mech-reuse)" : "var(--color-mech-attn)"}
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
        const faint = "var(--color-matrix-empty)"
        if (a === "GDN" || a === "KDA") return i === j % 4 ? ink : "var(--color-mech-linear-pale)"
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
        <path d="M0 1L7 4V9L0 12Z M21 4L28 1V12L21 9Z" fill="var(--color-mech-moe-mark)" />
        <path d="M9 3H19V10H9Z" fill="var(--color-mech-moe-pale)" />
        <path d="M2 12V15H26V12" fill="none" stroke="var(--color-mech-moe)" stroke-width="1.6" />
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
          fill={
            i >= p.l.top
              ? "var(--color-mech-moe)"
              : p.l.hash
                ? "var(--color-mech-moe-mark)"
                : "var(--color-mech-moe-pale)"
          }
        />
      ))}
    </g>
  ) : (
    <path
      d="M0 2L12 0V15L0 13ZM16 0L28 2V13L16 15Z"
      fill="var(--color-mech-moe-pale)"
      stroke="var(--color-mech-moe-mark)"
      stroke-width=".8"
    />
  )
}
export function ResidualGlyph(p: { m: Model; width: number }) {
  const streams = p.m.streams
  if (residualName(p.m) === "AttnRes")
    return (
      <g data-glyph="attnres" stroke="var(--color-mech-mhc)" stroke-width="1.6" fill="none">
        <path d={`M0 2H${p.width}M${p.width * 0.2} -3q1 5 6 5M${p.width * 0.48} -3q1 5 6 5`} />
      </g>
    )
  return (
    <g
      stroke={streams > 1 ? "var(--color-mech-mhc-mark)" : "var(--color-wire)"}
      stroke-width={streams > 1 ? 1.1 : 1.4}
    >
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
