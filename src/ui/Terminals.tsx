import { Matrix, Wire } from "./Glyphs"

export function Embedding(p: { x: number; y?: number; compact?: boolean }) {
  const first = p.x,
    size = p.compact ? 5 : 7,
    y = p.y ?? 23
  return (
    <g data-terminal="embedding" role="img" aria-label="Embedding 示意">
      <title>输入示意 · 用 Token ID 查找嵌入向量</title>
      <Matrix
        x={first - size * 3}
        y={y - size * 1.5}
        rows={3}
        cols={6}
        size={size}
        fill={(i, j) =>
          ["var(--color-mech-attn-pale)", "var(--color-mech-attn)", "var(--color-mech-attn-mark)"][
            (i + j * 2) % 3
          ]
        }
      />
      {p.compact ? (
        <text class="mid" x={first} y={y + 27} style={{ "font-size": "14px" }}>
          Embedding
        </text>
      ) : (
        <text x={first + 33} y="29" class="sectionTitle">
          Embedding
        </text>
      )}
    </g>
  )
}
export function Output(p: { x: number; y: number; attnRes: boolean; hy4?: boolean; compact?: boolean }) {
  return (
    <g
      data-terminal="output"
      role="img"
      aria-label="归一化与 LM head 输出示意"
      transform={`translate(${p.x} ${p.y}) scale(${p.compact ? 0.74 : 1})`}
    >
      <title>输出示意 · 归一化后由 LM head 映射到词表，得到 logits</title>
      {p.compact && (
        <>
          <Wire d="M51 0H99" />
          <Wire d="M192 0H241" />
        </>
      )}
      <ellipse rx="51" ry="18" class="normShape" />
      <text class="mid" y={p.compact ? 6 : 5} style={{ "font-size": p.compact ? "17px" : undefined }}>
        {p.hy4 ? "iHC head" : p.attnRes ? "AttnRes" : "RMSNorm"}
      </text>

      {(p.attnRes || p.hy4) && (
        <text class="caption" y="34" style={{ "font-size": p.compact ? "16px" : undefined }}>
          RMSNorm
        </text>
      )}
      <path d="M100 -13L192 -21V21L100 13Z" class="normShape" />
      <text x="146" class="mid" y={p.compact ? 6 : 5} style={{ "font-size": p.compact ? "17px" : undefined }}>
        LM head
      </text>

      {[12, 4, 16, 29, 7, 12, 22, 8, 6].map((v, i) => (
        <rect x={246 + i * 6} y={14 - v} width="4" height={v} fill="var(--color-mech-attn)" />
      ))}
      <text x="272" y="34" class="caption" style={{ "font-size": p.compact ? "16px" : undefined }}>
        Logits
      </text>
    </g>
  )
}
