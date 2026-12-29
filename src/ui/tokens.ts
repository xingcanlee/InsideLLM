// Single source of truth for Bright Scientific Semantic Tokens
// shared by HTML chips, Compare LayerStrips, Overview tiles, Region panels, Legend, and LayerPicker.

export const linearAttentions = new Set(["SWA", "GDN", "KDA", "HCA"])

export function attentionColor(kind: string): string {
  return linearAttentions.has(kind) ? "var(--color-mech-linear)" : "var(--color-mech-attn)"
}

export function layerStripColor(kind: string): string {
  return linearAttentions.has(kind) ? "var(--color-mech-linear)" : "var(--color-mech-attn)"
}

export function attentionWash(kind: string): string {
  return linearAttentions.has(kind) ? "var(--color-mech-linear-wash)" : "var(--color-mech-attn-wash)"
}

export const mechanismAccents: Record<string, string> = {
  "计算 KV": "var(--color-mech-attn)",
  "计算 Top-K": "var(--color-mech-attn)",
  生成候选池: "var(--color-mech-pool)",
  "重算 Top-K": "var(--color-mech-draft)",
  "复用 KV": "var(--color-mech-reuse)",
  "复用 Top-K": "var(--color-mech-reuse)",
  "复用 KV+Top-K": "var(--color-mech-reuse)",
  PLE: "var(--color-mech-engram)",
  Engram: "var(--color-mech-engram)",
  DSpark: "var(--color-mech-draft)",
  Loop: "var(--color-mech-attn)",
  Hash: "var(--color-mech-moe)",
  MoE: "var(--color-mech-moe)",
  LatentMoE: "var(--color-mech-moe)",
  Dense: "var(--color-mech-moe)",
  mHC: "var(--color-mech-mhc)",
  iHC: "var(--color-mech-mhc)",
  AttnRes: "var(--color-mech-mhc)",
  "Gated residual": "var(--color-mech-mhc)",
  Residual: "var(--color-soft)",
}

export function accentColor(label: string): string {
  if (label in mechanismAccents) return mechanismAccents[label]
  if (linearAttentions.has(label)) return "var(--color-mech-linear)"
  if (["CSA", "CSA2", "DSA", "MLA", "GQA", "MSA", "QSA"].includes(label)) return "var(--color-mech-attn)"
  return "var(--color-primary)"
}

/** Airy, refined tinted semantic chips; neutral for ordinary/reuse states */
export function badgeStyle(label: string): { color: string; bg: string; border: string } {
  if (label === "生成候选池")
    return {
      color: "var(--color-mech-pool)",
      bg: "var(--color-mech-pool-wash)",
      border: "var(--color-mech-attn-pale)",
    }
  if (label === "重算 Top-K" || label === "DSpark")
    return {
      color: "var(--color-mech-draft)",
      bg: "var(--color-mech-draft-wash)",
      border: "var(--color-mech-draft-pale)",
    }
  if (label === "Engram" || label === "PLE")
    return {
      color: "var(--color-mech-engram)",
      bg: "var(--color-mech-engram-wash)",
      border: "var(--color-mech-engram-pale)",
    }
  if (["MoE", "LatentMoE", "Dense", "Hash"].includes(label))
    return {
      color: "var(--color-mech-moe)",
      bg: "var(--color-mech-moe-wash)",
      border: "var(--color-mech-moe-pale)",
    }
  if (["mHC", "iHC", "AttnRes", "Gated residual"].includes(label) || linearAttentions.has(label))
    return {
      color: "var(--color-mech-mhc)",
      bg: "var(--color-mech-mhc-wash)",
      border: "var(--color-mech-mhc-pale)",
    }
  if (["复用 KV", "复用 Top-K", "复用 KV+Top-K", "Residual"].includes(label))
    return {
      color: "var(--color-soft)",
      bg: "var(--color-paper)",
      border: "var(--color-line-subtle)",
    }
  return {
    color: "var(--color-mech-attn)",
    bg: "var(--color-mech-attn-wash)",
    border: "var(--color-mech-attn-pale)",
  }
}

export function isSpecialResidual(name: string): boolean {
  return name !== "Residual" && name !== "—"
}
