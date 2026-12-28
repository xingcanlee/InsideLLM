import catalog from "../generated/catalog.json"
import { residualName, nameOf, moeName, latentWidth, type Model, type Layer } from "./model"

const layerTypes = catalog.layerTypes as Omit<Layer, "index">[]
function layer(type: number, index: number): Layer {
  return { ...layerTypes[type], index }
}
export const models: Model[] = catalog.models.map((m) => ({
  ...m,
  layers: m.layers.map(layer),
  draft: m.draft.map(layer),
})) as Model[]

const families: Record<string, string> = {
  "deepseek-ai": "DeepSeek",
  "zai-org": "GLM",
  MiniMaxAI: "MiniMax",
  moonshotai: "Kimi",
  tencent: "HY",
}
function describe(m: Model) {
  const org = m.name.split("/")[0],
    family = families[org] ?? org
  const kinds = [...new Set(m.layers.map((l) => l.attention))]

  const quant = [m.spec.quantization, m.spec.expertQuantization && m.spec.expertQuantization + " 专家"]
    .filter(Boolean)
    .join(" · ")
  const residual = residualName(m)
  const features = [
    quant,
    m.spec.mrope ? "MRoPE" : "",
    m.spec.mtp && !m.spark ? "MTP" : "",
    m.spec.visionLayers ? "视觉" : "",
    String(m.context),
    contextLabel(m.context),
    m.layers.some((l) => l.experts) ? "MoE" : "",
    m.layers.some((l) => !l.experts) ? "Dense" : "",
    m.layers.some((l) => l.ple) ? "PLE" : "",
    m.layers.some((l) => l.selection !== null && l.selection !== l.index && l.attention === "DSA")
      ? "IndexShare"
      : "",
    m.layers.some((l) => l.hash) ? "Hash" : "",
    m.kvRank ? "MLA" : "",
    m.flash ? "CED" : "",
    m.flash ? "因果编码器 解码器 Causal Encoder Decoder" : "",
    m.memory ? "Engram" : "",
    m.spark ? "DSpark" : "",
    residual,
    m.loop ? "Loop SWA" : "",
    org === "tencent" ? "混元 腾讯 hunyuan tencent" : "",
    m.hy4?.flash ? "IndexPool" : "",
    latentWidth(m) ? "LatentMoE" : "",
    m.kimi ? "SiTU NoPE" : "",
  ]
  return {
    m,
    family,
    residual,
    quant,
    kinds,
    executions: m.layers.length + (m.loop ? m.loop.length * (m.loop.cycles - 1) : 0),
    mechanisms: features.filter((t) =>
      ["IndexShare", "IndexPool", "CED", "Engram", "DSpark", "PLE", "Hash", "Loop SWA"].includes(t),
    ),
    feed: [m.layers.some((l) => !l.experts) ? "Dense" : "", m.layers.some((l) => l.experts) ? moeName(m) : ""]
      .filter(Boolean)
      .join(" / "),
    label: nameOf(m),
    kind: m.loop ? "DSA / Loop" : features.includes("IndexShare") ? "DSA / IndexShare" : kinds.join(" / "),
    text: [m.id, family, nameOf(m), ...kinds, ...features].join(" ").toLowerCase(),
  }
}
const collator = new Intl.Collator("en", { numeric: true })
export const entries = models.map(describe)
export const groups = [...new Set(entries.map((e) => e.family))]
export const sorted = groups.flatMap((family) =>
  entries.filter((e) => e.family === family).sort((a, b) => collator.compare(b.label, a.label)),
)

export type Entry = ReturnType<typeof describe>
export function contextLabel(n: number) {
  if (n % 1048576 === 0) return n / 1048576 + "M"
  return n % 1024 === 0 ? n / 1024 + "K" : n.toLocaleString("en-US")
}

export const entryById = new Map(entries.map((entry) => [entry.m.id, entry]))

// Return a fresh list so the comparison matrix can sort without reordering the catalog.
export function filterModels(query: string, family: string) {
  const terms = query.toLowerCase().trim().split(/\s+/).filter(Boolean)
  return sorted.filter(
    (e) => (!family || e.family === family) && terms.every((term) => e.text.includes(term)),
  )
}
