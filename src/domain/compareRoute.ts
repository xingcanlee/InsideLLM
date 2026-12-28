import { comparisonTargets } from "./compareLayers.ts"
import type { Model } from "./model.ts"
import type { StepId } from "./steps.ts"

export type Comparison = {
  items: { id: string; layer: number }[]
  mode: "matrix" | "specs" | "layers"
  explicitLayers?: boolean
  diff: boolean
  step: StepId
}

export const modules = {
  attn: "注意力",
  ffn: "前馈",
  memory: "记忆",
  read: "注意力读出",
  inject: "注意力写回",
  mix: "前馈读出",
  write: "前馈写回",
} as const

// Memory may be absent from the selected layers but reachable in another row of the same model.
export function comparisonModules(models: Model[]) {
  return Object.entries(modules).filter(
    ([id]) => id !== "memory" || models.some((m) => m.layers.some((l) => l.memory || l.ple)),
  )
}

export function parseComparison(models: Model[], params: URLSearchParams): Comparison {
  const selected: Model[] = []
  const items: Comparison["items"] = []
  const layers = params.get("layers")?.split(",") ?? []
  for (const [i, id] of (params.get("models") ?? "").split(",").entries()) {
    const model = models.find((m) => m.id === id)
    if (!model || items.some((v) => v.id === id)) continue
    const layer = /^\d+$/.test(layers[i]) && model.layers[Number(layers[i])] ? Number(layers[i]) : 0
    selected.push(model)
    items.push({ id, layer })
    if (items.length === 4) break
  }
  const view = params.get("view")
  const requested = params.get("step")
  const step =
    selected.length && comparisonModules(selected).some(([id]) => id === requested)
      ? (requested as keyof typeof modules)
      : undefined
  // Preserve even an explicit all-L0 selection on the next URL round trip.
  const explicitLayers = params.has("layers")
  const target =
    view === "layers" && !explicitLayers && !step
      ? comparisonTargets(selected).find((t) => t.different)
      : undefined
  if (target) for (const item of items) item.layer = target.layer
  return {
    items,
    explicitLayers: explicitLayers || view === "layers",
    mode: items.length && (view === "specs" || view === "layers") ? view : "matrix",
    diff: items.length > 1 && params.get("diff") === "1",
    step: target?.step ?? step ?? "attn",
  }
}

export function compareHref(state: Comparison) {
  const query = new URLSearchParams()
  if (state.items.length) query.set("models", state.items.map((v) => v.id).join(","))
  if (state.mode !== "matrix") query.set("view", state.mode)
  if (state.diff && state.items.length > 1) query.set("diff", "1")
  if (state.items.length && (state.explicitLayers || state.items.some((v) => v.layer)))
    query.set("layers", state.items.map((v) => v.layer).join(","))
  if (state.step !== "attn") query.set("step", state.step)
  return "#/compare" + (query.size ? "?" + query.toString().replaceAll("%2C", ",") : "")
}
