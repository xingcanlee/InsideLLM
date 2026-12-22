import { defaults, type Scenario } from "./fusion.ts"
import type { Model, Phase, Layer } from "./model.ts"
import { exampleExperts } from "./model.ts"
import { stepsFor, type StepId } from "./steps.ts"

export const tabs = ["机制", "张量", "融合"]
export type Route = {
  model: string
  layer: number
  draft: boolean
  phase: Phase
  step: StepId
  tab: number
  token: number
  gram: number
  stream: number
  path: number
  expert: number
  mask: boolean
  slot: number
  op: string
}
export function initial(m: Model, l: Layer, phase: Phase = "decode", step?: StepId, q = 4094): Route {
  const steps = stepsFor(m, l, phase)
  const token = Math.min(m.context - 1, Math.max(0, q))
  return {
    model: m.id,
    layer: l.index,
    draft: l.draft,
    phase,
    step: steps.find((s) => s.id === step)?.id ?? steps[0].id,
    tab: 0,
    token,
    gram: 1,
    stream: 2,
    path: 0,
    expert: exampleExperts(l, token)[0] ?? 0,
    mask: true,
    slot: 0,
    op: "",
  }
}
export function href(r: Route, scenario: Scenario = defaults) {
  const base = `#/${r.model}/${r.draft ? "dspark" : "layer"}/${r.layer}/${r.step}`
  const query = new URLSearchParams()
  for (const key of ["tab", "token", "gram", "stream", "path", "expert", "slot", "phase", "op"] as const) {
    if (
      r[key] !== "" &&
      (r[key] !== 0 || key === "token" || key === "expert" || key === "gram" || key === "stream")
    )
      query.set(key, String(r[key]))
  }
  for (const [key, value] of Object.entries(scenario)) {
    if (value !== "unknown") query.set(key, value)
  }
  if (!r.mask) query.set("mask", "0")
  return base + "?" + query
}
export function parseScenario(hash: string): Scenario {
  const params = new URLSearchParams(hash.split("?")[1])
  const result = { ...defaults }
  for (const key of Object.keys(defaults) as (keyof Scenario)[]) {
    const value = params.get(key)
    if (key === "device") {
      const target = value ?? params.get("target")?.toUpperCase()
      if (target === "A3" || target === "A5") result.device = target
    } else if (value === "yes" || value === "no") result[key] = value
  }
  return result
}

export function parseRoute(models: Model[], hash: string): Route {
  const [path, query] = hash.split("?")
  const [, id, kind, n, step] = path.split("/")
  const model = models.find((m) => m.id === id) ?? models[0]
  const params = new URLSearchParams(query)
  const num = (key: string, max: number, def = 0) => {
    const value = params.get(key)
    return value !== null && /^\d+$/.test(value) && Number(value) <= max ? Number(value) : def
  }
  const layer =
    (kind === "dspark" ? model.draft : model.layers)[Number(n)] ?? model.layers[model.id === "dsv41" ? 14 : 0]
  const alias: Record<string, StepId> = { engram: "memory", attention: "attn", moe: "ffn", mhc: "read" }
  const route = initial(
    model,
    layer,
    params.get("phase") === "prefill" ? "prefill" : "decode",
    alias[step] ?? (step as StepId),
    num("token", model.context - 1, 4094),
  )
  route.tab = num("tab", 2, params.get("view") === "fusion" ? 2 : 0)
  route.gram = num("gram", 2, 1)
  route.stream = num("stream", 3, 2)
  route.path = layer.attention === "SWA" ? 0 : num("path", 1)
  route.expert = num("expert", layer.experts + layer.shared - 1, route.expert)
  route.mask = params.get("mask") !== "0"
  route.slot = num("slot", (model.spark?.block ?? 1) - 1)
  const op = params.get("op") ?? ""
  route.op = /^[\w-]{1,32}$/.test(op) ? op : ""
  return route
}
