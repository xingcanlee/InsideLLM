import { buildLabHref, parseLabRoute, type LabState } from "./attention-lab/scenes.ts"
import { parseComparison, compareHref, type Comparison } from "./compareRoute.ts"
import { parseFocus, type Focus } from "./regions.ts"
import { defaults, type Scenario } from "./fusion.ts"
import type { Model, Phase, Layer } from "./model.ts"
import { exampleExperts } from "./model.ts"
import { stepsFor, type StepId } from "./steps.ts"

export const tabs = ["机制", "张量", "实现"]
export type Route = {
  focus: Focus
  view: "home" | "model" | "layer" | "module" | "compare" | "lab"
  comparison: Comparison | null
  lab: LabState | null
  model: string
  supportsFusion: boolean
  layer: number
  draft: boolean
  phase: Phase
  step: StepId
  tab: number
  token: number
  group: number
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
    focus: null,
    comparison: null,
    lab: null,
    view: step ? "module" : "layer",
    model: m.id,
    supportsFusion: !!m.flash,
    layer: l.index,
    draft: l.draft,
    phase: l.draft ? phase : "decode",
    step: steps.find((s) => s.id === step)?.id ?? steps[0].id,
    tab: 0,
    token,
    group: 0,
    gram: 1,
    stream: 2,
    path: 0,
    expert: exampleExperts(l, token)[0] ?? 0,
    mask: true,
    slot: 0,
    op: "",
  }
}
// Only state owned by the current view belongs in a shareable link.
const scope: Record<StepId, string[]> = {
  attn: ["token", "path", "group", "slot"],
  memory: ["token", "gram", "mask"],
  ffn: ["expert", "token"],
  head: ["slot"],
  taps: [],
  read: ["stream"],
  mix: ["stream"],
  write: ["stream"],
  inject: ["stream"],
}
function accepts(r: Route, key: keyof Route) {
  if (key === "phase") return r.draft && r.view !== "model"
  if (r.view !== "module") return false
  if (key === "tab" || key === "op") return true
  if ((r.draft && r.phase === "prefill") || (key === "slot" && !r.draft)) return false
  return scope[r.step].includes(key)
}
export function href(r: Route, scenario: Scenario = defaults) {
  if (r.view === "home") return "#/"
  if (r.view === "lab" && r.lab) return buildLabHref(r.lab, r.model, r.layer, r.phase, r.token, r.op)
  if (r.comparison) return compareHref(r.comparison)
  const root = `#/${r.model}`
  const layer = `${root}/${r.draft ? "dspark" : "layer"}/${r.layer}`
  const base = r.view === "model" ? root : r.view === "layer" ? layer : layer + "/" + r.step
  const query = new URLSearchParams()
  if (r.view === "model" && r.focus !== null) query.set("focus", String(r.focus))
  for (const key of [
    "tab",
    "token",
    "gram",
    "group",
    "stream",
    "path",
    "expert",
    "slot",
    "phase",
    "op",
  ] as const) {
    if (!accepts(r, key)) continue
    if (
      (key === "phase" && r.phase === "decode") ||
      (key === "gram" && r.gram === 1) ||
      (key === "stream" && r.stream === 2) ||
      (key === "token" && r.token === 4094)
    )
      continue
    if (
      r[key] !== "" &&
      (r[key] !== 0 || key === "token" || key === "expert" || key === "gram" || key === "stream")
    )
      query.set(key, String(r[key]))
  }
  if (r.view === "module" && r.tab === 2 && !r.draft && r.supportsFusion)
    for (const [key, value] of Object.entries(scenario)) {
      if (value !== "unknown") query.set(key, value)
    }
  if (accepts(r, "mask") && !r.mask) query.set("mask", "0")
  return query.size ? base + "?" + query : base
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
  if (!id) {
    const m = models[0]
    return { ...initial(m, m.layers[0]), view: "home" }
  }
  if (id === "lab") {
    const parsed = parseLabRoute(models, hash)
    if (parsed) {
      const route = initial(parsed.model, parsed.layer, "decode", "attn")
      route.view = "lab"
      route.lab = parsed.lab
      route.op = parsed.op
      return route
    }
  }
  const model = models.find((m) => m.id === id) ?? models[0]
  const params = new URLSearchParams(query)
  if (id === "compare") {
    const comparison = parseComparison(models, params)
    const m = models.find((m) => m.id === comparison.items[0]?.id) ?? models[0]
    return { ...initial(m, m.layers[0]), view: "compare", comparison }
  }
  const num = (key: string, max: number, def = 0) => {
    const value = params.get(key)
    return value !== null && /^\d+$/.test(value) && Number(value) <= max ? Number(value) : def
  }
  const overview = kind !== "layer" && kind !== "dspark"
  // Keep the Layer 14 example for broken V4.1 deep links only.
  const layer = overview
    ? model.layers[0]
    : ((kind === "dspark" ? model.draft : model.layers)[Number(n)] ?? model.layers[model.flash ? 14 : 0])
  const alias: Record<string, StepId> = { engram: "memory", attention: "attn", moe: "ffn", mhc: "read" }
  const route = initial(
    model,
    layer,
    params.get("phase") === "prefill" ? "prefill" : "decode",
    alias[step] ?? (step as StepId),
    num("token", model.context - 1, 4094),
  )
  route.view = overview ? "model" : step ? "module" : "layer"
  if (overview) route.focus = parseFocus(model, params.get("focus"))
  route.tab = num("tab", 2, params.get("view") === "fusion" ? 2 : 0)
  route.group = layer.attention === "GQA" ? num("group", model.kvHeads - 1) : 0
  route.gram = num("gram", 2, 1)
  route.stream = num("stream", 3, 2)
  route.path = layer.attention === "SWA" ? 0 : num("path", 1)
  route.expert = num("expert", layer.experts + layer.shared - 1, route.expert)
  route.mask = params.get("mask") !== "0"
  route.slot = num("slot", (model.spark?.block ?? 1) - 1)
  const op = params.get("op") ?? ""
  route.op = route.view === "module" && /^[\w-]{1,32}$/.test(op) ? op : ""
  if (route.draft && route.phase === "prefill" && route.step === "attn" && route.op === "kv")
    route.op = "kvproj"
  if (!accepts(route, "phase")) route.phase = "decode"
  const base = initial(model, layer, route.phase, route.step, accepts(route, "token") ? route.token : 4094)
  for (const k of ["tab", "token", "group", "gram", "stream", "path", "slot", "mask", "expert"] as const)
    if (!accepts(route, k)) Object.assign(route, { [k]: base[k] })
  return route
}
