import { loadFacts } from "./sources.ts"
import { paperLayout } from "./paths.ts"
import { readFile, writeFile, mkdir } from "node:fs/promises"
import ELK, { type ElkNode } from "elkjs/lib/elk.bundled.js"
import type { Layer } from "../src/domain/model.ts"
import { compile } from "./models.ts"
import { stepsFor } from "../src/domain/steps.ts"
import { graphFor, layoutKey, size, validateGraph, type Op, type Layout } from "../src/domain/graph.ts"

const read = async (path: string) => JSON.parse(await readFile(path, "utf8"))
const raw = await loadFacts()
const models = raw.map(compile)
const sources = (await read("docs/sources.json")).sources
// The build consumes only the reviewed symbol lock. Upstream access is opt-in.
const lock = await read("docs/source-symbols.json")
const anchors: Record<string, Record<string, string>> = {}
for (const [backend, root] of Object.entries({
  vllm: "vllm",
  ascend: "vllm_ascend",
  sglang: "python/sglang/srt",
})) {
  const pin = sources[backend],
    index = lock[backend]
  if (index.revision !== pin.revision) throw Error(backend + " symbol revision mismatch")
  const paths: Record<string, string> = {}
  for (const id of Object.keys(index.symbols)) {
    const {
      file,
      symbol,
      lines: [start, end],
      sha256,
    } = index.symbols[id]
    if (
      !/^[a-zA-Z0-9_/]+\.py$/.test(file) ||
      !symbol ||
      !/^[a-f0-9]{64}$/.test(sha256) ||
      !/^[a-f0-9]{64}$/.test(pin.sha256[root + "/" + file]) ||
      !Number.isSafeInteger(start) ||
      !Number.isSafeInteger(end) ||
      start < 1 ||
      end < start
    )
      throw Error(`Invalid source symbol ${backend}/${id}`)
    paths[id] = `${file}#L${start}-L${end}`
  }
  anchors[backend] = paths
}
const baseline = models.find((m) => m.id === "dsv41")
if (
  !baseline ||
  baseline.rev !== sources.model.revision ||
  baseline.sha256 !== sources.model.sha256["config.json"]
)
  throw Error("Model source mismatch")
const elk = new ELK()

// Layout once per topology, including both DSpark phases. No worker or CDN on the client.
async function layout(nodes: Op[]): Promise<Layout> {
  const graph = await elk.layout<ElkNode>({
    id: "root",
    layoutOptions: {
      "elk.algorithm": "layered",
      "elk.direction": "DOWN",
      "elk.layered.nodePlacement.bk.fixedAlignment": "BALANCED",
      "elk.spacing.nodeNode": "22",
      "elk.layered.spacing.nodeNodeBetweenLayers": nodes.length <= 5 ? "40" : "21",
      "elk.edgeRouting": "ORTHOGONAL",
    },
    children: nodes.map((op) => ({ id: op.id, ...size })),
    edges: nodes.flatMap((op) =>
      Object.entries(op.inputs).map(([k, from]) => ({
        id: op.id + "." + k,
        sources: [from.node],
        targets: [op.id],
      })),
    ),
  })
  return {
    width: graph.width!,
    height: graph.height!,
    nodes: nodes.map((n) => {
      const found = graph.children!.find((c) => c.id === n.id)!
      return [found.x!, found.y!]
    }),
    lines: graph.edges!.map((e) => {
      const edge = e.sections![0]
      return (
        "M" +
        [edge.startPoint, ...(edge.bendPoints ?? []), edge.endPoint].map((p) => p.x + " " + p.y).join("L")
      )
    }),
  }
}

const layouts: Record<string, Layout> = {}
let total = 0
for (const m of models) {
  for (const layer of [...m.layers, ...m.draft]) {
    for (const phase of ["prefill", "decode"] as const) {
      for (const step of stepsFor(m, layer, phase)) {
        const ops = graphFor(m, layer, step, phase)
        validateGraph(ops)
        const key = layoutKey(ops)
        layouts[key] ??= paperLayout(ops, step) ?? (await layout(ops))
        total++
      }
    }
  }
}
// Store repeated layers once. The layer number is given by its position in the ordered plan.
const layerTypes: Omit<Layer, "index">[] = []
const byShape = new Map<string, number>()
function encodeLayer({ index, ...type }: Layer, position: number) {
  if (index !== position) throw new Error("Layer plan is out of order")
  const key = JSON.stringify(type)
  const found = byShape.get(key)
  if (found !== undefined) return found
  const id = layerTypes.push(type) - 1
  byShape.set(key, id)
  return id
}
const plans = models.map(({ layers, draft, ...m }) => ({
  ...m,
  layers: layers.map(encodeLayer),
  draft: draft.map(encodeLayer),
}))
const result = {
  models: plans,
  layerTypes,
  vllm: sources.vllm.revision,
  ascend: sources.ascend.revision,
  sglang: {
    url: sources.sglang.url,
    revision: sources.sglang.revision,
    pull: sources.sglang.pull,
  },
}
await mkdir("src/generated", { recursive: true })
async function save(name: string, data: unknown) {
  const file = "src/generated/" + name + ".json"
  const json = JSON.stringify(data) + "\n"
  if ((await readFile(file, "utf8").catch(() => "")) !== json) await writeFile(file, json)
}
// Operator layouts are shared by topology and loaded with the graph dialog.
await save("anchors", anchors)
await save("catalog", result)
await save("layouts", layouts)
console.log(
  models.length,
  "models,",
  models.reduce((n, m) => n + m.layers.length, 0),
  "layers,",
  total,
  "step graphs,",
  Object.keys(layouts).length,
  "layouts",
)
