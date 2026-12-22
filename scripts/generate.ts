import { readFile, writeFile, mkdir } from "node:fs/promises"
import ELK, { type ElkNode } from "elkjs/lib/elk.bundled.js"
import { compile } from "./models.ts"
import { stepsFor } from "../src/domain/steps.ts"
import { graphFor, layoutKey, size, validateGraph, type Op, type Layout } from "../src/domain/graph.ts"

const read = async (path: string) => JSON.parse(await readFile(path, "utf8"))
const raw: unknown[] = await read("models/facts.json")
const models = raw.map(compile)
const sources = (await read("docs/sources.json")).sources
if (models[0].rev !== sources.model.revision || models[0].sha256 !== sources.model.sha256["config.json"])
  throw Error("Model source mismatch")
if (new Set(models.map((m) => m.id)).size !== models.length) throw Error("Duplicate model profile")
const elk = new ELK()

// Layout once per topology, including both DSpark phases. No worker or CDN on the client.
async function layout(nodes: Op[]): Promise<Layout> {
  const graph = await elk.layout<ElkNode>({
    id: "root",
    layoutOptions: {
      "elk.algorithm": "layered",
      "elk.direction": "DOWN",
      "elk.spacing.nodeNode": "22",
      "elk.layered.spacing.nodeNodeBetweenLayers": "40",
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
        layouts[key] ??= await layout(ops)
        total++
      }
    }
  }
}
const result = { models, layouts, vllm: sources.vllm.revision, ascend: sources.ascend.revision }
await mkdir("src/generated", { recursive: true })
const file = "src/generated/catalog.json"
const json = JSON.stringify(result) + "\n"
if ((await readFile(file, "utf8").catch(() => "")) !== json) await writeFile(file, json)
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
