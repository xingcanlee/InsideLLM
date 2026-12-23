import catalog from "../generated/catalog.json"
import type { Model, Layer } from "./model"

const layerTypes = catalog.layerTypes as Omit<Layer, "index">[]
function layer(type: number, index: number): Layer {
  return { ...layerTypes[type], index }
}
export const models: Model[] = catalog.models.map((m) => ({
  ...m,
  layers: m.layers.map(layer),
  draft: m.draft.map(layer),
})) as Model[]
