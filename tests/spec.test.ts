import { describe, expect, it } from "vitest"
import { metadata, modelSpec } from "../scripts/spec"
import { models } from "../src/domain/catalog"
import { parameters } from "../src/domain/parameters"

const get = (id: string) => models.find((m) => m.id === id)!

describe("normalized checkpoint facts", () => {
  it("distinguishes an absent field from a configured zero or false", () => {
    expect(models.filter((m) => m.spec.vocab && m.spec.tied === false)).toHaveLength(47)
    expect(models.filter((m) => m.spec.visionLayers)).toHaveLength(21)
    expect(models.filter((m) => m.spec.quantization)).toHaveLength(18)
    expect(get("qwen3-8b").spec.mtp).toBeUndefined()
    expect(get("kimi-k31-pro").spec.mtp).toBe(0)
    expect(get("minimax-m2").spec).toMatchObject({ mtp: 1, mtpModules: 3 })
    expect(get("qwen35-27b").spec.sources.tied).toBe("tie_word_embeddings")
    expect(get("dsv41").spec.sources.vocab).toBe("text_config.vocab_size")
    expect(metadata.safeParse({ text_config: { vocab_size: -1 } }).success).toBe(false)
  })

  it("keeps checkpoint differences visible even with identical layer plans", () => {
    const a = get("glm52"),
      b = get("glm53")
    expect(a.layers).toEqual(b.layers)
    expect(a.spec.quantization).toBeUndefined()
    expect(b.spec.quantization).toBe("FP8")
    expect(get("glm54").spec).toMatchObject({
      visionLayers: 24,
      mrope: true,
      quantization: "MXFP8",
      scale: "ue8m0",
      sources: { visionLayers: "vision_config.depth", mrope: "text_config.rope_parameters.mrope_section" },
    })
    expect(get("hy41-flash").spec).toMatchObject({ visionLayers: 27, mrope: true })
    expect(get("kimi-k31-pro").spec).toMatchObject({
      visionLayers: 27,
      quantization: "MXFP4",
      sources: { visionLayers: "vision_config.vt_num_hidden_layers" },
    })
    expect(get("kimi-k26").spec.quantization).toBe("INT4")
    expect(get("minimax-m31-flash").spec.expertQuantization).toBe("NVFP4")
    for (const id of ["dsv4", "dsv41"]) {
      expect(get(id).spec).toMatchObject({ quantization: "FP8", expertQuantization: "FP4" })
    }
  })

  it("does not generalize a single compressed group to a mixed checkpoint", () => {
    const spec = modelSpec(
      metadata.parse({
        quantization_config: {
          quant_method: "compressed-tensors",
          config_groups: {
            a: { format: "mxfp4-pack-quantized" },
            b: { weights: { type: "int", num_bits: 4 } },
          },
        },
      }),
    )
    expect(spec.quantization).toBe("compressed-tensors")
  })
})

describe("physical text backbone parameter estimates", () => {
  it("returns positive logical counts with no invalid contribution in any pinned model", () => {
    for (const m of models) {
      const result = parameters(m)
      expect(result.parts.length, m.id).toBeGreaterThan(1)
      for (const p of result.parts) {
        expect(Number.isSafeInteger(p.active) && Number.isSafeInteger(p.total), m.id).toBe(true)
        expect(p.active, m.id).toBeGreaterThan(0)
        expect(p.active, m.id).toBeLessThanOrEqual(p.total)
      }
    }
  })
  it("counts grouped KV projections, embedding lookup, and tied weights once", () => {
    const m = get("qwen3-8b")
    const vocab = m.spec.vocab! * m.dim
    const main =
      m.layers.length * m.dim * (2 * (m.heads + m.kvHeads) * m.width + 3 * m.layers[0].intermediate)
    expect(parameters(m)).toMatchObject({ total: main + 2 * vocab, active: main + vocab + m.dim })
    const tied = parameters({ ...m, spec: { ...m.spec, tied: true } })
    expect(tied).toMatchObject({ total: main + vocab, active: main + vocab })
    expect(parameters({ ...m, spec: { sources: {} } })).toMatchObject({ total: null, active: null })
  })
  it("never multiplies by the number of loop passes or includes extra branches", () => {
    for (const id of ["glm54", "dsv41"]) {
      const m = get(id)
      const reduced = {
        ...m,
        loop: undefined,
        draft: [],
        spec: { ...m.spec, visionLayers: undefined, mtp: undefined },
      }
      expect(parameters(m).parts).toEqual(parameters(reduced).parts)
    }
    expect(parameters(get("glm52")).total!).toBeLessThan(parameters(get("glm51")).total!)
  })
  it("charges the full memory tables but touches one row per head and n-gram order", () => {
    const m = get("dsv41")
    const table = parameters(m).parts.find((p) => p.label === "记忆表")
    expect(table).toMatchObject({ total: (384006168 + 384016682) * 256, active: 2 * 3 * 8 * 256 })
    const ple = parameters(get("qwen4-moe")).parts.find((p) => p.label === "记忆表")
    expect(ple).toMatchObject({ total: 10000000 * 2048, active: 2048 })
  })
})
