import { z } from "zod"
import type { ModelSpec } from "../src/domain/model.ts"

const positive = z.int().positive()
const count = z.int().nonnegative()
const format = z.string().min(1)
const group = z.object({
  format: format.optional(),
  weights: z.object({ type: format, num_bits: positive }).nullish(),
})
const quantization = z.object({
  quant_method: format,
  scale_fmt: format.optional(),
  expert_dtype: format.optional(),
  moe_quant_algo: format.optional(),
  config_groups: z.record(z.string(), group).optional(),
})
const rope = z.object({ mrope_section: z.array(count).nonempty().optional() })
const text = z.object({
  vocab_size: positive.optional(),
  tie_word_embeddings: z.boolean().optional(),
  quantization_config: quantization.nullish(),
  expert_dtype: format.optional(),
  num_nextn_predict_layers: count.optional(),
  mtp_num_hidden_layers: count.optional(),
  mtp_transformer_layers: count.optional(),
  num_mtp_modules: count.optional(),
  o_groups: positive.optional(),
  o_lora_rank: positive.nullish(),
  rope_parameters: rope
    .extend({
      sliding_attention: rope.optional(),
      deepseek_sparse_attention: rope.optional(),
    })
    .nullish(),
})

// Keep just the optional facts that survive build-time normalization. In particular
// quantization deny lists and full vision configs do not belong in the browser.
export const metadata = text.extend({
  text_config: text.optional(),
  vision_config: z
    .object({
      depth: positive.optional(),
      num_hidden_layers: positive.optional(),
      vt_num_hidden_layers: positive.optional(),
    })
    .nullish(),
})

export function modelSpec(root: z.infer<typeof metadata>): ModelSpec {
  const t = root.text_config ?? root
  const prefix = root.text_config ? "text_config." : ""
  const spec: ModelSpec = {
    sources: {
      layers: prefix + "num_hidden_layers",
      context: prefix + "max_position_embeddings",
      dim: prefix + "hidden_size",
    },
  }
  function add<K extends Exclude<keyof ModelSpec, "sources">>(
    key: K,
    value: ModelSpec[K] | null,
    path: string,
  ) {
    if (value == null) return
    spec[key] = value
    spec.sources[key] = path
  }
  add("vocab", t.vocab_size, prefix + "vocab_size")
  add(
    "tied",
    t.tie_word_embeddings ?? root.tie_word_embeddings,
    (t.tie_word_embeddings == null ? "" : prefix) + "tie_word_embeddings",
  )
  if (t.o_lora_rank) {
    add("outputRank", t.o_lora_rank, prefix + "o_lora_rank")
    add("outputGroups", t.o_groups, prefix + "o_groups")
  }
  for (const key of ["num_hidden_layers", "depth", "vt_num_hidden_layers"] as const) {
    if (root.vision_config?.[key] != null) {
      add("visionLayers", root.vision_config[key], "vision_config." + key)
      break
    }
  }
  for (const key of [
    "num_nextn_predict_layers",
    "mtp_num_hidden_layers",
    "mtp_transformer_layers",
  ] as const) {
    if (t[key] != null) {
      add("mtp", t[key], prefix + key)
      break
    }
  }
  add("mtpModules", t.num_mtp_modules, prefix + "num_mtp_modules")
  const rp = t.rope_parameters
  if (rp?.mrope_section) add("mrope", true, prefix + "rope_parameters.mrope_section")
  else
    for (const key of ["sliding_attention", "deepseek_sparse_attention"] as const) {
      if (rp?.[key]?.mrope_section) {
        add("mrope", true, prefix + "rope_parameters." + key + ".mrope_section")
        break
      }
    }
  const q = root.quantization_config ?? t.quantization_config
  const path = (root.quantization_config ? "" : prefix) + "quantization_config."
  if (q) {
    // The container format alone does not tell MXFP4 and packed INT4 apart.
    if (q.quant_method === "compressed-tensors") {
      const groups = Object.entries(q.config_groups ?? {})
      const formats = groups.map(([_, g]) =>
        g.format === "mxfp4-pack-quantized"
          ? "MXFP4"
          : g.weights?.type === "int"
            ? "INT" + g.weights.num_bits
            : undefined,
      )
      if (formats.length && formats.every((f) => f && f === formats[0])) {
        const key = formats[0] === "MXFP4" ? "format" : "weights"
        add("quantization", formats[0], path + "config_groups." + groups[0][0] + "." + key)
      } else add("quantization", q.quant_method, path + "quant_method")
    } else add("quantization", q.quant_method.toUpperCase(), path + "quant_method")
    add("scale", q.scale_fmt, path + "scale_fmt")
    const key = q.expert_dtype ? "expert_dtype" : "moe_quant_algo"
    add("expertQuantization", q[key]?.toUpperCase(), path + key)
  }
  if (!spec.expertQuantization)
    add("expertQuantization", t.expert_dtype?.toUpperCase(), prefix + "expert_dtype")
  return spec
}
