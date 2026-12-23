import type { Model } from "../src/domain/model.ts"
import { schema, type Check } from "./schema.ts"
import { deepseek } from "./adapters/deepseek.ts"
import { grouped } from "./adapters/grouped.ts"

export function compile(raw: unknown): Model {
  const { config: c, modelType, checkpoint, ...source } = schema.parse(raw)
  const check: Check = (ok, message) => {
    if (!ok) throw Error(source.id + " · " + message)
  }
  check(modelType === c.model_type, "model type mismatch")
  check(c.num_attention_heads % c.num_key_value_heads === 0, "incompatible attention heads")
  if (source.sections)
    check(
      source.sections.every(
        ({ start }, i, list) => start < c.num_hidden_layers && (!i || start > list[i - 1].start),
      ),
      "invalid section boundaries",
    )
  return {
    ...source,
    modelType,
    checkpoint: checkpoint
      ? {
          imageId: checkpoint.image_token_id,
          visionLayers: checkpoint.vision_config.num_hidden_layers,
          format: checkpoint.quantization_config.quant_method.toUpperCase(),
          scale: checkpoint.quantization_config.scale_fmt,
          block: checkpoint.quantization_config.weight_block_size,
          expert: checkpoint.quantization_config.expert_dtype.toUpperCase(),
        }
      : undefined,
    dim: c.hidden_size,
    context: c.max_position_embeddings,
    heads: c.num_attention_heads,
    kvHeads: c.num_key_value_heads,
    ...("q_lora_rank" in c ? deepseek(c, check) : grouped(c, check)),
  }
}
