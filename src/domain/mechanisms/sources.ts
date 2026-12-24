import { attentionSink } from "./terms.ts"
import type { StepId, Step } from "../steps.ts"
import type { Phase, Model, Layer } from "../model.ts"

export type Implementation = {
  backend: "vLLM" | "Ascend" | "SGLang"
  title: string
  path: string
  note?: string
}

// Paths are relative to vllm/ or vllm_ascend/ in the revisions pinned in docs/sources.json.
// A source describes a possible implementation, not the user's runtime configuration.
function vllm(path: string, title: string, note?: string): Implementation {
  return { backend: "vLLM", path, title, note }
}
function ascend(path: string, title: string, note?: string): Implementation {
  return { backend: "Ascend", path, title, note }
}

const gqa = "TP 按查询头切分。KV 头数足够时按头切分，少于 TP 数时复制 KV 头，两者须满足相应的整除关系。"
const dense = "Gate 和 Up 使用合并的列并行投影，Down 使用行并行投影。"
const qwenNext = "model_executor/models/qwen3_next.py"
const qwenMoe = "model_executor/models/qwen3_moe.py"

function qwen(m: Model, l: Layer, s: Step) {
  if (m.gated && s.part === "mhc")
    return vllm("models/qwen4_exp/common/hyperconnection.py#L213-L255", "GatedResidual")
  if (l.ple && s.part === "engram")
    return vllm(
      "models/qwen4_exp/nvidia/ple_layer.py#L415-L462",
      "Qwen4ExpPLELayer.forward",
      "序列并行下只为短卷积汇集全部 Token，卷积输出切分后在各分片与残差相加。",
    )
  if (s.id === "attn") {
    if (l.attention === "QSA") return vllm("models/qwen4_exp/nvidia/qsa.py#L674", "Qwen4ExpQSAAttention")
    if (l.attention === "GDN")
      return vllm(
        "model_executor/layers/mamba/gdn/qwen_gdn_linear_attn.py#L711",
        "QwenGatedDeltaNetAttention",
      )
    if (m.modelType === "qwen3")
      return vllm("model_executor/models/qwen3.py#L133-L234", "Qwen3Attention", gqa)
    if (m.modelType === "qwen3_moe") return vllm(qwenMoe + "#L251-L346", "Qwen3MoeAttention", gqa)
    return vllm(qwenNext + "#L297-L497", "Qwen3NextAttention", gqa)
  }
  if (s.id === "ffn") {
    if (m.gated)
      return vllm(
        "models/qwen4_exp/nvidia/model.py#L271-L279",
        "Qwen4ExpDecoderLayer",
        "根据所选后端构造 MegaMoE 或 SparseMoE 模块。",
      )
    if (m.modelType === "qwen3") return vllm("model_executor/models/qwen3.py#L81-L117", "Qwen3MLP", dense)
    if (m.modelType === "qwen3_moe")
      return vllm(
        qwenMoe + "#L140-L248",
        "Qwen3MoeSparseMoeBlock",
        "EP 按物理专家分配。开启序列并行后按 Token 切分输入，专家计算后再用 AllGather 汇总。",
      )
    return l.experts
      ? vllm(qwenNext + "#L139-L296", "Qwen3NextSparseMoeBlock")
      : vllm(qwenMoe + "#L90-L139", "Qwen3MoeMLP", dense)
  }
  if (m.modelType === "qwen3") return vllm("model_executor/models/qwen3.py#L235-L324", "Qwen3DecoderLayer")
  if (m.modelType === "qwen3_moe") return vllm(qwenMoe + "#L347-L427", "Qwen3MoeDecoderLayer")
  if (m.modelType === "qwen3_next") return vllm(qwenNext + "#L498-L658", "Qwen3NextDecoderLayer")
  return vllm("model_executor/models/qwen3_5.py#L126-L221", "Qwen3_5DecoderLayer")
}

function kimi(l: Layer, s: Step) {
  const base = "models/kimi_k3/nvidia/"
  if (s.id === "attn") {
    if (l.attention === "KDA") return vllm(base + "kda.py#L573", "KimiK3DeltaAttention")
    if (l.attention === "DSA") return vllm(base + "dsa.py#L425", "KimiK3DSAAttention")
    return vllm(base + "mla.py#L131", "MultiHeadLatentAttention")
  }
  if (s.id === "ffn")
    return l.experts
      ? vllm(
          base + "model.py#L366-L685",
          "KimiMoE",
          "MegaMoE 需要启用 EP，且要求 SiTU、潜空间投影和单组 Top-K 路由。",
        )
      : vllm(base + "model.py#L204-L309", "KimiMLP")
  return vllm(
    base + "model.py#L686-L970",
    "KimiDecoderLayer",
    "该层的 SP 条件为 PP = 1、启用 EP、TP > 1，同时使用 MegaMoE 或满足 DP > 1。",
  )
}

function hunyuan(m: Model, l: Layer, s: Step, path: number) {
  const flash = m.hy4?.flash
  if (s.part === "mhc") return vllm("models/hy_v4/nvidia/hc.py#L473", "IHCBoundary")
  if (s.part === "engram") return vllm("models/hy_v4_flash/common/engram.py#L318", "FlashEngram")
  if (s.id === "ffn")
    return flash
      ? l.experts
        ? vllm("models/hy_v4_flash/nvidia/moe.py#L84", "HYV4FlashMoE")
        : vllm("models/hy_v4_flash/nvidia/moe.py#L58", "HYV4FlashFeedForward")
      : l.experts
        ? vllm("models/hy_v4/nvidia/moe.py#L69", "HYV4MoEFused")
        : vllm("models/hy_v4/nvidia/moe.py#L23", "HYV4FeedForward")
  if (path === 1 && l.attention === "DSA" && flash)
    return vllm("models/hy_v4_flash/nvidia/compressed_indexer.py#L33", "FlashCompressedIndexer")
  return flash
    ? vllm("models/hy_v4_flash/nvidia/attention.py#L37", "HYV4FlashAttention")
    : vllm("models/hy_v4/nvidia/attention.py#L269", "HYV4MLAAttention")
}

// Keep the file, symbol and scope together whenever an implementation changes.
const v41 = "models/deepseek_v41/"
const mhc = [
  vllm(v41 + "nvidia/model.py#L698-L777", "DeepseekV4DecoderLayer"),
  ascend(v41 + "model.py#L1273-L1355", "DeepseekV41DecoderLayer"),
]
const locations: Record<StepId | "context" | "draft", Implementation[]> = {
  taps: [
    vllm(v41 + "nvidia/dspark.py#L231-L236", "combine_hidden_states"),
    ascend(v41 + "dspark.py#L347-L352", "combine_hidden_states"),
  ],
  context: [
    vllm(v41 + "nvidia/dspark.py#L239-L269", "precompute_and_store_context_kv"),
    ascend(v41 + "dspark.py#L390-L422", "precompute_and_store_context_kv"),
  ],
  draft: [
    vllm(v41 + "nvidia/dspark.py#L272-L330", "DSparkDeepseekV4Model.forward"),
    ascend(v41 + "dspark.py#L314-L342", "DeepseekV41DSparkModel.forward"),
  ],
  head: [
    vllm(v41 + "nvidia/dspark.py#L537-L565", "markov_embed · compute_confidence"),
    ascend(v41 + "dspark.py#L552-L560", "markov_embed · compute_confidence"),
  ],
  ffn: [
    vllm(v41 + "nvidia/model.py#L147-L224", "DeepseekV4MoE"),
    ascend(
      v41 + "model.py#L252-L369",
      "DeepseekV41MoE",
      "EP 按物理专家切分，每个分片根据 EP rank 计算本地专家区间。",
    ),
  ],
  read: mhc,
  mix: mhc,
  write: mhc,
  inject: mhc,
  memory: [
    vllm(v41 + "common/engram.py#L1893-L1969", "Engram.forward"),
    ascend(v41 + "engram/layer.py#L72-L109", "AscendEngram.forward"),
  ],
  attn: [
    vllm(v41 + "attention.py#L464-L505", "DeepseekV4Attention"),
    ascend(
      v41 + "model.py#L521-L583",
      "init_attention_projections",
      `TP 切分查询头和输出投影分组，每个分片保留本地头的 ${attentionSink}。`,
    ),
  ],
}
function flash(id: StepId, draft: boolean, phase: Phase) {
  const key = draft && id === "attn" ? (phase === "prefill" ? "context" : "draft") : id
  return locations[key]
}
export function sourcePath(id: StepId, draft: boolean, phase: Phase, backend: "vllm" | "ascend") {
  return flash(id, draft, phase)[backend === "vllm" ? 0 : 1].path.slice(v41.length)
}

export const fusionSources = [
  ascend(v41 + "model.py#L1221-L1227", "基础条件"),
  ascend(v41 + "model.py#L1297-L1376", "层内与跨层判断"),
  ascend(v41 + "model.py#L370-L404", "专家直写"),
]

// Families whose decoder classes share a file need only a symbol table.
type Anchor = readonly [number, string]
type Decoder = { attention: Anchor; dense?: Anchor; moe: Anchor; residual: Anchor }
const decoders: Partial<Record<string, Decoder>> = {
  minimax_m2: {
    attention: [137, "MiniMaxM2Attention"],
    moe: [70, "MiniMaxM2MoE"],
    residual: [249, "MiniMaxM2DecoderLayer"],
  },
  hy_v3: {
    attention: [219, "HYV3Attention"],
    dense: [85, "HYV3FeedForward"],
    moe: [125, "HYV3MoEFused"],
    residual: [363, "HYV3DecoderLayer"],
  },
  glm4_moe: {
    attention: [226, "Glm4MoeAttention"],
    dense: [81, "Glm4MoeMLP"],
    moe: [120, "Glm4MoE"],
    residual: [324, "Glm4MoeDecoderLayer"],
  },
  glm4_moe_lite: {
    attention: [104, "Glm4MoeLiteMLAAttention"],
    dense: [88, "Glm4MoeLiteMLP"],
    moe: [92, "Glm4MoeLite"],
    residual: [108, "Glm4MoeLiteDecoderLayer"],
  },
}

export function implementations(m: Model, l: Layer, s: Step, phase: Phase, path = 0): Implementation[] {
  if (m.flash) return flash(s.id, l.draft, phase)
  if (m.loop && m.implementation)
    return [
      {
        backend: "SGLang",
        title: "GLM-5.4 · Inside the second pass",
        path: m.implementation,
        note: "文章覆盖循环区共享权重、索引复用和第二轮局部注意力，仅作模型级参考。",
      },
    ]
  if (m.hy4) return [hunyuan(m, l, s, path)]
  if (m.kimi) return [kimi(l, s)]
  if (m.modelType.startsWith("qwen")) {
    const sources = [qwen(m, l, s)]
    if (m.modelType === "qwen3_5_text")
      sources.push(
        ascend(
          "patch/worker/patch_qwen3_5.py#L74-L130",
          "enable_dense_sp",
          "标准 Worker 补丁支持下，TP > 1、PP = 1 且开启 FlashComm1 时启用稠密 SP。注意力前汇集序列，投影后按序列做 ReduceScatter。",
        ),
      )
    return sources
  }
  const ffn = s.id === "ffn"
  const attention = s.id === "attn"
  if (m.modelType === "deepseek_v4") {
    const name = attention ? "DeepseekV4Attention" : ffn ? "DeepseekV4MoE" : "DeepseekV4DecoderLayer"
    return [
      vllm(
        "models/deepseek_v4/" +
          (attention ? "attention.py#L137" : ffn ? "nvidia/model.py#L215" : "nvidia/model.py#L597"),
        name,
      ),
      ascend("models/deepseek_v4/model.py#L" + (attention ? 486 : ffn ? 289 : 693), name),
    ]
  }
  if (m.modelType === "deepseek_v32" || m.modelType === "glm_moe_dsa")
    return [
      attention
        ? vllm("models/deepseek_v32/attention.py#L125-L250", "DeepseekV32Attention")
        : vllm(
            "models/deepseek_v32/nvidia/model.py#L59-L171",
            "DeepseekV32DecoderLayer",
            ffn ? (l.experts ? "路由分支调用 DeepseekV2MoE。" : "稠密分支调用 DeepseekV2MLP。") : undefined,
          ),
    ]
  if (m.modelType === "kimi_k2")
    return [
      attention
        ? vllm("model_executor/models/deepseek_v2.py#L939-L1188", "DeepseekV2MLAAttention")
        : ffn
          ? l.experts
            ? vllm("model_executor/models/deepseek_v2.py#L294-L457", "DeepseekV2MoE")
            : vllm("model_executor/models/deepseek_v2.py#L247-L293", "DeepseekV2MLP")
          : vllm("model_executor/models/deepseek_v2.py#L1189-L1369", "DeepseekV2DecoderLayer"),
    ]
  if (m.swigluOai) {
    const base = "models/minimax_m3/nvidia/model.py#L"
    if (ffn) return [l.experts ? vllm(base + "488", "MiniMaxM3MoE") : vllm(base + "406", "MiniMaxM3MLP")]
    if (attention)
      return [
        l.attention === "MSA"
          ? vllm(base + "843", "MiniMaxM3SparseAttention")
          : vllm(base + "736", "MiniMaxM3Attention"),
      ]
    return [vllm(base + "1230", "MiniMaxM3DecoderLayer")]
  }
  const decoder = decoders[m.modelType]
  if (decoder) {
    const [line, title] = attention
      ? decoder.attention
      : ffn
        ? !l.experts && decoder.dense
          ? decoder.dense
          : decoder.moe
        : decoder.residual
    return [vllm(`model_executor/models/${m.modelType}.py#L${line}`, title)]
  }
  return m.implementation ? [vllm(m.implementation, "模型入口")] : []
}
