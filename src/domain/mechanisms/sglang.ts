import anchors from "../../generated/anchors.json" with { type: "json" }
import type { Layer, Model } from "../model.ts"
import type { StepId } from "../steps.ts"
import type { Implementation } from "./sourceLinks.ts"

type Role = NonNullable<Implementation["role"]>
type SymbolKey = keyof typeof anchors.sglang

function code(path: string, title: string, role: Role, note?: string): Implementation {
  return { backend: "SGLang", kind: "code", path, title, role, note }
}

function entry(key: SymbolKey, role: Role, note?: string) {
  return code(anchors.sglang[key], key, role, note)
}

// Several public forwards do little more than choose a runner. Keep both
// the selected example and the decision point, including its alternatives.
function routed(example: SymbolKey, dispatch: SymbolKey, note: string) {
  return [entry(example, "conditional", note), entry(dispatch, "dispatch", "按设备和执行配置选择专家路径。")]
}

function projected(core: SymbolKey, wrapper: SymbolKey) {
  return [
    entry(core, "partial", "接收准备好的 Q、K、V，调用注意力后端，再执行输出投影。"),
    entry(wrapper, "dispatch", "衔接输入准备与注意力计算。"),
  ]
}

export function deepseekFFN(l: Layer) {
  if (!l.experts) return [entry("DeepseekV2MLP.forward", "compute")]
  const refs = routed(
    "DeepseekV2MoE.forward_normal",
    "DeepseekV2MoE.forward",
    "常规路径执行专家选择与计算。部分配置会将结果合并延迟到层边界。",
  )
  refs.push(
    entry(
      "DeepseekV2MoE.gate_and_topk",
      "partial",
      l.hash ? "哈希层将 Token ID 一同交给 Top-K 路由。" : "计算路由分数，交给 Top-K 选择专家。",
    ),
  )
  if (l.shared)
    refs.push(
      entry(
        "DeepseekV2MoE._forward_shared_experts",
        "conditional",
        "单独计算共享专家时使用。融合路径可跳过此调用。",
      ),
    )
  return refs
}

function qwenFFN(l: Layer) {
  return l.experts
    ? [entry("Qwen2MoeSparseMoeBlock.forward", "compute")]
    : [entry("Qwen2MoeMLP.forward", "compute")]
}

function absorb() {
  return entry(
    "DeepseekMLAForwardMixin.forward_absorb_core",
    "conditional",
    "Absorbed MLA 的常规分支将 Q、Latent 和可选索引交给注意力后端。融合与并行路径可能使用其他分支。",
  )
}

function mla(l: Layer) {
  if (l.attention !== "MLA" && l.attention !== "DSA") return []
  const shared = l.selection !== null && l.selection !== l.index
  const note =
    l.attention === "MLA"
      ? "串联输入准备与后端调用，实际路径由注意力后端选择。"
      : shared
        ? `将上游索引交给准备阶段。本层读取 L${l.selection} 的 Top-K 位置。`
        : "在输入准备阶段生成当前层的 Top-K 位置，再调用注意力后端。"
  const refs = [entry("DeepseekV2AttentionMLA.forward", "dispatch", note), absorb()]
  if (l.attention === "DSA")
    refs.push(
      entry(
        "DeepseekMLAForwardMixin.forward_absorb_prepare",
        "conditional",
        shared
          ? "Absorbed MLA 的双 Stream (TBO) 分支读取传入的 Top-K 索引。"
          : "Absorbed MLA 的双 Stream (TBO) 分支调用 Indexer。",
      ),
      code(
        anchors.sglang["DeepseekV2AttentionMLA.__init__.setup"],
        "DeepseekV2AttentionMLA.__init__",
        "setup",
        "根据 skip_topk 配置决定是否创建索引器。",
      ),
    )
  return refs
}

function mqa(l: Layer) {
  const shared = l.attention === "CSA2"
  const refs = [
    entry(
      "MQALayer.forward",
      "compute",
      shared
        ? `V4.1 的全局 KV 来自 L${l.kv}，Top-K 位置来自 L${l.selection}。`
        : l.attention === "SWA"
          ? "滑窗层调用 MQA 前向，不使用压缩 KV 分支。"
          : "准备 Q 与缓存，调用注意力后端，再进行输出投影。",
    ),
  ]
  if (l.attention === "SWA") return refs
  if (l.kv === l.index || l.selection === l.index)
    refs.push(
      entry(
        "MQALayer._forward_prepare",
        "conditional",
        shared
          ? l.kv === l.index
            ? "常规准备路径按本层绑定的压缩器和索引器计算来源数据。"
            : "本层只生成索引，全局 KV 由其他层提供。"
          : l.attention === "HCA"
            ? "常规准备路径仅执行 KV 压缩。"
            : "常规准备路径执行索引和 KV 压缩。",
      ),
    )
  if (l.attention === "CSA")
    refs.push(
      code(
        anchors.sglang["C4IndexerBackendMixin.forward_c4_indexer.run_topk_transform"],
        "C4IndexerBackendMixin · run_topk_transform",
        "partial",
        "4 倍压缩路径中，按索引后端选择 Top-K 方法。",
      ),
    )
  refs.push(
    entry(
      "MQALayer.__init__",
      "setup",
      shared
        ? "按两组来源层分别绑定压缩器和索引器。"
        : "压缩比为 4 或 128 时创建压缩器，只有 4 倍压缩分支创建 C4Indexer。",
    ),
  )
  return refs
}

type ResidualStep = "read" | "inject" | "mix" | "write"

function deepseekResidual(m: Model, l: Layer, id: ResidualStep) {
  const layer = entry(
    "DeepseekV4CudaDecoderLayer.forward",
    "boundary",
    "CUDA 层在注意力和前馈前后交接多流残差。",
  )
  if (id === "read" || id === "mix")
    return [
      m.flash
        ? entry(
            "mhc._combine",
            "conditional",
            id === "read" && l.index === 0
              ? "首层没有上游 pre 读出系数，常规分支直接归一化第一个残差流。"
              : "使用上游 pre 读出系数合并残差流。若上一步已完成归一化或量化，可直接使用其结果。",
          )
        : entry(
            "DeepseekV4DecoderLayerBase.hc_pre",
            "compute",
            "V4 在当前子层生成读写系数并合并残差流。归一化可在此融合或交给调用方。",
          ),
      entry("HcReadCall.read", "dispatch", "按系数来源选择读出路径，并保留本次写回所需的状态。"),
      layer,
    ]
  return [
    !m.flash
      ? entry("mhc.post", "compute", "按写回门分配子层输出，与混合后的残差流相加。设备和批量决定所用内核。")
      : id === "inject"
        ? entry(
            "mhc.run_attn_post",
            "compute",
            "处理注意力写回。接收到可融合的输出时，可同时完成 AllReduce 与下游归一化。",
          )
        : entry(
            "mhc.run_moe_post",
            "compute",
            "处理专家输出写回。按返回值和设备能力判断是否融合专家结果合并。",
          ),
    entry("HcUpdate.post", "dispatch", "按 pre 读出系数来源及子层类型选择写回函数。"),
    layer,
  ]
}

function hyResidual(id: ResidualStep) {
  const layer = entry(
    "HYV4DecoderLayer.forward",
    "boundary",
    "注意力和前馈分别通过 prepare 与 finish 交接残差。",
  )
  const fused = id === "inject" || id === "mix"
  const op =
    id === "read" || id === "mix"
      ? entry(
          "HYV4HCLayer.pre",
          fused ? "conditional" : "compute",
          fused ? "未融合时单独读出前馈输入。" : "按门值读出注意力输入并返回写回门。",
        )
      : entry(
          "HYV4HCLayer.post",
          fused ? "conditional" : "compute",
          fused ? "未融合时单独写回注意力输出。" : "将前馈输出按门值分配并加回各路残差。",
        )
  if (!fused) return [op, layer]
  return [
    entry(
      "HYV4HCLayer.post_pre",
      "compute",
      "注意力写回和前馈读出共用该入口。融合不可用时，依次调用 post 和 pre。",
    ),
    op,
    layer,
  ]
}

// Flash hands off the FFN output, gates and optional normalization. An
// Engram boundary needs materialized streams before the next attention read.
function hyFlashResidual(m: Model, l: Layer, id: ResidualStep) {
  const layer = entry(
    "HYV4FlashDecoderLayer.forward",
    "boundary",
    "FFN 输出、写回门及可选的归一化模块随层输出一起传递。",
  )
  if (id !== "write")
    return [
      entry(
        "HYV4FlashDecoderLayer._ihc_pre",
        "partial",
        {
          read:
            l.index === 0
              ? "首层直接读出注意力输入并归一化。"
              : l.memory !== null
                ? "由条件记忆更新残差后读出注意力输入。此前已写回上一层的前馈输出。"
                : "先累加上一层的前馈输出，再读出注意力输入并归一化。",
          inject: "注意力输出与写回门传给 iHC 内核，写回与前馈读出共用一次调用。",
          mix: "从注意力写回后的多流残差读出前馈输入，并做输入归一化。",
        }[id],
      ),
      layer,
    ]
  const next = m.layers[l.index + 1]
  if (!next)
    return [
      entry(
        "HYV4FlashDecoderLayer._finish_post",
        "partial",
        "末层前馈结果在输出头之前写回。若仍有待执行的输出归一化，则先完成归一化。",
      ),
      entry("HYV4FlashModel.forward", "boundary", "模型退出层循环后调用 _finish_post，再读取输出头。"),
    ]
  return [
    next.memory !== null
      ? entry(
          "HYV4FlashDecoderLayer._finish_post",
          "partial",
          `L${next.index} 在条件记忆执行前先写回本层前馈结果。`,
        )
      : entry(
          "HYV4FlashDecoderLayer._ihc_pre",
          "partial",
          `本层前馈写回延迟到 L${next.index}，与其注意力输入读出一同执行。`,
        ),
    layer,
  ]
}

// The pinned config adapters normalize DeepseekV41ForCausalLM to DeepseekV4ForCausalLM
// and Qwen4MoeForConditionalGeneration to Qwen4ExpForConditionalGeneration.
export function sglangSources(m: Model, l: Layer, id: StepId): Implementation[] {
  if (l.draft) return []
  const ffn = id === "ffn"
  const residual = id === "read" || id === "inject" || id === "mix" || id === "write"
  switch (m.modelType) {
    case "deepseek_v4":
    case "deepseek_v41_text":
      if (id === "memory" && l.memory) return [entry("Engram.forward", "compute")]
      if (residual) return deepseekResidual(m, l, id)
      if (ffn) return deepseekFFN(l)
      return id === "attn" ? mqa(l) : []
    case "glm_moe_dsa":
    case "deepseek_v32":
    case "kimi_k2":
      return ffn ? deepseekFFN(l) : id === "attn" ? mla(l) : []
    case "glm4_moe_lite":
      if (ffn)
        return l.experts
          ? routed(
              "Glm4MoeLiteSparseMoeBlock.forward_normal",
              "Glm4MoeLiteSparseMoeBlock.forward",
              "单 Stream 路径计算路由、选中专家及共享分支。",
            )
          : [entry("Glm4MoeLiteMLP.forward", "compute")]
      return id === "attn" ? mla(l) : []
    case "glm4_moe":
      if (ffn)
        return l.experts
          ? routed(
              "Glm4MoeSparseMoeBlock.forward_normal",
              "Glm4MoeSparseMoeBlock.forward",
              "单 Stream 路径计算路由、选中专家及共享分支。",
            )
          : [entry("Glm4MoeMLP.forward", "compute")]
      return id === "attn" ? projected("Glm4MoeAttention.forward_core", "Glm4MoeAttention.forward") : []
    case "qwen3":
      if (ffn) return [entry("Qwen2MLP.forward", "compute", "Qwen3 将这个类导入为 Qwen3MLP。")]
      return id === "attn" ? [entry("Qwen3Attention.forward", "compute")] : []
    case "qwen3_moe":
      if (ffn)
        return l.experts
          ? routed(
              "Qwen3MoeSparseMoeBlock.forward_normal",
              "Qwen3MoeSparseMoeBlock.forward",
              "常规专家路径，不含 MegaMoE 或跨设备分发。",
            )
          : qwenFFN(l)
      return id === "attn" ? projected("Qwen3MoeAttention.forward_core", "Qwen3MoeAttention.forward") : []
    case "qwen3_next":
      if (ffn) return qwenFFN(l)
      if (id !== "attn") return []
      return l.attention === "GDN"
        ? [entry("Qwen3GatedDeltaNet.forward", "compute")]
        : [entry("Qwen3HybridAttentionDecoderLayer.self_attention", "compute")]
    case "qwen3_5_text":
    case "qwen3_5_moe_text":
      if (ffn) return qwenFFN(l)
      if (id !== "attn") return []
      return l.attention === "GDN"
        ? [entry("Qwen3_5GatedDeltaNet.forward", "compute")]
        : [entry("Qwen3_5AttentionDecoderLayer.self_attention", "compute")]
    case "qwen4_exp_text":
    case "qwen4_moe_text":
      if (id === "memory" && l.ple) return [entry("Qwen4ExpPLELayer.forward", "compute")]
      if (ffn)
        return [
          entry(
            "Qwen2MoeSparseMoeBlock.forward",
            "conditional",
            "沿用 Qwen3.5 解码层的 MoE。单 Token 解码满足条件时可走专用路径。",
          ),
          entry(
            "Qwen4ExpLayerExtensionMixin._run_ffn_stage",
            "dispatch",
            "选择解码专用路径或常规 FFN，并交接残差。",
          ),
        ]
      if (id !== "attn") return []
      return l.attention === "QSA"
        ? [
            entry(
              "Qwen4ExpAttentionDecoderLayer.self_attention",
              "compute",
              "QSA 分支计算 Top-K，并将索引交给注意力后端。",
            ),
          ]
        : [
            entry("Qwen3_5GatedDeltaNet.forward", "compute", "线性解码层继承 Qwen3.5 的 GDN 模块。"),
            entry("Qwen4ExpLinearDecoderLayer.forward", "boundary", "调用 linear_attn，将结果交给后续 FFN。"),
          ]
    case "minimax_m2":
      if (ffn)
        return routed(
          "MiniMaxM2MoE.forward_normal",
          "MiniMaxM2MoE.forward",
          "常规路径计算门控、Top-K 和专家输出。",
        )
      return id === "attn" ? projected("MiniMaxM2Attention.forward_core", "MiniMaxM2Attention.forward") : []
    case "minimax_m3_vl":
      if (ffn)
        return l.experts
          ? routed(
              "MiniMaxM3MoE.forward_normal",
              "MiniMaxM3MoE.forward",
              "常规专家与共享分支路径，不含 MegaMoE 和 DeepEP 分支。",
            )
          : [entry("MiniMaxM3MLP.forward", "compute")]
      if (id !== "attn") return []
      return [
        entry(
          "MiniMaxM3Attention.forward_core",
          "partial",
          l.attention === "MSA"
            ? "稀疏分支额外传入索引 Q、K，索引 V 由配置决定。"
            : "全注意力分支只传入 Q、K、V 和 Batch 元数据。",
        ),
      ]
    case "kimi_linear":
      if (ffn)
        return l.experts
          ? routed(
              "KimiK3MoE._forward_unfused",
              "KimiK3MoE.forward",
              "展示非融合分支，融合投影或分片执行时另行 Dispatch。",
            )
          : [entry("KimiK3MLP.forward", "compute")]
      if (id !== "attn") return []
      return l.attention === "KDA"
        ? [entry("KimiK3DeltaAttention.forward", "partial", "调用 KDA 主体并完成输出投影。")]
        : [
            entry(
              "KimiK3MLAAttention.forward",
              "dispatch",
              l.attention === "DSA"
                ? "K3.1 将 DSA 路径交给父类执行，可提前准备输出门。"
                : "准备可选的输出门，随后调用父类 MLA。",
            ),
            absorb(),
          ]
    case "hy_v3":
      if (ffn)
        return l.experts
          ? routed(
              "HYV3MoEFused._forward_single_stream",
              "HYV3MoEFused.forward",
              "单 Stream 路径计算路由和专家结果，CUDA Graph 捕获时可改走双 Stream (TBO)。",
            )
          : [entry("HYV3FeedForward.forward", "compute")]
      return id === "attn" ? [entry("HYV3Attention.forward", "compute")] : []
    case "hy_v4":
    case "hy_v4_vl":
      if (residual) return hyResidual(id)
      if (ffn) return deepseekFFN(l)
      return id === "attn"
        ? [
            entry(
              "HYV4Attention.forward_absorb_core",
              "dispatch",
              "Absorbed MLA 将筛选出的 Top-K 索引传给父类处理。",
            ),
            absorb(),
          ]
        : []
    case "hy_v4_flash":
      if (id === "memory" && l.memory) return [entry("FlashEngram.forward", "compute")]
      if (residual) return hyFlashResidual(m, l, id)
      if (ffn)
        return l.experts
          ? [entry("HYV4FlashMoE.forward", "compute")]
          : [
              entry("DeepseekV2MLP.forward", "compute", "父类执行稠密前馈。"),
              entry("HYV4FlashDenseMLP.forward", "partial", "调用父类 MLP 后按配置归一化。"),
            ]
      if (id !== "attn") return []
      return [
        entry("HYV4FlashAttention.forward", "dispatch", "调用父类稀疏 MLA，并按配置处理输出归一化。"),
        absorb(),
        l.attention === "SWA"
          ? entry("FlashWindowIndexer.forward", "partial", "仅生成因果窗口位置。")
          : entry("FlashIndexPool.forward", "partial", "更新索引缓存并选出 Top-K 位置。"),
      ]
    default:
      return []
  }
}
