import anchors from "../../generated/anchors.json" with { type: "json" }
import { usesOffsetNorm, residualPlan, type Layer, type Model } from "../model.ts"
import type { StepId } from "../steps.ts"
import { ascend as source, type Implementation } from "./sourceLinks.ts"

function reference(symbol: keyof typeof anchors.ascend, note: string): Implementation {
  return {
    backend: "Ascend",
    kind: "code",
    path: anchors.ascend[symbol],
    title: symbol,
    note,
    scope: "common",
  }
}

function sfa(l: Layer) {
  const shared = l.selection !== null && l.selection !== l.index
  return [
    source(
      "compute",
      anchors.ascend["AscendSFAImpl._forward_impl"],
      "AscendSFAImpl._forward_impl",
      shared
        ? `复用 Layer ${l.selection} 的 Top-K 位置，稀疏注意力仍读取本层 KV。`
        : "Indexer 选出 Top-K 位置，稀疏注意力据此读取本层 KV，再升维还原 V。",
    ),
    shared
      ? source(
          "dispatch",
          anchors.ascend["_should_skip_indexer_init"],
          "_should_skip_indexer_init",
          "主干层启用 Top-K 复用且配置标明 shared 时，才跳过 Indexer 初始化。",
        )
      : source(
          "partial",
          anchors.ascend["AscendSFAIndexerBackend.forward"],
          "AscendSFAIndexerBackend.forward",
          "默认分支将索引 Q、权重、Key 缓存和 Top-K 上限交给设备算子选取位置。",
        ),
    ...(shared
      ? [
          source(
            "partial",
            anchors.ascend["AscendSFAImpl._get_indexcache_topk_indices"],
            "AscendSFAImpl._get_indexcache_topk_indices",
            "启用 skip_topk 后，按当前 Token 数读取共享位置缓冲区。这里不重算分数。",
          ),
        ]
      : []),
    source(
      "dispatch",
      anchors.ascend["AscendSFAImpl._execute_sparse_flash_attention_process"],
      "AscendSFAImpl._execute_sparse_flash_attention_process",
      "传入当前层 KV 和已选位置，按缓存格式及旋转维度调用稀疏注意力。",
    ),
  ]
}

function miniMax(m: Model, l: Layer, id: StepId) {
  if (id === "attn" && l.attention === "MSA")
    return [
      source(
        "compute",
        anchors.ascend["MiniMaxM3SparseAttention.forward"],
        "MiniMaxM3SparseAttention.forward",
        "按融合条件选择 MSA 准备路径，使用索引 Q、K 执行稀疏注意力。",
      ),
    ]
  if (id === "attn" && l.attention === "GQA")
    return [
      source(
        "compute",
        anchors.ascend["MiniMaxM3Attention.forward"],
        "MiniMaxM3Attention.forward",
        "拆分 QKV，对 Q、K 做归一化和旋转后计算普通注意力。",
      ),
    ]
  if (id === "ffn")
    return l.experts
      ? [
          source(
            "compute",
            anchors.ascend["MiniMaxM3MoE.forward"],
            "MiniMaxM3MoE.forward",
            "按专家模块是否内置路由，传递隐藏状态或独立计算路由分数。",
          ),
        ]
      : [
          source(
            "compute",
            anchors.ascend["MiniMaxM3MLP.forward"],
            "MiniMaxM3MLP.forward",
            "合并 Gate 和 Up 投影。启用序列并行时，先 AllGather 输入，降维后再 ReduceScatter。",
          ),
          source(
            "partial",
            anchors.ascend["MiniMaxM3SwiGLUOAI.forward"],
            "MiniMaxM3SwiGLUOAI.forward",
            "按量化配置选择 MX 融合路径或带限幅的 SwiGLU。",
          ),
        ]
  if (id === "write" && l.index === m.layers.length - 1)
    return [
      source(
        "compute",
        anchors.ascend["MiniMaxM3Model.forward"],
        "MiniMaxM3Model.forward",
        "末层 FFN 输出和残差在最后一个 PP Stage 的模型归一化处相加。",
      ),
    ]
  if (id === "read" || id === "inject" || id === "mix" || id === "write")
    return [
      source(
        "compute",
        anchors.ascend["MiniMaxM3DecoderLayer.forward"],
        "MiniMaxM3DecoderLayer.forward",
        {
          read:
            l.index === 0
              ? "首层直接归一化输入并保留残差。"
              : "普通路径先累加上层 FFN 增量，再归一化。序列并行下可以与投影融合。",
          inject: "注意力输出与残差相加，保留归一化前的和。",
          mix: "取注意力后融合归一化的结果，送入前馈模块。",
          write: `本层分别返回 FFN 输出和残差，延至 Layer ${l.index + 1} 的输入处理处相加。`,
        }[id],
      ),
    ]
  return []
}

function hunyuan(l: Layer, id: StepId) {
  if (id === "memory" && l.memory)
    return [
      source(
        "dispatch",
        anchors.ascend["FlashEngram.forward"],
        "FlashEngram.forward",
        "按设备和批次选择查表路径，可向两条路径传入预取的嵌入。",
      ),
      source(
        "conditional",
        anchors.ascend["FlashEngram._forward_decode"],
        "FlashEngram._forward_decode",
        "Ascend 950 的 NPU Decode 在 Triton 可用且归一化参数匹配时，融合查表与归一化，再投影并执行门控更新。",
      ),
      source(
        "conditional",
        anchors.ascend["FlashEngram._forward_prefill"],
        "FlashEngram._forward_prefill",
        "Prefill 路径也处理未满足专用 Decode 条件的输入。",
      ),
    ]
  if (id === "attn" && (l.attention === "DSA" || l.attention === "SWA")) {
    const refs = [
      source(
        "compute",
        anchors.ascend["AscendHYV4FlashAttention.forward"],
        "AscendHYV4FlashAttention.forward",
        "从输入构造 Q 和低秩 KV，调用 PagedAttention，再执行输出门与投影。",
      ),
      source(
        "dispatch",
        anchors.ascend["FlashAttentionImpl.forward_paged"],
        "FlashAttentionImpl.forward_paged",
        "写入缓存，根据元数据选择 Graph 模式 Decode 或 Eager 模式路径。",
      ),
      source(
        "conditional",
        anchors.ascend["_attend_decode_request"],
        "_attend_decode_request",
        l.attention === "DSA"
          ? "Eager Decode 时，历史组超过上限才做稀疏选择，否则直接构造可见位置。按候选读取缓存并计算上下文。"
          : "Eager Decode 时，按窗口选取可见位置，从缓存读取对应行并计算上下文。",
      ),
    ]
    if (l.attention === "DSA")
      refs.push(
        source(
          "conditional",
          anchors.ascend["sparse_candidates"],
          "sparse_candidates",
          "IndexPool 的 Fallback 实现按完整历史组打分并展开选中组，再拼接当前组中已可见的位置。",
        ),
        source(
          "dispatch",
          anchors.ascend["_score_decode_pool"],
          "_score_decode_pool",
          "Decode 时按索引头数、分组比和上限选择原生 IndexPool 或 Fallback 实现。",
        ),
      )
    else
      refs.push(
        source(
          "partial",
          anchors.ascend["window_candidates"],
          "window_candidates",
          "从当前位置向前生成滑窗候选，负位置标记为无效。",
        ),
      )
    return refs
  }
  if (id === "read" || id === "mix")
    return [
      source(
        "conditional",
        anchors.ascend["FlashHCPreLayer._eager_forward"],
        "FlashHCPreLayer._eager_forward",
        "iHC 非融合路径根据展平的残差流计算读出门和写回门，按读出权重合并各路输入。",
      ),
      source(
        "conditional",
        anchors.ascend["FlashHCPreLayer.forward"],
        "FlashHCPreLayer.forward",
        "根据批次、精度与布局选择 Prefill 融合、Decode 尾部融合或非融合读出。",
      ),
      source(
        "conditional",
        anchors.ascend["AscendHYV4FlashDecoderLayer._forward_ihc"],
        "AscendHYV4FlashDecoderLayer._forward_ihc",
        "序列并行时衔接两次 iHC 读出和写回。非并行时可选 Mega mHC 或上游路径。",
      ),
    ]
  if (id === "inject" || id === "write")
    return [
      source(
        "compute",
        anchors.ascend["FlashHCLayer.post"],
        "FlashHCLayer.post",
        "按门值分发子层输出，与各路残差相加。融合路径受设备、布局和精度限制。",
      ),
    ]
  if (id === "ffn")
    return [
      l.experts
        ? source(
            "conditional",
            anchors.ascend["AscendFlashMoE.forward"],
            "AscendFlashMoE.forward",
            "Ascend 950 解码且启用输出归一化时，先合并专家结果再做 RMSNorm。其他情况调用父类。",
          )
        : source(
            "setup",
            anchors.ascend["AscendHYV4FlashDecoderLayer.__init__"],
            "AscendHYV4FlashDecoderLayer.__init__",
            "按层配置选择稠密前馈。此处展示模块绑定，计算由上游 HYV4FlashFeedForward 执行。",
          ),
    ]
  return []
}

// Matching shapes alone do not establish a model's upstream call path.
const standardGqa = new Set(["qwen3", "qwen3_moe", "minimax_m2", "glm4_moe", "hy_v3"])
const standardFfn = new Set([...standardGqa, "deepseek_v32", "glm_moe_dsa", "glm4_moe_lite", "kimi_k2"])

function normReferences(m: Model, l: Layer, id: "read" | "inject" | "mix" | "write") {
  const final = id === "write" && l.index === m.layers.length - 1
  if (final && m.modelType === "hy_v3") return []
  const location = {
    read:
      l.index === 0
        ? "首层 input_layernorm 只归一化输入，不执行残差加法。"
        : "本层 input_layernorm 先合入上层 FFN 输出，这里读取归一化结果。",
    inject: "取 post_attention_layernorm 的残差和，保留归一化前的值。",
    mix: "与注意力残差相加共用 post_attention_layernorm，这里取归一化结果送入 FFN。",
    write: final
      ? "最后一层 FFN 输出在模型末尾的 norm 中加回残差。这里仅对应加法。"
      : `FFN 输出延至 Layer ${l.index + 1} 的 input_layernorm 加回残差。这里仅对应加法。`,
  }
  const offset = usesOffsetNorm(m)
  const refs = [
    reference(
      offset ? "AscendGemmaRMSNorm.forward_oot" : "AscendRMSNorm.forward_oot",
      location[id] + (offset && (id === "read" || id === "mix") ? "缩放系数为 1 + γ。" : ""),
    ),
    reference("register_ascend_customop", "仅适用于启用对应自定义算子的路径。310P 等设备可能使用其他实现。"),
  ]
  if (final && ["deepseek_v32", "glm_moe_dsa", "kimi_k2"].includes(m.modelType))
    refs.push(reference("_patched_forward", "若启用 DeepseekV2Model 补丁，最后一个 PP Stage 在此传入残差。"))
  return refs
}

// Mirror the pinned is_fused_supported guard for the unsharded hidden dimension.
// keep >= 1 implies width / keep <= keep * width. Runtime layouts can still fall back.
function canReferenceTopK(m: Model, l: Layer) {
  const { count, keep } = m.routerGroups ?? { count: 1, keep: 1 }
  const width = m.dim / count
  return (
    keep >= 1 &&
    keep <= count &&
    Number.isInteger(width) &&
    width > 2 &&
    l.top >= 1 &&
    l.top <= l.experts &&
    l.top <= width / keep
  )
}

function ffnReferences(m: Model, l: Layer, op?: string) {
  if (!l.experts) {
    if (m.ffn?.situ || m.ffn?.expertLimit || m.swigluOai || (op && op !== "activation" && op !== "mul"))
      return []
    return [
      reference("AscendSiluAndMul.forward_oot", "仅对应普通稠密 SwiGLU 的激活与逐元素乘法，不含上下投影。"),
      reference("register_ascend_customop", "启用 SiluAndMul 自定义算子时的注册入口。"),
    ]
  }
  if (l.hash || (m.router !== "softmax" && m.router !== "sigmoid")) return []
  const refs: Implementation[] = []
  if ((!op || op === "top" || op === "weights") && canReferenceTopK(m, l)) {
    const mode = m.router === "softmax" ? "Softmax" : "Sigmoid 并重归一化"
    refs.push(
      reference(
        "AscendFusedTopKRouter._compute_native_routing",
        `融合路由使用 ${mode}。${m.routerGroups ? "分组选择对应 group_select_mode=1。" : ""}仅处理已有的路由分数。`,
      ),
      reference(
        "create_ascend_fused_moe_router",
        "自定义路由或 310P 兼容路径可能改用其他实现。Sigmoid 路由必须启用重归一化。",
      ),
      reference(
        "AscendFusedTopKRouter.is_fused_supported",
        "按运行时输入维度、分组数和 Top-K 判断是否支持融合。不满足条件时走 Fallback。",
      ),
    )
  }
  if (!op || op === "dispatch")
    refs.push(
      reference(
        "AscendRoutedExperts._forward_with_preselected_comm",
        "将选中专家和权重交给当前量化方法。具体专家内核和通信方式取决于运行配置。",
      ),
      reference("_ascend_FusedMoE", "FusedMoE 的替换入口。专家分发与实际量化内核分开选择。"),
    )
  return refs
}

export function ascendSparse(m: Model, l: Layer, id: StepId, op?: string): Implementation[] {
  if (l.draft || m.loop || m.modelType === "glm_loop_text") return []
  if (m.modelType === "hy_v4_flash") return hunyuan(l, id)
  if (m.modelType === "minimax_m3_vl") return miniMax(m, l, id)
  if (id === "attn") {
    if (l.attention === "DSA" && (m.modelType === "deepseek_v32" || m.modelType === "glm_moe_dsa"))
      return sfa(l)
    const core = !op || ["attn-score", "softmax", "reduce"].includes(op)
    if (l.attention === "MLA" && (m.modelType === "glm4_moe_lite" || m.modelType === "kimi_k2")) {
      const refs =
        m.modelType === "glm4_moe_lite"
          ? [
              source(
                "setup",
                anchors.ascend["DeepseekV3XliteModel._build_model_config"],
                "DeepseekV3XliteModel._build_model_config",
                "仅适用于 Xlite 适配器。GLM-4 MoE Lite 在这里绑定 MLA 类型和低秩缓存参数。",
              ),
            ]
          : []
      if (core)
        refs.push(
          reference(
            "AscendMLAImpl.forward",
            "启用普通 MLA 且未使用稀疏或压缩后端时，Prefill 和 Decode 分别执行。Decode 可另选外部 FlashMLA。",
          ),
          reference("AscendMultiHeadLatentAttention.forward", "MLA 自定义算子的前向入口。"),
          reference("mla_forward", "从执行上下文取得当前层并调用后端实现。"),
          reference("NPUPlatform._select_attn_backend_cls", "按 MLA、稀疏和压缩标志选择注意力后端。"),
          reference("AscendMLABackend.get_impl_cls", "未启用解码上下文并行时选择常规实现。"),
        )
      return refs
    }
    if (
      core &&
      standardGqa.has(m.modelType) &&
      l.attention === "GQA" &&
      !m.window &&
      m.heads > 0 &&
      m.kvHeads > 0 &&
      m.heads % m.kvHeads === 0
    )
      return [
        reference(
          "AscendAttentionBackendImpl.forward_impl",
          "普通 GQA 后端仅在无滑窗的纯 Decode 批次中可按配置走 PagedAttention。其余走融合注意力，不含 QKV 投影或输出投影。",
        ),
        reference("NPUPlatform._select_attn_backend_cls", "仅对应常规后端。启用其他注意力后端时不适用。"),
        reference("AscendAttentionBackend.get_impl_cls", "开启 QFA INT8 KV 量化时会改用其他实现。"),
      ]
    return []
  }
  if (id === "ffn" && standardFfn.has(m.modelType)) return ffnReferences(m, l, op)
  if (
    (id === "read" || id === "mix" || id === "write" || id === "inject") &&
    (standardFfn.has(m.modelType) || m.modelType === "qwen3_next") &&
    residualPlan(m).kind === "Residual" &&
    (!op || op === (id === "read" || id === "mix" ? "norm" : "sum"))
  )
    return normReferences(m, l, id)
  return []
}
