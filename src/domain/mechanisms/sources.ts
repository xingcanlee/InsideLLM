import anchors from "../../generated/anchors.json" with { type: "json" }
import { sglangSources } from "./sglang.ts"
import { glmLoop } from "./glmLoopSources.ts"
import { ascendHybrid } from "./ascendHybrid.ts"
import { ascendSparse } from "./ascendSparse.ts"
import { deepseekSources } from "./deepseekSources.ts"
import type { Step } from "../steps.ts"
import { usesQwen3GemmaNorm, type Phase, type Model, type Layer } from "../model.ts"
import { vllm, type Implementation } from "./sourceLinks.ts"
export { sourceRoles, type Implementation } from "./sourceLinks.ts"
export { fusionSources, sourcePath } from "./deepseekSources.ts"
const gqa = "TP 按 Q 头切分。KV 头数足够时按头切分，少于 TP 数时复制 KV 头，两者须满足相应的整除关系。"
const dense = "Gate 和 Up 使用合并的列并行投影，Down 使用行并行投影。"

function qwen(m: Model, l: Layer, s: Step) {
  if (m.gated && s.part === "mhc")
    return vllm("compute", anchors.vllm["GatedResidual.mix-GatedResidual.combine"], "GatedResidual")
  if (l.ple && s.part === "engram")
    return vllm(
      "compute",
      anchors.vllm["Qwen4ExpPLELayer.forward"],
      "Qwen4ExpPLELayer.forward",
      "序列并行下只为短卷积 AllGather 全部 Token，卷积输出切分后在各分片与残差相加。",
    )
  if (s.id === "attn") {
    if (l.attention === "QSA")
      return vllm("compute", anchors.vllm["Qwen4ExpQSAAttention"], "Qwen4ExpQSAAttention")
    if (l.attention === "GDN")
      return vllm(
        "dispatch",
        anchors.vllm["QwenGatedDeltaNetAttention.forward"],
        "QwenGatedDeltaNetAttention.forward",
        "仅转发到设备所选的方法。",
      )
    if (m.modelType === "qwen3") return vllm("compute", anchors.vllm["Qwen3Attention"], "Qwen3Attention", gqa)
    if (m.modelType === "qwen3_moe")
      return vllm("compute", anchors.vllm["Qwen3MoeAttention"], "Qwen3MoeAttention", gqa)
    return vllm("compute", anchors.vllm["Qwen3NextAttention"], "Qwen3NextAttention", gqa)
  }
  if (s.id === "ffn") {
    if (m.gated)
      return vllm(
        "setup",
        anchors.vllm["Qwen4ExpDecoderLayer.__init__"],
        "Qwen4ExpDecoderLayer",
        "根据所选后端构造 MegaMoE 或 SparseMoE 模块。",
      )
    if (m.modelType === "qwen3") return vllm("compute", anchors.vllm["Qwen3MLP"], "Qwen3MLP", dense)
    if (m.modelType === "qwen3_moe")
      return vllm(
        "compute",
        anchors.vllm["Qwen3MoeSparseMoeBlock"],
        "Qwen3MoeSparseMoeBlock",
        "EP 按物理专家分配。开启序列并行后按 Token 切分输入，专家计算后再用 AllGather 汇总。",
      )
    return l.experts
      ? vllm("compute", anchors.vllm["Qwen3NextSparseMoeBlock"], "Qwen3NextSparseMoeBlock")
      : vllm("compute", anchors.vllm["Qwen3MoeMLP"], "Qwen3MoeMLP", dense)
  }
  if (m.modelType === "qwen3") return vllm("compute", anchors.vllm["Qwen3DecoderLayer"], "Qwen3DecoderLayer")
  if (m.modelType === "qwen3_moe")
    return vllm("compute", anchors.vllm["Qwen3MoeDecoderLayer"], "Qwen3MoeDecoderLayer")
  return vllm("compute", anchors.vllm["Qwen3NextDecoderLayer"], "Qwen3NextDecoderLayer")
}

function kimi(l: Layer, s: Step) {
  if (s.id === "attn") {
    if (l.attention === "KDA")
      return vllm("compute", anchors.vllm["KimiK3DeltaAttention.forward"], "KimiK3DeltaAttention")
    if (l.attention === "DSA")
      return vllm("compute", anchors.vllm["KimiK3DSAAttention.forward"], "KimiK3DSAAttention")
    return vllm("compute", anchors.vllm["MultiHeadLatentAttention.forward"], "MultiHeadLatentAttention")
  }
  if (s.id === "ffn")
    return l.experts
      ? vllm(
          "compute",
          anchors.vllm["KimiMoE"],
          "KimiMoE",
          "MegaMoE 需要启用 EP，且要求 SiTU、Latent 投影和单组 Top-K 路由。",
        )
      : vllm("compute", anchors.vllm["KimiMLP"], "KimiMLP")
  return vllm(
    "boundary",
    anchors.vllm["KimiDecoderLayer"],
    "KimiDecoderLayer",
    "该层的 SP 条件为 PP = 1、启用 EP、TP > 1，同时使用 MegaMoE 或满足 DP > 1。",
  )
}

function hunyuan(m: Model, l: Layer, s: Step, path: number) {
  const flash = m.hy4?.flash
  if (s.part === "mhc") return vllm("conditional", anchors.vllm["IHCBoundary"], "IHCBoundary")
  if (s.part === "engram") return vllm("compute", anchors.vllm["FlashEngram"], "FlashEngram")
  if (s.id === "ffn")
    return flash
      ? l.experts
        ? vllm("compute", anchors.vllm["HYV4FlashMoE"], "HYV4FlashMoE")
        : vllm("compute", anchors.vllm["HYV4FlashFeedForward"], "HYV4FlashFeedForward")
      : l.experts
        ? vllm("compute", anchors.vllm["HYV4MoEFused"], "HYV4MoEFused")
        : vllm("compute", anchors.vllm["HYV4FeedForward"], "HYV4FeedForward")
  if (path === 1 && l.attention === "DSA" && flash)
    return vllm("partial", anchors.vllm["FlashCompressedIndexer"], "FlashCompressedIndexer")
  return flash
    ? vllm("compute", anchors.vllm["HYV4FlashAttention"], "HYV4FlashAttention")
    : vllm("compute", anchors.vllm["HYV4MLAAttention"], "HYV4MLAAttention")
}

// Families whose decoder classes share a file need only a symbol table.
type Anchor = keyof typeof anchors.vllm
type Decoder = { attention: Anchor; dense?: Anchor; moe: Anchor; residual: Anchor }
const decoders: Partial<Record<string, Decoder>> = {
  minimax_m2: {
    attention: "MiniMaxM2Attention",
    moe: "MiniMaxM2MoE",
    residual: "MiniMaxM2DecoderLayer",
  },
  hy_v3: {
    attention: "HYV3Attention",
    dense: "HYV3FeedForward",
    moe: "HYV3MoEFused",
    residual: "HYV3DecoderLayer",
  },
  glm4_moe: {
    attention: "Glm4MoeAttention",
    dense: "Glm4MoeMLP",
    moe: "Glm4MoE",
    residual: "Glm4MoeDecoderLayer",
  },
  glm4_moe_lite: {
    attention: "Glm4MoeLiteMLAAttention",
    dense: "Glm4MoeLiteMLP",
    moe: "Glm4MoeLite",
    residual: "Glm4MoeLiteDecoderLayer",
  },
}

// On these decoders the final FFN sum happens in the model, outside the layer.
const finalWrites: Partial<Record<string, keyof typeof anchors.vllm>> = {
  qwen3: "Qwen3Model.forward",
  qwen3_moe: "Qwen3MoeModel.forward",
  qwen3_next: "Qwen3NextModel.forward",
  qwen3_5_text: "Qwen3NextModel.forward",
  qwen3_5_moe_text: "Qwen3NextModel.forward",
  minimax_m3_vl: "MiniMaxM3Model.forward",
  minimax_m2: "MiniMaxM2Model.forward",
  glm4_moe: "Glm4MoeModel.forward",
  glm4_moe_lite: "Glm4MoeLiteModel.forward",
  hy_v3: "HYV3Model.forward",
  deepseek_v32: "DeepseekV2Model.forward",
  glm_moe_dsa: "DeepseekV2Model.forward",
  kimi_k2: "DeepseekV2Model.forward",
}

function mlaSources() {
  return [
    vllm(
      "compute",
      anchors.vllm["MultiHeadLatentAttentionWrapper.forward"],
      "MultiHeadLatentAttentionWrapper.forward",
      "常规 MLA 的低秩投影、旋转和后端调用。仅在启用稀疏且未复用索引时调用 Indexer。",
    ),
    vllm(
      "dispatch",
      anchors.vllm["DeepseekV2MLAAttention"],
      "DeepseekV2MLAAttention.forward",
      "解码层将输入转给 mla_attn。",
    ),
  ]
}

function vllmSources(m: Model, l: Layer, s: Step, path: number): Implementation[] {
  const finalWrite = finalWrites[m.modelType]
  if (!l.draft && s.id === "write" && l.index === m.layers.length - 1 && finalWrite)
    return [
      vllm(
        "compute",
        anchors.vllm[finalWrite],
        finalWrite,
        m.modelType === "hy_v3"
          ? "末层先执行 hidden_states + residual，再单独归一化。残差相加不经过融合 RMSNorm。"
          : "最后一个 PP Stage 把 FFN 输出和残差一同传给末尾的 norm，在此完成相加。",
      ),
    ]
  if (m.hy4) {
    if (s.part === "mhc")
      return [
        vllm(
          "compute",
          anchors.vllm["HYV4DecoderLayer._forward_ihc"],
          "HYV4DecoderLayer._forward_ihc",
          "常规路径在注意力、前馈前后分别调用 pre 与 post。",
        ),
        vllm(
          "conditional",
          anchors.vllm["HYV4DecoderLayer.forward_ihc_fused"],
          "HYV4DecoderLayer.forward_ihc_fused",
          "启用融合边界后，前馈写回可推迟到下一个边界。",
        ),
        hunyuan(m, l, s, path),
      ]
    const first = hunyuan(m, l, s, path)
    if (m.hy4.flash && s.id === "ffn") {
      const parent = l.experts ? "HYV4MoEFused" : "HYV4FeedForward"
      return [
        vllm("compute", anchors.vllm[parent], parent + ".forward", "Flash 调用父类完成前馈计算。"),
        { ...first, role: "partial", note: "在父类结果上按配置应用输出归一化，或延迟 AllReduce。" },
      ]
    }
    // Keep the selected branch first, but expose both anchors on an IndexPool layer.
    if (m.hy4.flash && s.id === "attn" && l.attention === "DSA")
      return [first, hunyuan(m, l, s, path === 1 ? 0 : 1)]
    return [first]
  }
  if (m.kimi) {
    if (s.id === "write" && !l.draft && l.index === m.layers.length - 1)
      return [
        vllm(
          "compute",
          anchors.vllm["KimiLinearModel.forward"],
          "KimiLinearModel.forward",
          "最后一层的 FFN 增量在模型输出前参与 AttnRes 读出。",
        ),
      ]
    if (s.part === "mhc") {
      const pre = s.id === "read" || s.id === "write"
      const method = pre ? "KimiDecoderLayer._pre_attn_norm" : "KimiDecoderLayer._post_attn_norm"
      return [
        vllm(
          "compute",
          anchors.vllm[method],
          method,
          s.id === "write"
            ? `FFN 增量由下一层 L${l.index + 1} 更新前缀。`
            : pre
              ? "注意力之前更新块前缀并读出。"
              : "注意力输出参与前缀更新，再归一化 FFN 输入。",
        ),
        kimi(l, s),
      ]
    }
    return [kimi(l, s)]
  }
  if (m.modelType.startsWith("qwen")) {
    const first = qwen(m, l, s)
    if (s.id === "ffn" && m.gated)
      return [
        vllm(
          "conditional",
          anchors.vllm["Qwen3NextSparseMoeBlock"],
          "Qwen3NextSparseMoeBlock.forward",
          "常规稀疏专家分支继承此方法，处理路由与共享专家。",
        ),
        vllm(
          "conditional",
          anchors.vllm["Qwen4ExpMegaMoeBlock.forward"],
          "Qwen4ExpMegaMoeBlock.forward",
          "仅选择 MegaMoE 时执行。",
        ),
        first,
        vllm(
          "setup",
          anchors.vllm["Qwen4ExpSparseMoeBlock"],
          "Qwen4ExpSparseMoeBlock",
          "继承 Qwen3NextSparseMoeBlock 并配置共享专家。",
        ),
      ]
    if (s.part === "mhc" && (m.modelType === "qwen3_5_text" || m.modelType === "qwen3_5_moe_text"))
      return [
        first,
        vllm(
          "setup",
          anchors.vllm["Qwen3_5DecoderLayer"],
          "Qwen3_5DecoderLayer",
          "Qwen3.5 在此绑定子层，前向继承 Qwen3NextDecoderLayer。",
        ),
      ]
    return [first]
  }
  const ffn = s.id === "ffn"
  const attention = s.id === "attn"
  if (m.modelType === "deepseek_v32" || m.modelType === "glm_moe_dsa") {
    const module = l.experts ? "DeepseekV2MoE" : "DeepseekV2MLP"
    return [
      ...(attention
        ? mlaSources()
        : ffn
          ? [vllm("compute", anchors.vllm[module], module + ".forward", "通用解码层调用的子模块。")]
          : []),
      vllm(
        attention || ffn ? "dispatch" : "compute",
        anchors.vllm["DeepseekV2DecoderLayer.forward"],
        "DeepseekV2DecoderLayer.forward",
        "通用解码层路径。CUDA 和 ROCm 可另选专用实现。",
      ),
      attention
        ? vllm(
            "conditional",
            anchors.vllm["DeepseekV32Attention"],
            "DeepseekV32Attention",
            "专用解码层的注意力路径。",
          )
        : vllm(
            "conditional",
            anchors.vllm["DeepseekV32DecoderLayer"],
            "DeepseekV32DecoderLayer",
            ffn ? (l.experts ? "路由分支调用 DeepseekV2MoE。" : "稠密分支调用 DeepseekV2MLP。") : undefined,
          ),
      ...(attention
        ? [
            vllm(
              "conditional",
              anchors.vllm["DeepseekV32Attention._sparse_indexer_and_attn"],
              "DeepseekV32Attention._sparse_indexer_and_attn",
              "专用分支根据 skip_topk 选择是否计算索引，再执行稀疏注意力。",
            ),
          ]
        : []),
    ]
  }
  if (m.modelType === "kimi_k2")
    return [
      ...(attention
        ? mlaSources()
        : [
            ffn
              ? l.experts
                ? vllm("compute", anchors.vllm["DeepseekV2MoE"], "DeepseekV2MoE")
                : vllm("compute", anchors.vllm["DeepseekV2MLP"], "DeepseekV2MLP")
              : vllm("compute", anchors.vllm["DeepseekV2DecoderLayer"], "DeepseekV2DecoderLayer"),
          ]),
      vllm(
        "setup",
        anchors.vllm["KimiK25ForConditionalGeneration.__init__"],
        "KimiK25ForConditionalGeneration.__init__",
        "语言模型在此构造为 DeepseekV2ForCausalLM。",
      ),
    ]
  if (m.swigluOai) {
    if (ffn)
      return [
        l.experts
          ? vllm("compute", anchors.vllm["MiniMaxM3MoE"], "MiniMaxM3MoE")
          : vllm("compute", anchors.vllm["MiniMaxM3MLP"], "MiniMaxM3MLP"),
      ]
    if (attention)
      return [
        l.attention === "MSA"
          ? vllm("compute", anchors.vllm["MiniMaxM3SparseAttention"], "MiniMaxM3SparseAttention")
          : vllm("compute", anchors.vllm["MiniMaxM3Attention"], "MiniMaxM3Attention"),
      ]
    const method =
      s.id === "read" || s.id === "write"
        ? "MiniMaxM3DecoderLayer.forward_input_norm"
        : "MiniMaxM3DecoderLayer.forward_after_input_norm"
    return [
      vllm("compute", anchors.vllm[method], method),
      vllm(
        "dispatch",
        anchors.vllm["MiniMaxM3DecoderLayer"],
        "MiniMaxM3DecoderLayer.forward",
        "先处理输入归一化，再交给注意力和前馈子层。",
      ),
    ]
  }
  const decoder = decoders[m.modelType]
  if (decoder) {
    const title = attention
      ? decoder.attention
      : ffn
        ? !l.experts && decoder.dense
          ? decoder.dense
          : decoder.moe
        : decoder.residual
    if (m.modelType === "glm4_moe_lite" && (attention || ffn)) {
      const parent = l.experts ? "Glm4MoE" : "Glm4MoeMLP"
      return [
        ...(attention
          ? mlaSources()
          : [vllm("compute", anchors.vllm[parent], parent + ".forward", `${title} 直接继承此方法。`)]),
        vllm("setup", anchors.vllm[title], title, "此处仅定义子类，计算在父类中。"),
      ]
    }
    return [vllm("compute", anchors.vllm[title], title)]
  }
  return []
}

// Prefer a verified branch within each backend. Unmapped operators keep their module entry.
const indexPaths: string[] = [
  anchors.vllm["deepseek_v4.DeepseekV4Attention._sparse_indexer_and_attn"],
  anchors.vllm.FlashCompressedIndexer,
  anchors.ascend["AscendIndexerOps.select_topk"],
  anchors.ascend["AscendDSAV41Impl._select_sparse_indices"],
  anchors.ascend["AscendSFAImpl._get_indexcache_topk_indices"],
  anchors.ascend["sparse_candidates"],
  anchors.vllm["DeepseekV32Attention._sparse_indexer_and_attn"],
  anchors.vllm["DeepseekV4Attention._sparse_indexer_and_attn"],
  anchors.sglang["DeepseekMLAForwardMixin.forward_absorb_prepare"],
  anchors.sglang["FlashIndexPool.forward"],
  anchors.ascend["AscendQSAIndexer.prepare_topk"],
  anchors.ascend["AscendSFAIndexerBackend.forward"],
  anchors.sglang["C4IndexerBackendMixin.forward_c4_indexer.run_topk_transform"],
]
const branchPaths: Record<string, readonly string[]> = {
  top: [anchors.sglang["DeepseekV2MoE.gate_and_topk"]],
  weights: [anchors.sglang["DeepseekV2MoE.gate_and_topk"]],
  shared: [anchors.sglang["DeepseekV2MoE._forward_shared_experts"]],
  "output-gate": [anchors.ascend["AscendSFAImpl._forward_impl.gate"]],
  compress: [
    anchors.sglang["MQALayer._forward_prepare"],
    anchors.ascend["Compressor.forward"],
    anchors.ascend["AscendDSAV41Impl._compress_and_write_caches"],
  ],
  "wo-a": [anchors.ascend["AscendDSAImpl._forward_o_proj"]],
  cache: [
    anchors.ascend["AscendDSAImpl._mla_prolog_single_stream"],
    anchors.ascend["AscendDSAV41Impl._preprocess"],
  ],
  gates: [
    anchors.ascend["AscendGatedDeltaNetAttention._forward_core"],
    anchors.vllm["QwenGatedDeltaNetAttention._forward_core"],
  ],
}
function prioritize(entries: Implementation[], op?: string) {
  if (entries.length < 2) return entries
  const target =
    op === "topk" || op?.startsWith("index-")
      ? indexPaths
      : branchPaths[
          op === "kv"
            ? "cache"
            : op === "out"
              ? "wo-a"
              : op === "state" || op === "delta"
                ? "gates"
                : (op ?? "")
        ]
  let idx = Array.isArray(target) ? entries.findIndex((s) => target.includes(s.path)) : -1
  if (idx < 0 && entries[0].role === "dispatch")
    idx = entries.findIndex((s) => !s.scope && (s.role === "conditional" || s.role === "compute"))
  return idx > 0 ? [entries[idx], ...entries.slice(0, idx), ...entries.slice(idx + 1)] : entries
}

export function implementations(
  m: Model,
  l: Layer,
  s: Step,
  phase: Phase,
  path = 0,
  op?: string,
): Implementation[] {
  if (m.modelType === "glm_loop_text" && m.loop) {
    const entries = prioritize(glmLoop(m, l, s, path, op), s.id === "ffn" ? op : undefined)
    entries.push({
      backend: "SGLang",
      kind: "article",
      title: "GLM-5.4 · Inside the second pass",
      path: "https://www.sglang.io/blog/glm-5.4-day0-support#inside-the-second-pass",
      note: "模型级说明，介绍循环区共享权重和第二轮注意力。",
    })
    return entries
  }
  const sg = prioritize(sglangSources(m, l, s.id), op)
  if (m.flash || m.modelType === "deepseek_v4") {
    const { base, npu } = deepseekSources(m, l, s, phase, op)
    return [...prioritize(base, op), ...prioritize(npu, op), ...sg]
  }
  const base = vllmSources(m, l, s, path)
  if (
    s.id === "write" &&
    !l.draft &&
    l.index < m.layers.length - 1 &&
    !m.kimi &&
    !m.hy4 &&
    !m.gated &&
    m.streams === 1 &&
    base[0]
  ) {
    base[0] = {
      ...base[0],
      note: `当前层返回 FFN 输出和残差。在 L${l.index + 1} 调用同一解码层的输入归一化时完成加法。`,
    }
  }
  if (
    usesQwen3GemmaNorm(m) &&
    (((s.id === "read" || s.id === "mix") && (!op || op === "norm")) ||
      (s.id === "attn" && (op === "Qnorm" || op === "Knorm")))
  )
    base.push(
      vllm(
        "partial",
        anchors.vllm["GemmaRMSNorm.forward_native"],
        "GemmaRMSNorm.forward_native",
        "归一化后按 1 + weight 缩放。",
      ),
    )
  const hybrid = ascendHybrid(m, l, s.id, op)
  const npu = hybrid.length ? hybrid : ascendSparse(m, l, s.id, op)
  if (s.id === "attn" && l.attention === "GDN" && m.modelType.startsWith("qwen"))
    base.push(
      vllm(
        "conditional",
        anchors.vllm["QwenGatedDeltaNetAttention.forward_cuda"],
        "QwenGatedDeltaNetAttention.forward_cuda",
        "CUDA 路径投影输入，调用循环核心，再进行门控归一化与输出投影。",
      ),
      vllm(
        "conditional",
        anchors.vllm["QwenGatedDeltaNetAttention.forward_cpu"],
        "QwenGatedDeltaNetAttention.forward_cpu",
        "CPU 路径单独整理 QKV 与门控输入，调用 CPU 算子。",
      ),
      vllm(
        "partial",
        anchors.vllm["QwenGatedDeltaNetAttention._forward_core"],
        "QwenGatedDeltaNetAttention._forward_core",
        "标准卷积和循环计算路径，按 Batch 元数据区分 Prefill 和 Decode。",
      ),
    )
  return [...prioritize(base, op), ...prioritize(npu, op), ...sg]
}
