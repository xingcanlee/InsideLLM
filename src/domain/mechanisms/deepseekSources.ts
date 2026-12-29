import anchors from "../../generated/anchors.json" with { type: "json" }
import { attentionSink } from "./terms.ts"
import type { StepId, Step } from "../steps.ts"
import type { Model, Layer, Phase } from "../model.ts"
import { ascend, vllm, type Implementation } from "./sourceLinks.ts"
// Keep the file, symbol and scope together whenever an implementation changes.
const mhc = [
  vllm("compute", anchors.vllm["DeepseekV4DecoderLayer.forward"], "DeepseekV4DecoderLayer"),
  ascend(
    "dispatch",
    anchors.ascend["DeepseekV41DecoderLayer.forward"],
    "DeepseekV41DecoderLayer.forward",
    "优先复用上一层已准备好的输入。前馈写回也可与下一层读出融合。",
  ),
]
const locations: Record<StepId | "context" | "draft", Implementation[]> = {
  taps: [
    vllm("partial", anchors.vllm["DSparkDeepseekV4Model.combine_hidden_states"], "combine_hidden_states"),
    ascend(
      "partial",
      anchors.ascend["DeepseekV41DSparkModel.combine_hidden_states"],
      "combine_hidden_states",
      "接收已经拼接好的向量，执行投影和归一化。",
    ),
    ascend(
      "partial",
      anchors.ascend["DeepseekV41Model.forward.taps"],
      "DeepseekV41Model.forward",
      "在目标层输入处对多路残差取均值。",
    ),
    vllm(
      "partial",
      anchors.vllm["DeepseekV4Model._run_layers"],
      "DeepseekV4Model._run_layers",
      "主干提取供 Draft 模型使用的中间表示。",
    ),
  ],
  context: [
    vllm(
      "compute",
      anchors.vllm["DSparkDeepseekV4Model.precompute_and_store_context_kv"],
      "precompute_and_store_context_kv",
    ),
    ascend(
      "compute",
      anchors.ascend["DeepseekV41DSparkModel.precompute_and_store_context_kv"],
      "precompute_and_store_context_kv",
    ),
  ],
  draft: [
    vllm("dispatch", anchors.vllm["DSparkDeepseekV4Model.forward"], "DSparkDeepseekV4Model.forward"),
    ascend("dispatch", anchors.ascend["DeepseekV41DSparkModel.forward"], "DeepseekV41DSparkModel.forward"),
  ],
  head: [
    vllm(
      "compute",
      anchors.vllm["DSparkSpeculator._sample_markov_chain"],
      "DSparkSpeculator._sample_markov_chain",
      "按上一步 Token 修正分数、采样并计算置信度。",
    ),
    vllm(
      "partial",
      anchors.vllm["DSparkDeepseekV4ForCausalLM.markov_embed-DSparkDeepseekV4ForCausalLM.compute_confidence"],
      "markov_embed · compute_confidence",
    ),
    ascend(
      "partial",
      anchors.ascend[
        "DSparkDeepseekV41ForCausalLM.markov_embed-DSparkDeepseekV41ForCausalLM.compute_confidence"
      ],
      "markov_embed · compute_confidence",
    ),
    vllm(
      "partial",
      anchors.vllm["DSparkDeepseekV4ForCausalLM.compute_logits"],
      "DSparkDeepseekV4ForCausalLM.compute_logits",
      "词表投影产生未加 Markov 偏置的分数。",
    ),
    ascend(
      "partial",
      anchors.ascend["DeepseekV41DSparkModel.compute_logits"],
      "DeepseekV41DSparkModel.compute_logits",
      "计算 Draft Logits，此处不包含逐步采样。",
    ),
  ],
  ffn: [
    vllm(
      "conditional",
      anchors.vllm["DeepseekV4MoE"],
      "DeepseekV4MoE",
      "V4.1 在此设置是否延迟 AllReduce，提供未合并输出分支。",
    ),
    ascend(
      "compute",
      anchors.ascend["DeepseekV41MoE.forward"],
      "DeepseekV41MoE.forward",
      "按序列并行状态分片，调用路由和专家计算，再合并共享分支。",
    ),
  ],
  read: mhc,
  mix: mhc,
  write: mhc,
  inject: mhc,
  memory: [
    vllm("compute", anchors.vllm["Engram.forward-Engram._post_wkv"], "Engram.forward"),
    ascend(
      "partial",
      anchors.ascend["AscendEngram.forward"],
      "AscendEngram.forward",
      "对预先取出的嵌入做投影和门控。哈希和查表见 prepare_engram。",
    ),
    vllm(
      "partial",
      anchors.vllm["DeepseekV4Model.forward.engram"],
      "DeepseekV4Model.forward",
      "在进入解码层前准备 Engram 所需数据。",
    ),
    ascend(
      "partial",
      anchors.ascend["DeepseekV41Model.prepare_engram"],
      "DeepseekV41Model.prepare_engram",
      "按批次准备哈希位置和嵌入行，供记忆层读取。",
    ),
  ],
  attn: [
    vllm("compute", anchors.vllm["DeepseekV4Attention.forward"], "DeepseekV4Attention.forward"),
    ascend(
      "setup",
      anchors.ascend["init_attention_projections"],
      "init_attention_projections",
      `TP 切分 Q 头和输出投影分组，每个分片保留本地头的 ${attentionSink}。`,
    ),
  ],
}
function flash(id: StepId, draft: boolean, phase: Phase) {
  const key = draft && id === "attn" ? (phase === "prefill" ? "context" : "draft") : id
  return locations[key]
}
export function sourcePath(id: StepId, draft: boolean, phase: Phase, backend: "vllm" | "ascend") {
  const name = backend === "vllm" ? "vLLM" : "Ascend"
  const source = flash(id, draft, phase).find((item) => item.backend === name)!
  return source.path.replace(/^models\/deepseek_v41\//, "")
}

export const fusionSources = {
  gate: ascend("dispatch", anchors.ascend["AscendEngram.forward"], "门控分支"),
  requirements: ascend("setup", anchors.ascend["DeepseekV41DecoderLayer.__init__"], "基础条件"),
  boundary: ascend(
    "dispatch",
    anchors.ascend["DeepseekV41DecoderLayer._supports_deepgemm_mega_mhc-DeepseekV41DecoderLayer"],
    "层内与跨层判断",
  ),
  direct: ascend("conditional", anchors.ascend["DeepseekV41MoE.forward_after_mega_mhc"], "专家直写"),
}

function deepseekAscend(l: Layer, id: StepId, op?: string) {
  if (id === "ffn")
    return [
      ascend(
        "compute",
        anchors.ascend["DeepseekV4MoE.forward"],
        "DeepseekV4MoE.forward",
        l.hash
          ? "哈希路由要求传入 Token ID，供专家选择使用。"
          : "内部路由直接接收隐藏状态，外部路由先计算门控分数。",
      ),
    ]
  if (id !== "attn")
    return id === "mix" || id === "read"
      ? [
          ascend(
            "compute",
            anchors.ascend["DeepseekV4DecoderLayer.hc_pre"],
            "DeepseekV4DecoderLayer.hc_pre",
            "调用 npu_hc_pre_v2 读出残差流及混合系数。",
          ),
        ]
      : [
          ascend(
            "compute",
            anchors.ascend["DeepseekV4DecoderLayer.hc_post"],
            "DeepseekV4DecoderLayer.hc_post",
            "调用 npu_hc_post 写回多路残差。",
          ),
        ]
  const core = ascend(
    "compute",
    anchors.ascend["AscendDSAImpl._forward_attention"],
    "AscendDSAImpl._forward_attention",
    l.attention === "SWA"
      ? "只读取滑窗缓存。"
      : l.attention === "CSA"
        ? "合并滑窗与 Top-K 选中的压缩位置。"
        : "合并滑窗与压缩缓存，不经过 Top-K 索引。",
  )
  const details: Implementation[] = []
  if (l.attention === "CSA")
    details.push(
      ascend(
        "partial",
        anchors.ascend["AscendIndexerOps.select_topk"],
        "AscendIndexerOps.select_topk",
        "对索引分数选择 Top-K 位置。",
      ),
      ascend(
        "dispatch",
        anchors.ascend["DeepseekV4Indexer.forward"],
        "DeepseekV4Indexer.forward",
        "按配置选择索引计算或已缓存的 Top-K。",
      ),
    )
  if (l.attention !== "SWA")
    details.push(
      ascend(
        "partial",
        anchors.ascend["Compressor.forward"],
        "Compressor.forward",
        "根据压缩状态与位置元数据生成 KV 和写入 Slot。",
      ),
    )
  details.push(
    ascend(
      "partial",
      anchors.ascend["AscendDSAImpl._forward_o_proj"],
      "AscendDSAImpl._forward_o_proj",
      "根据投影配置选择分组乘法与输出投影路径。",
    ),
  )
  if (op === "cache" || op === "kv")
    details.push(
      ascend(
        "conditional",
        anchors.ascend["AscendDSAImpl._mla_prolog_single_stream"],
        "AscendDSAImpl._mla_prolog_single_stream",
        "单 Stream 分支准备 Q，并按需写入滑窗缓存。",
      ),
    )
  return [core, ...details]
}

function flashAttention(l: Layer) {
  const refs = [
    ascend(
      "compute",
      anchors.ascend["AscendDSAV41Impl._forward_attention"],
      "AscendDSAV41Impl._forward_attention",
      "按层角色和缓存格式选择注意力分支。",
    ),
  ]
  if (l.selection !== null)
    refs.push(
      ascend(
        "partial",
        anchors.ascend["AscendDSAV41Impl._select_sparse_indices"],
        "AscendDSAV41Impl._select_sparse_indices",
        l.selection === l.index ? "本层选择 Top-K 位置。" : `复用 L${l.selection} 选出的位置。`,
      ),
    )
  if (l.selection === l.index)
    refs.push(
      ascend(
        "partial",
        anchors.ascend["DeepseekV41Indexer.select_projected"],
        "DeepseekV41Indexer.select_projected",
        "本层产生稀疏位置时，使用已投影的索引 Q 和 Key。",
      ),
    )
  refs.push(
    ascend(
      "partial",
      anchors.ascend["AscendDSAV41Impl._preprocess"],
      "AscendDSAV41Impl._preprocess",
      "预处理 Q 和 KV，并写入滑窗缓存。",
    ),
  )
  if (l.kv === l.index)
    refs.push(
      ascend(
        "partial",
        anchors.ascend["AscendDSAV41Impl._compress_and_write_caches"],
        "AscendDSAV41Impl._compress_and_write_caches",
        "仅在全局 KV 来源层执行压缩与缓存写入。",
      ),
    )
  return refs
}

function decoder(m: Model, l: Layer, s: Step, phase: Phase) {
  if (m.flash) return flash(s.id, l.draft, phase)
  const attention = s.id === "attn",
    ffn = s.id === "ffn"

  if (attention)
    return [
      vllm("compute", anchors.vllm["deepseek_v4.DeepseekV4Attention.forward"], "DeepseekV4Attention.forward"),
    ]
  if (ffn) return [vllm("compute", anchors.vllm["DeepseekV4MoE.forward"], "DeepseekV4MoE.forward")]
  return [
    vllm(
      "compute",
      anchors.vllm["deepseek_v4.DeepseekV4DecoderLayer.forward"],
      "DeepseekV4DecoderLayer.forward",
    ),
  ]
}

export function deepseekSources(m: Model, l: Layer, s: Step, phase: Phase, op?: string) {
  const entries = decoder(m, l, s, phase)
  const base = entries.filter((s) => s.backend === "vLLM")
  let npu = entries.filter((s) => s.backend === "Ascend")
  if (m.flash) {
    if (s.id === "attn" && (!l.draft || phase === "decode")) {
      npu = [...flashAttention(l), ...npu]
      npu.push(
        ascend(
          "dispatch",
          anchors.ascend["AscendDSAV41Impl.forward"],
          "AscendDSAV41Impl.forward",
          "串联输入准备、注意力和输出投影。",
        ),
      )
      if (l.draft)
        base.unshift(
          vllm(
            "compute",
            anchors.vllm["DeepseekV4Attention.forward"],
            "DeepseekV4Attention.forward",
            "Draft 解码使用滑窗注意力。",
          ),
        )
      else
        base.push(
          vllm(
            "partial",
            anchors.vllm["DeepseekV4Attention._sparse_indexer_and_attn"],
            "DeepseekV4Attention._sparse_indexer_and_attn",
            "按本层角色计算或复用索引，再调用稀疏注意力。",
          ),
        )
    }
    if (s.id === "ffn")
      base.unshift(
        vllm(
          "compute",
          anchors.vllm["DeepseekV4MoE.forward"],
          "DeepseekV4MoE.forward",
          "V4.1 常规前向继承 V4 的专家计算。",
        ),
      )

    if (s.id === "read")
      npu.push(
        ascend(
          "conditional",
          anchors.ascend["DeepseekV41DecoderLayer._prepare_attention_input"],
          "DeepseekV41DecoderLayer._prepare_attention_input",
          "未在上一层融合时调用 hc_pre 并做输入归一化。",
        ),
      )
    if (s.id === "inject" || s.id === "mix")
      npu.push(
        ascend(
          "conditional",
          anchors.ascend["DeepseekV41DecoderLayer._forward_ffn"],
          "DeepseekV41DecoderLayer._forward_ffn",
          "根据融合条件完成注意力写回和前馈读出。",
        ),
      )
    if (s.id === "read" || s.id === "mix")
      npu.unshift(
        ascend(
          "conditional",
          anchors.ascend["DeepseekV41DecoderLayer.hc_pre"],
          "DeepseekV41DecoderLayer.hc_pre",
          "npu_hc_pre_v3 同时接收上游传入的 pre 读出系数。",
        ),
      )
    if (s.id === "inject" || s.id === "write")
      npu.unshift(
        ascend(
          "conditional",
          anchors.ascend["DeepseekV41DecoderLayer.hc_post"],
          "DeepseekV41DecoderLayer.hc_post",
          "非融合分支调用 npu_hc_post。",
        ),
      )
  } else {
    npu = deepseekAscend(l, s.id, op)
    if (s.id === "attn")
      base.push(
        vllm(
          "partial",
          anchors.vllm["deepseek_v4.DeepseekV4Attention._sparse_indexer_and_attn"],
          "DeepseekV4Attention._sparse_indexer_and_attn",
          "存在 Indexer 且需要稀疏索引选择时调用索引算子，再计算注意力。",
        ),
      )
    if (s.part === "mhc")
      npu.push(
        ascend(
          "dispatch",
          anchors.ascend["DeepseekV4DecoderLayer.forward"],
          "DeepseekV4DecoderLayer.forward",
          "按残差位置调用读出与写回。",
        ),
      )
    if (s.id === "attn" && l.attention === "CSA")
      base.push(vllm("partial", anchors.vllm["DeepseekV4Indexer.forward"], "DeepseekV4Indexer.forward"))
  }
  return { base, npu }
}
