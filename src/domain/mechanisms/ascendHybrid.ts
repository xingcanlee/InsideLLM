import anchors from "../../generated/anchors.json" with { type: "json" }
import { attnRes, type Layer, type Model } from "../model.ts"
import type { StepId } from "../steps.ts"
import { ascend as source, type Implementation } from "./sourceLinks.ts"

function kimi(m: Model, l: Layer, id: StepId, op?: string): Implementation[] {
  switch (id) {
    case "attn":
      switch (l.attention) {
        case "KDA":
          return [
            source(
              "compute",
              anchors.ascend[
                "AscendKimiK3DeltaAttention._run_recurrent-AscendKimiK3DeltaAttention._run_prefill"
              ],
              "AscendKimiK3DeltaAttention._run_recurrent / _run_prefill",
              "Decode 按请求索引更新循环状态。Prefill 分块计算后写回，缓存按头、V、K 排列。",
            ),
            source(
              "partial",
              anchors.ascend["AscendKimiK3DeltaAttention._forward"],
              "AscendKimiK3DeltaAttention._forward",
              "核心计算返回有效行时才做门控归一化。局部融合条件不满足时调用 o_norm。",
            ),
          ]
        case "DSA":
          return [
            source(
              "compute",
              anchors.ascend["AscendSFAImpl._forward_impl"],
              "AscendSFAImpl._forward_impl",
              "Kimi DSA 使用稀疏后端，先取得 Top-K 位置，再按这些位置读取缓存并恢复 V。",
            ),
            source(
              "dispatch",
              anchors.ascend["AscendSFAImpl._execute_sparse_flash_attention_process"],
              "AscendSFAImpl._execute_sparse_flash_attention_process",
              "按旋转维度和缓存格式 Dispatch 稀疏注意力，NoPE 路径可以调用 sparse_mla。",
            ),
            source(
              "dispatch",
              anchors.ascend["AscendKimiMLAAttention.forward"],
              "AscendKimiMLAAttention.forward",
              "DSA 继承此转发入口，实际稀疏计算由注册的注意力后端完成。",
            ),
            source(
              "setup",
              anchors.ascend["AscendKimiDSAAttention"],
              "AscendKimiDSAAttention",
              "沿用稀疏 MLA 的索引与缓存，单独配置 Kimi 输出门。门投影采用独立 TP 分组时，分组大小必须整除头数。",
            ),
            source(
              "setup",
              anchors.ascend["AscendSFAImpl.__init__"],
              "AscendSFAImpl.__init__",
              "Kimi K3.1 开启 mla_use_nope 时关闭 RoPE。只有跳过 Top-K 的路径可以省略索引器。",
            ),
            source(
              "partial",
              anchors.ascend["AscendSFAImpl._forward_impl.gate"],
              "AscendSFAImpl._forward_impl",
              "Kimi DSA 在恢复 V 后应用输出门和投影。",
            ),
          ]
        case "MLA":
          return [
            source(
              "dispatch",
              anchors.ascend["AscendKimiMLAAttention.forward"],
              "AscendKimiMLAAttention.forward",
              "向平台注册的 MLA 后端传递位置与隐藏状态。此处不执行注意力计算。",
            ),
            ...(!op || ["attn-score", "softmax", "reduce"].includes(op)
              ? [
                  {
                    ...source(
                      "conditional",
                      anchors.ascend["AscendMLAImpl.forward"],
                      "AscendMLAImpl.forward",
                      "选择常规 MLA 后端时执行 Prefill 或 Decode。启用 Decode 上下文并行时实现类可能变化。",
                    ),
                    scope: "common" as const,
                  },
                ]
              : []),
            source(
              "setup",
              anchors.ascend["AscendKimiDecoderLayer.__init__"],
              "AscendKimiDecoderLayer.__init__",
              "本层未选择 KDA 或 DSA，主干构造 MLA 时要求 NoPE，并显式关闭旋转位置编码。",
            ),
            source(
              "setup",
              anchors.ascend["AscendKimiMLAAttention.__init__"],
              "AscendKimiMLAAttention.__init__",
              "指定 ModelSlim 混合精度投影时将浮点输出门与量化 Q、KV 分开，其他情况沿用上游投影。",
            ),
          ]
        default:
          return []
      }
    case "ffn":
      return l.experts
        ? [
            source(
              "compute",
              anchors.ascend["AscendKimiMoE.forward"],
              "AscendKimiMoE.forward",
              "先由门投影计算路由分数。仅在 BF16、并行布局等条件满足且请求推迟相加时，才可能分开返回共享和路由输出。",
            ),
            source(
              "setup",
              anchors.ascend["AscendKimiMoE.__init__"],
              "AscendKimiMoE.__init__",
              "配置 LatentMoE 专家时，仅路由分支接入降维和升维投影，共享专家单独传给 FusedMoE。",
            ),
          ]
        : [
            source(
              "dispatch",
              anchors.ascend["AscendKimiMLP.forward"],
              "AscendKimiMLP.forward",
              "稠密层沿用上游 MLP。启用序列并行时，计算前 AllGather Token，计算后按序列 ReduceScatter。",
            ),
          ]
    case "read":
      return [
        source(
          "compute",
          anchors.ascend["AscendKimiDecoderLayer.prepare_attn_residual"],
          "AscendKimiDecoderLayer.prepare_attn_residual",
          "融合前缀更新、历史块读出和输入归一化。遇到块边界时保存当前前缀，本次读出只使用此前的已存历史块。",
        ),
      ]
    case "inject":
      return [
        ...(attnRes(m, l, false).boundary
          ? []
          : [
              source(
                "compute",
                anchors.ascend["AscendKimiDecoderLayer.forward_attn_residual.mix"],
                "AscendKimiDecoderLayer.forward_attn_residual",
                "块内的注意力增量在 FFN 读出时交给 attn_res_fwd，与前缀合并。",
              ),
            ]),
        source(
          "boundary",
          anchors.ascend["AscendKimiDecoderLayer.forward_attn_residual"],
          "AscendKimiDecoderLayer.forward_attn_residual",
          attnRes(m, l, false).boundary
            ? "本层处于块边界，Attention 输出成为新块前缀。"
            : "本层保留旧前缀，Attention 输出作为增量进入下一次混合。",
        ),
      ]
    case "mix":
      return [
        source(
          "compute",
          anchors.ascend["AscendKimiDecoderLayer.forward_attn_residual.mix"],
          "AscendKimiDecoderLayer.forward_attn_residual",
          "FFN 读出融合了 Attention 后的归一化。块边界刚存入的前缀也计入有效历史。",
        ),
      ]
    case "write":
      if (l.index === m.layers.length - 1)
        return [
          source(
            "compute",
            anchors.ascend["AscendKimiLinearModel.forward"],
            "AscendKimiLinearModel.forward",
            "主干最后一个 PP Stage 把末层 FFN 增量交给输出 AttnRes，累加到当前前缀并读出。",
          ),
        ]
      return [
        source(
          "compute",
          anchors.ascend["AscendKimiDecoderLayer.prepare_attn_residual"],
          "AscendKimiDecoderLayer.prepare_attn_residual",
          `普通单增量在 Layer ${l.index + 1} 的 AttnRes 输入处加回。共享与路由增量分开返回或跨 PP Stage 时另行处理。`,
        ),
        source(
          "boundary",
          anchors.ascend["AscendKimiDecoderLayer.forward_attn_residual.write"],
          "AscendKimiDecoderLayer.forward_attn_residual",
          "随前缀和历史块返回 FFN 增量，实际加法可延后到下一次前缀更新。",
        ),
      ]
    default:
      return []
  }
}

function qwen(m: Model, l: Layer, id: StepId, op?: string): Implementation[] {
  if (id === "attn") {
    if (l.attention === "GDN")
      return [
        source(
          "compute",
          anchors.ascend["AscendGatedDeltaNetAttention.forward"],
          "AscendGatedDeltaNetAttention.forward",
          "Worker 适配补丁接入的 GDN 路径。按输入布局拆分投影，调用循环核心和门控归一化，再执行输出投影。310P 单独适配。",
        ),
        source(
          "partial",
          anchors.ascend["AscendGatedDeltaNetAttention._forward_core"],
          "AscendGatedDeltaNetAttention._forward_core",
          "普通 Decode 按请求状态索引执行循环更新。归一化可直接写回输出，也可与分片写入合并。",
        ),
      ]
    if (l.attention === "QSA" && m.gated)
      return [
        source(
          "conditional",
          anchors.ascend["AscendQwen4ExpQSAAttention.forward"],
          "AscendQwen4ExpQSAAttention.forward",
          "BF16 缓存及投影满足条件时，使用专用路径计算输出门与投影。其他情况交由上游 forward。",
        ),
        source(
          "partial",
          anchors.ascend["AscendQSAIndexer.prepare_topk"],
          "AscendQSAIndexer.prepare_topk",
          "更新并压缩索引 Key。常规路径直接选块，使用 Decode 上下文并行时可推迟选块，与主 KV AllGather 重叠。",
        ),
      ]
    if (l.attention === "GQA" && !m.gated)
      return [
        source(
          "compute",
          anchors.ascend["AscendQwen3NextAttention.forward"],
          "AscendQwen3NextAttention.forward",
          "Worker 适配补丁下，多模态 RoPE 可融合 QKV 拆分和 Q/K 归一化。启用输出门时先乘 Sigmoid 门控值再投影。",
        ),
      ]
    return []
  }
  if (id === "ffn") {
    if (l.shared && m.ffn?.gatedShared) {
      if (op && op !== "shared" && op !== "sum") return []
      return [
        {
          ...source(
            "partial",
            anchors.ascend["AscendSharedExperts._apply_output_gate"],
            "AscendSharedExperts._apply_output_gate",
            "仅对应独立共享专家的输出门。传入路由结果时可融合 Sigmoid 门控与相加，否则只做门控。提前融合或单独复制的共享专家不走此路径。",
          ),
          scope: "common",
        },
        {
          ...source(
            "partial",
            anchors.ascend["AscendSharedExperts.part2"],
            "AscendSharedExperts.part2",
            "普通线性封装路径先执行共享专家的 Down 投影，再对共享输出应用门控。",
          ),
          scope: "common",
        },
      ]
    }
    if (m.modelType === "qwen3_5_text")
      return [
        source(
          "conditional",
          anchors.ascend["_sequence_parallel_dense_mlp_forward"],
          "_sequence_parallel_dense_mlp_forward",
          "开启稠密序列并行时，在 Gate、Up 投影前 AllGather Token，Down 投影后执行 ReduceScatter。",
        ),
      ]
    return []
  }
  if (id === "memory" && l.ple && m.gated)
    return [
      source(
        "partial",
        anchors.ascend["AscendPLEHostEmbedding.forward-AscendPLEHostEmbedding._lookup"],
        "AscendPLEHostEmbedding._lookup",
        "按 N-gram 索引读取嵌入，区分预先准备的远端行、量化表和普通表。",
      ),
      source(
        "partial",
        anchors.ascend["_wrap_ple_short_conv.wrapped"],
        "_wrap_ple_short_conv",
        "短卷积缓存按 Slot、窗口、通道排列。启用 Prefill 上下文并行时先 AllGather 输入，卷积后切回本地残差。",
      ),
    ]
  if (id !== "read" && id !== "mix" && id !== "inject" && id !== "write") return []
  if (m.gated)
    return id === "read" || id === "mix"
      ? [
          source(
            "conditional",
            anchors.ascend["AscendTextGatedResidual.mix"],
            "AscendTextGatedResidual.mix",
            "启用专用门控残差时，从多路输入生成混合结果及可选的注入系数。关闭时沿用上游实现。",
          ),
        ]
      : [
          source(
            "conditional",
            anchors.ascend["AscendTextGatedResidual.combine_and_mix-AscendTextGatedResidual.combine"],
            "AscendTextGatedResidual.combine_and_mix / combine",
            "按注入系数写回多路残差。满足融合条件且输出与残差行数一致时，可与下一次归一化合并。",
          ),
        ]
  if (m.modelType !== "qwen3_5_text" && m.modelType !== "qwen3_5_moe_text") return []
  if (id === "write" && l.index < m.layers.length - 1)
    return [
      source(
        "compute",
        anchors.ascend["AscendQwen3_5DecoderLayer.forward"],
        "AscendQwen3_5DecoderLayer.forward",
        `FFN 增量延至 Layer ${l.index + 1} 的输入归一化加回，可能与量化融合。`,
      ),
      source(
        "boundary",
        anchors.ascend["AscendQwen3_5DecoderLayer.forward.write"],
        "AscendQwen3_5DecoderLayer.forward",
        "本层分别返回 FFN 输出和残差。",
      ),
    ]
  const anchor = {
    read: [
      anchors.ascend["AscendQwen3_5DecoderLayer.forward"],
      l.index === 0
        ? "首层直接做输入归一化，旁路保留原值。"
        : "累加上层 FFN 增量并归一化。启用序列并行后，在注意力前 AllGather Token。",
    ],
    inject: [
      anchors.ascend["AscendQwen3_5DecoderLayer.forward.inject"],
      "注意力输出与残差相加，保留归一化前的和。序列并行时先 ReduceScatter。",
    ],
    mix: [
      anchors.ascend["AscendQwen3_5DecoderLayer.forward.mix"],
      "FFN 输入由注意力后的归一化产生。序列并行下分别处理 MoE 和稠密 MLP。",
    ],
    write: [
      anchors.ascend["AscendQwen3_5DecoderLayer.forward.write"],
      "末层分别返回 FFN 输出和残差，交给上游模型的最终归一化。此处未执行残差相加。",
    ],
  }[id]
  return [
    source(
      id === "write" ? "boundary" : "compute",
      anchor[0],
      "AscendQwen3_5DecoderLayer.forward",
      anchor[1],
    ),
  ]
}

const hybridQwenTypes = new Set([
  "qwen3_next",
  "qwen3_5_text",
  "qwen3_5_moe_text",
  "qwen4_exp_text",
  "qwen4_moe_text",
])

// Route by the checkpoint family, never the UI release name (e.g. Qwen3.8-Next uses Qwen4Exp).
export function ascendHybrid(m: Model, l: Layer, id: StepId, op?: string): Implementation[] {
  if (m.kimi && m.modelType === "kimi_linear") return kimi(m, l, id, op)
  if (!m.linear || !hybridQwenTypes.has(m.modelType)) return []
  const entries = qwen(m, l, id, op)
  if (m.modelType === "qwen3_5_text" && entries.length)
    entries.push(
      source(
        "dispatch",
        anchors.ascend["enable_dense_sp"],
        "enable_dense_sp",
        "Worker 适配补丁支持下，TP > 1、PP = 1 且开启 FlashComm1 时启用稠密序列并行。",
      ),
    )
  return entries
}
