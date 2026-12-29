import anchors from "../../generated/anchors.json" with { type: "json" }
import type { Step } from "../steps.ts"
import { inLoop, type Model, type Layer } from "../model.ts"
import { executionSlots } from "../regions.ts"
import { deepseekFFN } from "./sglang.ts"
import type { Role, Implementation } from "./sourceLinks.ts"
function sglang(role: Role, path: string, title: string, note?: string): Implementation {
  return { role, backend: "SGLang", kind: "code", pr: true, path, title, note }
}

// Residual state crosses decoder boundaries. At a loop transition it must be
// materialized before the next gate, not added again by the input norm.
function loopResidual(m: Model, l: Layer, id: "read" | "inject" | "mix" | "write") {
  const { start, length } = m.loop!
  const end = start + length
  const write = id === "write"
  const atExit = l.index + 1 === end
  if (write && (l.index + 1 === start || atExit)) {
    const refs = [
      sglang(
        "compute",
        anchors.sglang["GlmLoopDecoderLayer._enter_region"],
        "GlmLoopDecoderLayer._enter_region",
        atExit
          ? "每轮结束时，先累加待写回的残差，再按门控值混合本轮输入与输出。"
          : "进入循环区前累加上一层的 FFN 增量，再保存循环输入。",
      ),
      sglang("conditional", anchors.sglang.fold, "fold", "普通路径将待合并的增量写回残差流。"),
    ]
    if (atExit)
      refs.push(
        sglang(
          "conditional",
          anchors.sglang["GlmLoopModel.forward.coda"],
          "GlmLoopModel.forward",
          "Coda 单独占用 PP Stage 时，在传递给 Coda 之前完成合并。",
        ),
      )
    return refs
  }
  if (write && l.index === m.layers.length - 1)
    return [
      sglang(
        "compute",
        anchors.sglang.final_norm_pair,
        "final_norm_pair",
        "末层增量与残差共同送入最终归一化。",
      ),
      sglang(
        "dispatch",
        anchors.sglang.final_norm,
        "final_norm",
        "根据是否延迟 AllReduce 选择末层归一化路径。",
      ),
      sglang(
        "boundary",
        anchors.sglang["Glm5NextModel.forward.final_norm"],
        "Glm5NextModel.forward",
        "模型末尾提交残差。",
      ),
    ]
  const attn = id === "read" || write
  const note = write
    ? `FFN 的增量在 L${l.index + 1} 归一化时加回残差。`
    : id === "inject"
      ? "注意力与残差相加，取归一化之前的和。"
      : id === "mix"
        ? "与注意力写回共用一次调用，取归一化输出作为前馈输入。"
        : [0, start, end].includes(l.index)
          ? "进入此段时残差已经就绪，只读取归一化结果。"
          : "先累加上一层 FFN 输出，再归一化。"
  const refs = [
    attn
      ? sglang(
          "compute",
          anchors.sglang["NormQuantReadout.read-update_and_read"],
          "NormQuantReadout.update_and_read",
          note,
        )
      : sglang(
          "compute",
          anchors.sglang["NormReadout.read-update_and_read"],
          "NormReadout.update_and_read",
          note,
        ),
  ]
  if (attn)
    refs.push(
      sglang(
        "conditional",
        anchors.sglang["_update_and_read_residual_plain"],
        "_update_and_read_residual_plain",
        "普通路径按是否传入残差选择归一化方式。",
      ),
    )
  refs.push(
    sglang(
      "conditional",
      anchors.sglang["RMSNorm.forward_native"],
      "RMSNorm.forward_native",
      "原生实现展示加法与归一化的计算顺序。实际执行可走融合或量化分支。",
    ),
  )
  return refs
}

// In the pinned SGLang PR, GlmLoopDecoderLayer wraps Glm5NextDecoderLayer.
// glm5_next.py:153–155 imports the MLA, MLP and MoE classes from deepseek_v2.
export function glmLoop(m: Model, l: Layer, s: Step, path: number, op?: string): Implementation[] {
  const loop = inLoop(m, l)
  const entry = sglang(
    "dispatch",
    anchors.sglang["GlmLoopDecoderLayer.forward"],
    "GlmLoopDecoderLayer.forward",
    loop
      ? `L${l.index} 对应执行步 ${executionSlots(m, l).join("、")}，两轮共用层权重，分别保存 KV。`
      : `L${l.index} 只执行一次，对应执行步 ${executionSlots(m, l)[0]}。`,
  )
  if (s.id === "attn") {
    const mla = sglang(
      "dispatch",
      anchors.sglang["DeepseekV2AttentionMLA.forward"],
      "DeepseekV2AttentionMLA.forward",
      "循环层继承 GLM-5 Next 的解码层，主注意力调用 MLA。",
    )
    const index = sglang(
      "setup",
      anchors.sglang["DeepseekV2AttentionMLA.__init__"],
      "DeepseekV2AttentionMLA.skip_topk",
      l.selection === l.index ? "本层生成 Top-K 位置。" : `本层读取 L${l.selection} 的 Top-K 位置。`,
    )
    const preferIndex = path === 1 || op === "index-score" || op === "topk" || op === "saved"
    const prepare = sglang(
      "conditional",
      anchors.sglang["DeepseekMLAForwardMixin.forward_absorb_prepare"],
      "DeepseekMLAForwardMixin.forward_absorb_prepare",
      "Absorbed MLA 的双 Stream (TBO) 路径在此计算或读取索引。",
    )
    const core = sglang(
      "conditional",
      anchors.sglang["DeepseekMLAForwardMixin.forward_absorb_core"],
      "DeepseekMLAForwardMixin.forward_absorb_core",
      "常规 Absorbed MLA 的后端调用。不同并行和融合配置可能使用其他分支。",
    )
    const branches = preferIndex ? [prepare, core, mla, index] : [core, prepare, mla, index]
    if (loop) {
      branches.push(
        sglang(
          "boundary",
          anchors.sglang["GlmLoopSlot.before-GlmLoopSlot.after"],
          "GlmLoopSlot.before / after",
          "第二轮按执行步读取首轮保存的位置，重新计算分数。",
        ),
      )
      const dual = sglang(
        "conditional",
        anchors.sglang["forward_dual_bank"],
        "forward_dual_bank",
        `第二轮读取首轮稀疏 KV 和本轮最近 ${m.loop!.window} 个位置的 KV。`,
      )
      const merge = sglang(
        "partial",
        anchors.sglang["_merge_banks"],
        "_merge_banks",
        "分开计算两组注意力时，按各自的 log-sum-exp 合并，实现联合 Softmax。",
      )
      if (path === 1) branches.unshift(dual, merge)
      else branches.push(dual, merge)
    }
    return [...branches, entry]
  }
  if (s.id === "ffn") {
    const build = sglang(
      "setup",
      anchors.sglang["Glm5NextDecoderLayer.__init__"],
      "Glm5NextDecoderLayer.__init__",
      "根据是否启用稀疏专家，选择 MoE 或稠密 MLP。",
    )
    return [...deepseekFFN(l).map((source) => ({ ...source, pr: true })), build, entry]
  }
  const residual = {
    read: sglang(
      "boundary",
      anchors.sglang["Glm5NextDecoderLayer.forward"],
      "attn_boundary.prepare",
      "读取注意力子层输入。",
    ),
    inject: sglang(
      "boundary",
      anchors.sglang["Glm5NextDecoderLayer.forward.inject"],
      "attn_boundary.finish",
      "提交注意力子层输出，残差加法可以延迟到下一次归一化。",
    ),
    mix: sglang(
      "boundary",
      anchors.sglang["Glm5NextDecoderLayer.forward.mix"],
      "ffn_boundary.prepare",
      "准备前馈子层的归一化输入。",
    ),
    write: sglang(
      "boundary",
      anchors.sglang["Glm5NextDecoderLayer.forward.write"],
      "ffn_exit.finish",
      "前馈子层输出交给残差路径。",
    ),
  }
  if (s.id === "read" || s.id === "inject" || s.id === "mix" || s.id === "write") {
    const entries = [
      ...loopResidual(m, l, s.id),
      residual[s.id],
      sglang(
        "setup",
        anchors.sglang["Glm5NextDecoderLayer.__init__.build"],
        "append_stages",
        "注意力和前馈子层分别绑定输入 RMSNorm 和注意力后的 RMSNorm。",
      ),
      entry,
    ]
    if (
      (s.id === "read" && l.index === m.loop!.start) ||
      (s.id === "write" && l.index === m.loop!.start + m.loop!.length - 1)
    ) {
      entries.push(
        sglang(
          "partial",
          anchors.sglang["damp_beta-blend_cycle_output"],
          "damp_beta / blend_cycle_output",
          "每轮进入循环区前计算门控值，离开时混合该轮的输入与输出。",
        ),
      )
    }
    return entries
  }
  return [entry]
}
