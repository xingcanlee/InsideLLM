import { attentionSink } from "./terms.ts"
import { executionSlots } from "../regions.ts"
import { cedSection, outputProjection, sharing, draftContext } from "./flash.ts"
import { attentionHeads, inLoop, type Model, type Layer, type Phase } from "../model.ts"
import { gatedMLA } from "./hunyuan.ts"
import type { Rows, Step } from "../steps.ts"

// The same model can switch head counts, indexing units and cache paths by layer.
export function attentionPlan(m: Model, l: Layer) {
  const a = l.attention
  const noPE = !!m.kimi && (a === "MLA" || a === "DSA")
  return {
    heads: attentionHeads(m, l),
    gatedMLA: !!m.hy4,
    grouped: a === "GQA" || a === "MSA" || a === "QSA",
    noPE,
    keyWidth: noPE ? m.kimi!.extraKey : m.rope,
    indexNorm: noPE && a === "DSA" ? m.kimi!.indexNorm : undefined,
    pool: a === "DSA" ? m.hy4?.flash?.pool : undefined,
    blocks: a === "QSA" ? m.budget / m.blockSize! : a === "MSA" ? m.budget : undefined,
    outputGate: !!m.linear || !!m.hy4,
  }
}

export function groupQueries(m: Model, group: number) {
  const size = m.heads / m.kvHeads
  return `Q${group * size} 至 Q${(group + 1) * size - 1}`
}

export function deltaGate(m: Model, l: Layer) {
  return l.attention === "KDA" || m.linear?.outputGate === "sigmoid"
    ? { label: "Sigmoid", tex: "\\sigma" }
    : { label: "SiLU", tex: "\\operatorname{SiLU}" }
}

export function paths(m: Model, l: Layer): string[] {
  const layout = attentionPlan(m, l)
  if (layout.pool) return ["MLA Latent", "IndexPool"]
  const k = "Top-K / " + m.budget
  switch (l.attention) {
    case "KDA":
    case "GDN":
      return ["局部卷积", "循环状态"]
    case "GQA":
      return ["因果注意力", "KV 分组"]
    case "MSA":
      return ["块打分", `Top-${layout.blocks} 块`]
    case "QSA":
      return ["索引压缩", `Top-${layout.blocks} 块`]
    case "MLA":
      return ["KV Latent", "因果注意力"]
    case "DSA":
      return ["MLA Latent", l.selection !== null && l.index !== l.selection ? `索引 L${l.selection}` : k]
    case "SWA":
      return [`SWA / ${m.window}`]
    default:
      return [`SWA / ${m.window}`, l.attention === "HCA" ? "全部压缩 KV" : k]
  }
}

export function attention(m: Model, l: Layer, phase: Phase): Step {
  const layout = attentionPlan(m, l)
  if (layout.gatedMLA) return gatedMLA(m, l)
  const a = l.attention,
    q = `${m.heads} \\times ${m.width}`
  const rows: Rows = [
    ["Q", q],
    ["KV", `${m.kvHeads} \\times ${m.width}`],
  ]
  let formula = "y = \\operatorname{Attention}(Q,K,V)",
    body = "",
    line = "724-L789"
  const prefill = l.draft && phase === "prefill"
  const plan = sharing(m, l)
  switch (a) {
    case "KDA":
    case "GDN": {
      const x = m.linear!
      rows.splice(
        0,
        2,
        ["Q / K", `${x.keys} \\times ${x.kWidth}`],
        ["V", `${x.values} \\times ${x.vWidth}`],
        ["Conv1d 核", String(x.kernel)],
        ["每头状态", `${x.kWidth} \\times ${x.vWidth}`],
        ["输出门", String(x.values * x.vWidth)],
        ["输出门激活", deltaGate(m, l).label],
      )
      body =
        "因果卷积提取局部信息，门控 Delta 规则更新每个头的循环状态 (Recurrent State)。这一层没有按历史长度增长的完整 KV 表。"
      if (a === "KDA") {
        rows.push(
          ["逐通道衰减", `${x.keys} \\times ${x.kWidth}`],
          ["对数衰减下界", String(m.kimi!.gateFloor)],
        )
        body =
          "Q、K、V 先做因果短卷积。每个 Key 维度独立衰减，按头预测更新强度，使用 Delta 规则修正循环状态。输出结果经归一化和输出门控。"
        formula = String.raw`\bar S_t=\mathrm{diag}(\alpha_t)S_{t-1},\quad S_t=\bar S_t+\beta_t k_t(v_t^\top-k_t^\top\bar S_t)`
        break
      }
      formula = String.raw`y_t=W_o\!\left(\operatorname{RMSNorm}(S_t^\top q_t)\odot ${deltaGate(m, l).tex}(z_t)\right)`
      break
    }
    case "GQA":
      rows.push(["Q / KV 组", String(m.heads / m.kvHeads)])
      if (layout.outputGate) rows.push(["输出门", q])
      if (m.rope) rows.push(["RoPE 维度", String(m.rope)])
      rows.push([
        "Q / K 归一化",
        m.qkNorm === "none" ? "无" : m.qkNorm === "layer" ? "Q、K 分别跨头归一化" : "逐头",
      ])
      if (m.qkvBias) rows.push(["QKV 偏置", "有"])
      body = `每 ${m.heads / m.kvHeads} 个 Q 头共享一对 K、V 头，读取当前位置及之前的所有 Token。${layout.outputGate ? "注意力结果经过输出门控。" : ""}`
      if (m.qkNorm === "layer") body += "Q 和 K 分别在拼接后的全部头上做 RMSNorm。"
      if (m.rope) body += `每个头仅旋转 ${m.rope} 维。`
      formula =
        "y_i=" +
        (layout.outputGate ? "\\sigma(g_i)\\odot " : "") +
        "\\operatorname{softmax}\\!\\left(\\frac{Q_i K_j^{\\mathsf T}}{\\sqrt{d_h}}+M\\right)V_j"
      break
    case "QSA":
    case "MSA": {
      const qsa = a === "QSA",
        size = m.blockSize!,
        blocks = layout.blocks!
      rows.push(
        ["RoPE", String(m.rope)],
        ["索引头", `${m.indexHeads} \\times ${m.indexWidth}`],
        ["块大小", String(size)],
        ["Top-K 块数", String(blocks)],
      )
      if (qsa) rows.push(["索引 KV 头", String(m.gated!.indexKV)], ["输出门", q])
      body = qsa
        ? `每 ${size} 个位置压缩成一个索引 Key，在完整块中选择至多 ${blocks} 块，另读当前未完成块的可见位置。注意力结果经逐通道门控。`
        : `每个索引头对 ${size} 个位置的块取最大分数，最多选择 ${blocks} 块并保留当前局部块。在选中的块内执行因果分组注意力。Q、K 逐头归一化。`
      formula = qsa
        ? "y=\\sigma(g)\\odot\\operatorname{Attn}_{\\mathcal I\\cup T}(Q,K,V)"
        : "s_b=\\max_{t\\in b}\\langle q^I,k^I_t\\rangle"
      break
    }
    case "MLA":
    case "DSA":
      rows.splice(
        1,
        1,
        ["KV latent", String(m.kvRank)],
        [layout.noPE ? "共享 Key（NoPE）" : "RoPE", String(layout.keyWidth)],
        ["V", `${m.heads} \\times ${m.vHead}`],
      )
      if (layout.noPE) {
        if (a === "DSA")
          rows.push(
            ["Indexer K", layout.indexNorm === "layernorm" ? "LayerNorm + bias" : "RMSNorm"],
            ["Indexer RoPE", "无"],
          )
        rows.push(["输出门", `${m.heads} \\times ${m.vHead}`])
        body =
          `共享 ${layout.keyWidth} 维 Key 分量，Q、K 均不做旋转。` +
          (a === "DSA"
            ? `Indexer 的 Key 使用${layout.indexNorm === "layernorm" ? "带偏置的 LayerNorm" : " RMSNorm"}，索引 Q、K 不做旋转。选择至多 ${m.budget} 个历史位置。`
            : "读取全部可见位置。") +
          "输出经 Sigmoid 门控后投影。"
        formula = "y=W_o(\\sigma(W_g h)\\odot\\operatorname{Attn}(Q,K,V))"
        break
      }
      if (a === "MLA") {
        body = "共享低秩 KV Latent 和独立的 RoPE 分量，读取所有可见位置。"
        formula = "c_t=W_{DKV}h_t,\\quad V_t=W_{UV}c_t"
        break
      }
      body =
        "Indexer 在原始位置上选取稀疏集合，主注意力使用 MLA Latent 和 RoPE 分量。Indexer 分数与注意力分数分别计算。"
      formula = "\\mathcal I = \\operatorname{TopK}(\\operatorname{Indexer}(q,k))"
      if (l.selection !== null && l.selection !== l.index) {
        body = `复用 L${l.selection} 的 Top-K 位置，本层独立计算 Q 和 MLA 的 KV Latent。`
        formula = `\\mathcal I_{${l.index}}=\\mathcal I_{${l.selection}}`
      }
      if (inLoop(m, l)) {
        rows.push(["第二轮滑窗", String(m.loop!.window)], ["执行位置", executionSlots(m, l).join(", ")])
        body += ` 第二轮沿用首轮 Top-K 位置，用新 Q 对首轮稀疏 KV 和本轮最近 ${m.loop!.window} 个位置的 KV 联合打分，只做一次 Softmax。`
        formula = "y_2=\\operatorname{Attn}(Q_2,[K_1[\\mathcal I];K_{2,W}],[V_1[\\mathcal I];V_{2,W}])"
      }
      line = "498-L609"
      break
    case "HCA":
      body = `局部滑窗与每 ${l.ratio} 个位置汇总的压缩条目共同参与注意力。所有已完成的压缩 KV 都可见，无需 Indexer。`
      formula = "\\mathrm{KV} = [\\mathrm{KV}_{\\mathrm{win}},\\mathrm{KV}_{\\mathrm{all}}]"
      break
    case "CSA":
      body = `压缩器以 ${l.ratio} 为步长，使用重叠分组。Indexer 选择压缩条目，与局部滑窗合并读取。`
      formula = "\\mathrm{KV} = [\\mathrm{KV}_{\\mathrm{win}},\\mathrm{KV}_{\\mathcal I}]"
      break
    case "CSA2":
      body = plan.producer
        ? plan.publishes
          ? `作为 CED 解码器首层，L${l.index} 从编码器末层 L${l.index - 1} 的输出投影 1:1 全局 KV，并计算 Top-K 和候选池。采用有界重放且无前缀缓存命中时，Prefill 为整段 Prompt 生成全局 KV，解码器只对末尾至多 ${m.window} 个位置逐层计算。`
          : "本层计算压缩后的全局 KV 和 Top-K，供后续层复用。"
        : plan.reselect
          ? `复用 L${plan.kv} 的全局 KV，在 L${plan.candidate} 的候选池内重算 Top-K。`
          : `复用 L${plan.kv} 的全局 KV 和 L${plan.index} 的 Top-K。`
      body += cedSection(m, l)?.decoder
        ? (plan.publishes ? "" : "共享的全局 KV 来自 CED 编码器输出。") + "局部滑窗 KV 由本层独立计算。"
        : "局部滑窗和压缩条目共同参与注意力。"
      formula = "\\mathrm{KV} = [\\mathrm{KV}_{\\mathrm{win}},\\mathrm{KV}_{\\mathcal I}]"
      break
    case "SWA":
      body = l.draft
        ? prefill
          ? "写入主干上下文的窗口 KV，跳过 Draft Q 与采样。"
          : "三个阶段各自读取主干上下文缓存，并拼接本阶段的 Draft KV。每个查询可见整个 Draft 块。"
        : "每个查询只读本层的因果滑动窗口，没有压缩或索引分支。"
      if (l.draft) line = "1023-L1076"
      formula = prefill
        ? "\\mathrm{cache}\\gets \\mathrm{KV}(x_{\\mathrm{main}})"
        : "y=\\operatorname{SWA}(Q,\\mathrm{KV})"
  }
  if (m.modelType === "deepseek_v4") line = "436-L544"
  if (prefill) rows.shift()
  if (m.window) rows.push(["窗口大小", String(m.window)], ["RoPE", String(m.rope)])
  if (m.qRank && a !== "KDA" && !prefill) rows.unshift(["Q latent", String(m.qRank)])
  if (l.ratio) rows.push(["位置步长", String(l.ratio)])
  if (l.selection !== null || a === "DSA" || a === "CSA")
    rows.push(
      [plan.reuseTopK ? `索引头 · L${plan.index}` : "索引头", `${m.indexHeads} \\times ${m.indexWidth}`],
      ["Top-K", "\\leq " + m.budget],
    )
  const groupedOutput = !!(m.spec.outputGroups && m.spec.outputRank) && !prefill
  if (groupedOutput) {
    const o = outputProjection(m)
    rows.push([attentionSink, String(m.heads)], ["Inverse RoPE 维度", String(m.rope)])
    rows.push(
      ["Wo A（" + o.groups + " 组）", o.width + " \\to " + o.rank],
      ["Wo B", o.joined + " \\to " + m.dim],
    )
    if (plan.localIndex) rows.push(["索引头权重投影", m.dim + " \\to " + m.indexHeads])
    if (l.draft) rows.push(["Draft 块", String(draftContext(m, l).block)])
  }
  if (!prefill) rows.push(["输出", String(m.dim)])
  return {
    id: "attn",
    outputProjection: groupedOutput,
    part: "csa",
    name: a,
    sub: prefill
      ? "写入 KV"
      : a === "GDN" || a === "KDA"
        ? "Conv + Delta"
        : paths(m, l)
            .map((p) => p.split(" / ")[0])
            .join(" + "),
    rows,
    body,
    formula,
    line,
  }
}
