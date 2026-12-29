import { initial, href } from "./navigation"
import type { Entry } from "./catalog"
import { expertWidth, inLoop, latentWidth, moeName, type Layer, type Model } from "./model"
import { attentionPlan } from "./mechanisms/attention"
import { ffnPlan } from "./mechanisms/ffn"
import { cedSection } from "./mechanisms/flash"
import { executionSlots } from "./regions"
import { parameters, weightLabel } from "./parameters"
import type { StepId } from "./steps"

export type Cell = {
  text: string
  shape?: string
  note?: string
  hint?: string
  source?: string
  href?: string
  key?: string
}
export type Column = Record<string, Record<string, Cell>>
const unique = (values: (string | number)[]) =>
  [...new Set(values)].map((v) => (typeof v === "number" ? v.toLocaleString("en-US") : v)).join(" / ")
const val = (value: string | number | undefined, note?: string, href?: string): Cell => ({
  text: typeof value === "number" ? value.toLocaleString("en-US") : value || "—",
  note,
  href,
})
function distribution(values: string[]) {
  const counts = new Map<string, number>()
  for (const v of values) counts.set(v, (counts.get(v) ?? 0) + 1)
  return [...counts].map(([v, n]) => v + " × " + n).join(" · ")
}
function layerLink(m: Model, l: Layer, step?: StepId) {
  return href(initial(m, l, "decode", step))
}
function estimate(n: number | null): Cell {
  return {
    text: weightLabel(n),
    key: String(n),
    hint: n === null ? undefined : n.toLocaleString("en-US") + " 个估算参数",
  }
}

export function specifications(e: Entry): Column {
  const { m } = e,
    { layers, spec } = m
  const weights = parameters(m)
  const experts = layers.filter((l) => l.experts)
  const source = (key: keyof typeof spec.sources, value: string | number | undefined): Cell => ({
    ...val(value ?? "未声明"),
    source: spec.sources[key],
  })
  const at = (value: string | number | undefined, l?: Layer, step?: StepId) =>
    val(value, l ? "L" + l.index : undefined, l ? layerLink(m, l, step) : undefined)
  const count = (match: (l: Layer) => boolean, step: StepId) => {
    const matches = layers.filter(match)
    return at(matches.length, matches[0], step)
  }
  const dsa = layers.find((l) => l.attention === "DSA")
  const index = dsa && attentionPlan(m, dsa)
  const pool = index?.pool
  const table = weights.parts.find((p) => p.label === "记忆表")
  const loop = m.loop
  const sparse = layers.find((l) => ["DSA", "QSA", "MSA", "CSA", "CSA2"].includes(l.attention))
  const first = layers[0]
  return {
    基础规格: {
      物理层数: source("layers", layers.length),
      前向执行层数: val(e.executions, loop ? "含循环区的重复执行" : m.flash ? "Decode 完整主干" : undefined),
      "CED 分段": m.flash
        ? val(
            `编码 ${m.flash.decoderStart} 层 · 解码 ${layers.length - m.flash.decoderStart} 层`,
            `L${m.flash.decoderStart} 投影全局 KV`,
            layerLink(m, layers[m.flash.decoderStart], "attn"),
          )
        : val(undefined),
      "隐藏维度 d": source("dim", m.dim),
      上下文上限: source("context", m.context),
      词表大小: source("vocab", spec.vocab),
      残差机制: at(e.residual, first, "read"),
      残差流数: val(m.streams),
      主干总参数估算: estimate(weights.total),
      其中记忆表: table ? estimate(table.total) : val(undefined),
      "每 Token 激活": { ...estimate(weights.active), note: m.flash ? "Decode" : undefined },
    },
    注意力与长上下文: {
      注意力层分布: at(distribution(layers.map((l) => l.attention)), first, "attn"),
      "Q 头 / KV 头": val(m.heads + " / " + m.kvHeads, "配置值"),
      "SWA Q 头": val(m.hy4?.flash?.swaHeads),
      "Q / KV 低秩维度": val(
        m.qRank || m.kvRank
          ? (m.qRank ? m.qRank.toLocaleString("en-US") : "—") +
              " / " +
              (m.kvRank ? m.kvRank.toLocaleString("en-US") : "—")
          : undefined,
      ),
      线性注意力: val(
        m.linear
          ? m.linear.keys +
              " × " +
              m.linear.kWidth +
              " K · " +
              m.linear.values +
              " × " +
              m.linear.vWidth +
              " V"
          : undefined,
      ),
      局部窗口: at(
        m.window || undefined,
        m.window ? (layers.find((l) => l.attention === "SWA") ?? first) : undefined,
        "attn",
      ),
      压缩比: val(unique(layers.filter((l) => l.ratio).map((l) => l.ratio + ":1"))),
      "Top-K 上限": at(
        m.budget
          ? m.budget.toLocaleString("en-US") +
              (sparse?.attention === "MSA" ? " 块" : sparse?.attention === "QSA" ? " 个位置" : " 项")
          : undefined,
        m.budget ? sparse : undefined,
        "attn",
      ),
      索引归一化: at(index?.indexNorm, index?.indexNorm ? dsa : undefined, "attn"),
      "索引头 × 维度": val(m.indexHeads ? m.indexHeads + " × " + m.indexWidth : undefined),
      索引块大小: val(m.blockSize || undefined),
      IndexPool: at(
        pool
          ? pool.size.toLocaleString("en-US") + " 位置 / 组 · 历史 ≤ " + (pool.groups - 1) + " 组 + 当前组"
          : undefined,
        pool ? sparse : undefined,
        "attn",
      ),
      复用索引的层数: count((l) => l.selection !== null && l.selection !== l.index, "attn"),
      "复用 KV 的层数": count((l) => l.kv !== null && l.kv !== l.index, "attn"),
      候选池: at(
        m.candidate ? m.candidate.blocks + " 块 × " + m.candidate.size : undefined,
        m.candidate ? layers[m.candidate.source] : undefined,
        "attn",
      ),
      "RoPE 维度": val(m.kimi ? "NoPE" : m.rope || "未声明"),
      输出投影秩: source("outputRank", spec.outputRank),
      输出投影分组: source("outputGroups", spec.outputGroups),
      "MRoPE 配置": source("mrope", spec.mrope ? "已声明" : undefined),
    },
    前馈与专家路由: {
      前馈层分布: at(
        distribution(layers.map((l) => (l.experts ? moeName(m) : "Dense"))),
        experts[0] ?? first,
        "ffn",
      ),
      "激活 / 路由专家": at(unique(experts.map((l) => l.top + " / " + l.experts)), experts[0], "ffn"),
      共享专家: val(unique(experts.map((l) => l.shared))),
      稠密中间维度: val(unique(layers.filter((l) => !l.experts).map((l) => l.intermediate))),
      专家中间维度: val(unique(experts.map((l) => l.intermediate))),
      "路由 Latent 维度": val(latentWidth(m)),
      升维前归一化: val(m.ffn?.latent ? (m.ffn.latent.preUpNorm ? "RMSNorm" : "无") : undefined),
      路由评分: val(experts.length ? (m.flash?.score ?? m.router ?? "未确认") : undefined),
      哈希路由层数: count((l) => l.hash, "ffn"),
    },
    记忆与调度: {
      "Engram 层数": count((l) => !!l.memory, "memory"),
      "PLE 层数": count((l) => !!l.ple, "memory"),
      "AttnRes 块大小": val(m.kimi?.block),
      Loop: at(
        loop ? "L" + loop.start + "–" + (loop.start + loop.length - 1) + " × " + loop.cycles : undefined,
        loop ? layers[loop.start] : undefined,
        "attn",
      ),
      循环局部窗口: val(loop?.window),
      "MTP 预测层数": m.spark ? val(undefined) : source("mtp", spec.mtp),
      "MTP 模块数": source("mtpModules", spec.mtpModules),
      "DSpark 阶段": {
        source: m.spark ? spec.sources.mtp : undefined,
        ...val(
          m.draft.length || undefined,
          m.spark ? "抽取 " + m.spark.targets.map((n) => "L" + n).join("、") : undefined,
          m.draft[0] && layerLink(m, m.draft[0]),
        ),
      },
    },
    权重与多模态: {
      量化格式: source("quantization", spec.quantization),
      专家格式: source("expertQuantization", spec.expertQuantization),
      量化缩放格式: source("scale", spec.scale),
      输入输出共享权重: source("tied", spec.tied === undefined ? undefined : spec.tied ? "是" : "否"),
      视觉编码器层数: source("visionLayers", spec.visionLayers),
    },
  }
}

export function layerFacts(e: Entry, l: Layer): Column {
  const { m } = e
  const link = (v: string | number, step: StepId) => val(v, undefined, layerLink(m, l, step))
  const plan = ffnPlan(m, l)
  const attention = attentionPlan(m, l)
  const linear = l.attention === "GDN" || l.attention === "KDA" ? m.linear : undefined
  const fromLayer = (source: number | null) =>
    source === null
      ? val(undefined)
      : source === l.index
        ? val("本层")
        : val("L" + source, undefined, layerLink(m, m.layers[source], "attn"))
  const windowed = ["SWA", "CSA", "CSA2", "HCA"].includes(l.attention)
  const indexed = ["DSA", "CSA", "CSA2"].includes(l.attention)
  return {
    物理层结构: {
      "CED 分段": val(cedSection(m, l)?.name),
      执行位置: val(executionSlots(m, l).join("、")),
      注意力: link(l.attention, "attn"),
      "KV 来源": fromLayer(l.kv),
      索引来源: fromLayer(l.selection),
      候选池来源: fromLayer(l.candidates),
      头数: linear ? val(linear.keys + " Q/K · " + linear.values + " V") : val(attention.heads, "Q"),
      每头状态: val(linear ? linear.kWidth + " × " + linear.vWidth : undefined),
      局部窗口: val(windowed ? m.window : undefined),
      循环局部窗口: val(inLoop(m, l) ? m.loop?.window : undefined),
      "Top-K 上限": val(
        attention.blocks !== undefined
          ? attention.blocks + " 块 × " + m.blockSize
          : indexed
            ? m.budget
            : undefined,
      ),
      压缩比: val(l.ratio ? l.ratio + ":1" : undefined),
      残差: link(e.residual, "read"),
      前馈: link(l.experts ? moeName(m) : "Dense", "ffn"),
      激活函数: val(plan.activation),
      投影维度: val(
        expertWidth(m, l).toLocaleString("en-US") +
          " → " +
          l.intermediate.toLocaleString("en-US") +
          " → " +
          expertWidth(m, l).toLocaleString("en-US"),
      ),
      路由: val(
        l.experts ? (l.hash ? "Hash · " : "") + l.top + " / " + l.experts + " · 共享 " + l.shared : undefined,
      ),
      记忆: l.memory || l.ple ? link(l.ple ? "PLE" : "Engram", "memory") : val(undefined),
    },
  }
}

export function compareColumns(columns: Column[]) {
  return [...new Set(columns.flatMap((c) => Object.keys(c)))].map((group) => {
    const names = [...new Set(columns.flatMap((c) => Object.keys(c[group] ?? {})))]
    const rows = names
      .map((name) => {
        const cells = columns.map((c) => c[group]?.[name] ?? val(undefined))
        const keys = cells.map((c) => c.key ?? c.text)
        const changes = keys.map((k) => k !== keys[0])
        return { name, cells, changes, different: changes.some(Boolean) }
      })
      .filter((r) => r.cells.some((c) => c.text !== "—"))
    return { group, rows }
  })
}
