import { graphFor, type Op } from "../graph.ts"
import { attnRes, inLoop, type Layer, type Model, type Phase } from "../model.ts"
import { stepsFor, type Step, type StepId } from "../steps.ts"

// Classify by operation and ports, never by whether we happened to author a formula.
export function nodeRole(op: Op) {
  if (op.kind === "reference") return "reference"
  if (op.id === "pre" && !op.inputs.h) return "carried"
  if (op.id === "start") return "boundary"
  if (op.kind === "input") return "input"
  // A rotation followed by a write still has a calculation of its own.
  if (op.kind === "cache" && !op.inputs.latent) return "cache"
  if (op.kind === "reshape") return "reshape"
  if (op.id === "hash") return "hash"
  return "compute"
}

export const roleLabels = {
  input: "输入来源",
  carried: "读出系数来源",
  boundary: "状态交接",
  cache: "缓存读写",
  reference: "跨层引用",
  reshape: "张量变换",
  hash: "索引定义",
  compute: "算子公式",
}

export function nodeNote(m: Model, l: Layer, step: Step, op: Op) {
  switch (op.id) {
    case "norm":
      if (op.kind === "input")
        return m.gated
          ? "读出模块已完成门控和多路平均，本模块直接使用结果。"
          : "上游读出已完成归一化，本模块直接使用它的输出。"
      break
    case "x":
      if (step.id === "inject" || step.id === "write") return "旁路保留子层读出前的残差，供本次写回使用。"
      if (step.id === "mix") return "使用本层 Attention 写回后的残差。"
      if (step.id === "head") return "使用本 Draft 阶段 FFN 写回后的残差。"
      if (step.id === "read" && (l.memory || l.ple))
        return "先完成条件记忆注入，再读出本层的 Attention 输入。"
      if (l.draft) return "Draft 阶段的输入残差。"
      if (l.index === m.loop?.start) return "循环入口在首轮接收 Prelude 输出，第二轮接收上一轮末层的输出。"
      return l.index ? "上层 FFN 写回后的残差，沿层间连接传入。" : "首层接收模型的初始隐藏状态。"
    case "block":
      if (step.id === "inject" && inLoop(m, l))
        return "循环区两轮分别产生 Attention 输出。可在张量页查看两轮的投影。"
      return step.id === "inject"
        ? "本层 Attention 的输出，在这里与残差汇合。"
        : "本层 FFN 的输出，在这里与残差汇合。"
    case "pre":
      if (!op.inputs.h)
        return step.id === "mix"
          ? "本层 Attention 写回时已生成这组读出系数。"
          : l.index
            ? "沿用上一层 FFN 写回时生成的读出系数。"
            : "首次读出使用初始化系数。"
      break
    case "state":
      return "沿时间步传递的循环状态。当前 Token 在 Delta 节点更新它。"
    case "stored-blocks":
      return "已存档的块前缀，在本次读出时与当前前缀一起参与深度注意力。"
    case "store":
      return "把旧前缀存入块历史。新前缀由本次 Attention 输出初始化。"
    case "start":
      return "当前 Attention 输出直接成为新块的首个前缀。"
    case "mask":
      return m.hy4
        ? "表示当前位置的哈希是否有效。无效时跳过记忆注入。"
        : "指示当前位置是否允许记忆注入。关闭时保留残差输入。"
    case "token":
      return "输入序列提供的 Token ID。此处按 ID 查表选取专家。"
    case "prev":
      return "Draft 位置所用的前一个 Token ID。"
    case "main":
      if (op.kind === "input") return "Draft 阶段从主干投影读取上下文。"
      break
    case "hash":
      return "H 表示对应阶数和哈希头的索引函数。界面中的命中位置为确定性示例。"
    case "pass-input":
      return "同一物理层第二次执行时的输入。第二轮重新计算 Q。"
    case "pass-window":
      return `保存第二轮最近至多 ${m.loop!.window} 个位置的 KV。`
    case "saved":
      return "保留首轮稀疏索引对应的 KV，供第二轮联合打分。"
    case "cache":
      if (op.inputs.kv) return "Prefill 将上下文 KV 写入当前 Draft 阶段的缓存。"
      break
    case "kv":
      if (op.inputs.x)
        return l.draft
          ? "Draft 块的 KV 与预先写入的上下文缓存一起读取。"
          : `保留最近至多 ${m.window} 个位置，写满后循环覆盖最旧 Slot。`
      break
    case "compress":
      if (m.modelType === "deepseek_v4")
        return `G 是压缩组，x 和 g 分别是内容与打分，c 表示通道。${l.attention === "CSA" ? "相邻分组有重叠。" : "各组互不重叠。"}`
      break
    case "wo-a":
      if (m.modelType === "deepseek_v4") return "先对 RoPE 通道应用 Inverse RoPE，再分组投影。"
      break
    case "softmax":
      if (m.modelType === "deepseek_v4") return "每个头的 Sink 分数 b 只参与归一化分母，不提供 Value。"
      break
    case "index-key":
      if (l.attention === "QSA") return "每个完整块生成一个索引 Key，旋转位置取该块的起点。"
      break
    case "visible":
      if (l.attention === "QSA") return "T 表示末尾尚未成块的可见位置。"
      if (l.attention === "MSA") return "当前块与入选块取并集，再去掉当前位置之后的内容。"
      break
    case "index-score":
      if (["CSA", "CSA2", "DSA"].includes(l.attention))
        return "i 表示索引头，w 是各头的权重，j 表示候选位置或压缩条目。"
      break
    case "joint":
      return "两组分数都来自第二轮 Q，共用一个归一化分母。"
    case "gates":
      return `a、b 是衰减和更新的投影值，A、d 是学习参数。α 表示衰减系数，β 表示更新强度。${l.attention === "KDA" ? "每个 Key 维度有独立衰减系数。" : "同一头内的 Key 维度共用衰减系数。"}`
    case "shared":
      return m.ffn?.gatedShared
        ? "共享专家的输出乘以独立门控值，不参与路由 Top-K。"
        : l.shared > 1
          ? "对所有共享专家求和，与路由分支相加。"
          : "共享专家独立计算门控分支和上投影分支，使用完整隐藏状态。"
    case "weights":
      if (m.router === "sqrtsoftplus" || m.router === "sigmoid")
        return "只对入选专家的原始分数归一化，再乘以路由缩放系数。"
      break
  }
}

export type Producer = { layer: Layer; step: Step; op: Op }

// Resolve the producer against the real graph, including optional final norms
// and the new-prefix branch at an AttnRes boundary.
export function inputProducer(m: Model, l: Layer, step: Step, op: Op, phase: Phase): Producer | undefined {
  const layers = l.draft ? m.draft : m.layers
  function find(layer: Layer | undefined, id: StepId, target?: string) {
    if (!layer) return
    const source = stepsFor(m, layer, phase).find((s) => s.id === id)
    if (!source) return
    const nodes = graphFor(m, layer, source, phase)
    const node = target ? nodes.find((n) => n.id === target) : nodes.at(-1)
    if (node) return { layer, step: source, op: node }
  }
  switch (op.id) {
    case "norm":
      if (op.kind === "input") return find(l, step.id === "attn" ? "read" : "mix")
      break
    case "block":
      if (step.id === "write") return find(l, "ffn")
      if (!inLoop(m, l)) return find(l, "attn")
      break
    case "pre":
      if (!op.inputs.h)
        return step.id === "mix" ? find(l, "inject", "next") : find(layers[l.index - 1], "write", "next")
      break
    case "x": {
      if (step.id === "inject") return find(l, "read", "x")
      if (step.id === "write") return find(l, "mix", "x")
      if (step.id === "mix") return find(l, "inject")
      if (step.id === "head") return find(l, "write")
      if (step.id === "read" && (l.memory || l.ple)) return find(l, "memory")
      if (!l.draft && l.index !== m.loop?.start) return find(layers[l.index - 1], "write")
      break
    }
    case "stored-blocks": {
      const n = attnRes(m, l, step.id === "mix").blocks
      if (m.kimi && n) return find(layers[(n - 1) * m.kimi.block], "inject", "store")
      break
    }
  }
}
