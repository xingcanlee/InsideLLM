import { For, Show, createMemo } from "solid-js"
import type { View } from "../controller"
import { memoryExamples } from "../domain/positionExamples"
import { attentionPlan } from "../domain/mechanisms/attention"
import { attentionSink, sinkDescription } from "../domain/mechanisms/terms"
import { inLoop, residualPlan, range, pressed } from "../domain/model"
import { isFFN, isRead } from "../domain/steps"
import { cn } from "./styles"

type SymbolItem = {
  symbol: string
  sub?: string
  label: string
  title: string
  active?: boolean
  action?: () => void
}

function SymbolLabel(p: { item: SymbolItem }) {
  return (
    <>
      <span class={cn("font-serif text-[13.5px] font-semibold italic", !p.item.action && "text-ink")}>
        {p.item.symbol}
        {p.item.sub && <sub class="not-italic">{p.item.sub}</sub>}
      </span>
      <span class="font-sans text-caption">{p.item.label}</span>
    </>
  )
}

export function FormulaLegend(p: View) {
  const { c } = p
  const { m, l, phase } = p.ctx

  const items = createMemo<SymbolItem[]>(() => {
    const step = c.step()
    const r = c.route
    switch (step.part) {
      case "engram": {
        if (l.ple) {
          return [
            {
              symbol: "e",
              sub: "2,3",
              label: "N-gram 查表",
              title: "查看哈希查表嵌入",
              action: () => c.update({ op: "table" }),
            },
            {
              symbol: "g",
              label: "门控权重",
              title: "查看 PLE 门控公式",
              action: () => c.update({ op: "gate" }),
            },
            {
              symbol: "Conv",
              label: "短卷积",
              title: "查看空洞卷积的输入与输出",
              action: () => c.update({ op: "ple-conv" }),
            },
          ]
        }
        const orders = m.memory!.max - 1
        const examples = memoryExamples(m)
        return [
          {
            symbol: m.hy4 ? "m" : "g",
            sub: m.hy4 ? undefined : "j",
            label: examples[r.mask ? 0 : 1],
            title: `切换到「${examples[r.mask ? 1 : 0]}」示例`,
            active: r.mask,
            action: () => c.update({ mask: !r.mask }),
          },
          {
            symbol: "h",
            sub: `${r.gram + 2}`,
            label: `${r.gram + 2}-gram 哈希`,
            title: `点击切换 ${range(orders)
              .map((i) => i + 2 + "-gram")
              .join(" / ")} 示例`,
            action: () => c.show("memory", { gram: (r.gram + 1) % orders }),
          },
          {
            symbol: "W",
            sub: "kv",
            label: `投影 ${(m.streams + 1) * m.dim}`,
            title: "将查表向量投影为各路残差流的 Key 和共享 Value",
          },
        ]
      }
      case "mhc": {
        const read = isRead(step)
        const plan = residualPlan(m)
        if (m.streams > 1) {
          const gated = plan.kind === "Gated residual"
          const mixing = plan.kind === "mHC"
          return [
            {
              symbol: read ? (gated ? "g" : "p") : "q",
              sub: read || gated ? "i" : "j",
              label: read ? (gated ? "逐通道门控" : "读出权重") : "写回权重",
              title: read ? "将多路残差流加权读出为子层输入" : "将子层输出 z 按权重写回各路残差流",
            },
            ...(mixing
              ? [
                  {
                    symbol: "C",
                    sub: "ij",
                    label: "流混合矩阵",
                    title: "经 Sinkhorn 归一化的双随机混合矩阵",
                  },
                ]
              : []),
            {
              symbol: "y",
              sub: String(r.stream),
              label: `流 ${r.stream} ↻`,
              title: mixing ? "点击切换残差输出流和混合矩阵列" : "点击切换残差输出流",
              active: true,
              action: () => c.show(isFFN(step) ? "write" : "inject", { stream: (r.stream + 1) % m.streams }),
            },
          ]
        }
        return [
          { symbol: "x", label: `残差流 d=${m.dim}`, title: "当前子层输入隐状态" },
          read
            ? { symbol: "rms", label: "RMSNorm", title: "沿隐藏维度归一化" }
            : { symbol: "z", label: "子层输出", title: "写回残差流的子层计算结果" },
        ]
      }
      case "csa": {
        const a = l.attention
        const layout = attentionPlan(m, l)
        if (l.draft && phase === "prefill")
          return [
            { symbol: "x", sub: "main", label: "主干上下文", title: "主干多层输入拼接投影并归一化" },
            { symbol: "KV", label: "写入缓存", title: "仅投影滑窗 KV，不生成 Draft Q" },
          ]
        if (inLoop(m, l)) {
          return [
            {
              symbol: "I",
              label: "第一轮 DSA",
              title: "点击切至第一轮稀疏索引路径",
              active: r.path === 0,
              action: () => c.show("attn", { path: 0 }),
            },
            {
              symbol: "W",
              label: `第二轮 SWA ${m.loop!.window}`,
              title: "点击切至第二轮双缓存联合路径",
              active: r.path === 1,
              action: () => c.show("attn", { path: 1 }),
            },
          ]
        }
        if (a === "CSA" || a === "CSA2" || a === "HCA") {
          return [
            {
              symbol: "W",
              label: `局部滑窗 ${m.window}`,
              title: "点击聚焦局部滑动窗口分支",
              active: r.path === 0,
              action: () => c.show("attn", { path: 0 }),
            },
            {
              symbol: a === "HCA" ? "C" : "I",
              label: a === "HCA" ? `压缩 KV ${l.ratio}:1` : `全局 Top-${m.budget}`,
              title: a === "HCA" ? "点击聚焦全部压缩 KV" : "点击聚焦全局压缩稀疏分支",
              active: r.path === 1,
              action: () => c.show("attn", { path: 1 }),
            },
            {
              symbol: "b",
              sub: "sink",
              label: attentionSink,
              title: sinkDescription,
              action: () => c.update({ op: m.flash ? "sink" : "softmax" }),
            },
          ]
        }
        if (a === "DSA") {
          return [
            {
              symbol: "c",
              sub: "KV",
              label: `Latent ${m.kvRank}`,
              title: "点击聚焦 MLA 共享 Latent 分支",
              active: r.path === 0,
              action: () => c.show("attn", { path: 0 }),
            },
            {
              symbol: "I",
              label: layout.pool ? `IndexPool ≤ ${layout.pool.groups - 1} 组` : `Top-${m.budget}`,
              title: "点击聚焦稀疏索引分支",
              active: r.path === 1,
              action: () => c.show("attn", { path: 1 }),
            },
          ]
        }
        if (a === "GDN" || a === "KDA") {
          return [
            {
              symbol: "S",
              sub: "t",
              label: "定长状态矩阵",
              title: "查看循环状态的逻辑形状",
              action: () => c.update({ op: "state" }),
            },
            {
              symbol: "α",
              label: a === "KDA" ? "逐通道衰减" : "标量衰减",
              title: "查看旧记忆遗忘门控",
              action: () => c.update({ op: "gates" }),
            },
            {
              symbol: "β",
              label: "Delta 写入步长",
              title: "查看 Delta 更新",
              action: () => c.update({ op: "delta" }),
            },
          ]
        }
        if (a === "MSA" || a === "QSA")
          return [
            {
              symbol: "|b|",
              label: `每块 ${m.blockSize} 个位置`,
              title: "查看块级打分",
              action: () => c.update({ op: "index-score" }),
            },
            {
              symbol: "k",
              label: `最多 ${layout.blocks} 块`,
              title: "查看 Top-K 块数",
              action: () => c.update({ op: "topk" }),
            },
          ]
        if (a === "GQA") {
          const n = m.heads / m.kvHeads
          return [
            { symbol: "Q", label: `${layout.heads} Q 头`, title: `每 ${n} 个 Q 头共享 1 组 KV` },
            {
              symbol: "K,V",
              sub: String(r.group),
              label: `组 ${r.group} / ${m.kvHeads} ↻`,
              title: "点击切换高亮的 KV 分组",
              active: true,
              action: () => c.update({ group: (r.group + 1) % m.kvHeads }),
            },
          ]
        }
        return [
          { symbol: "Q", label: `${layout.heads} Q 头`, title: "当前层 Q 投影" },
          {
            symbol: "K,V",
            label: l.draft && phase === "decode" ? `滑窗+${m.spark!.block}` : `上下文缓存`,
            title: "KV 缓存",
          },
        ]
      }
      case "moe": {
        if (!l.experts) {
          return [
            { symbol: "W", sub: "g,u", label: `升维 ${l.intermediate}`, title: "门控与上投影矩阵" },
            { symbol: "W", sub: "d", label: `降维 ${m.dim}`, title: "投影回残差流维度" },
          ]
        }
        const selected = c.selected()
        const isShared = r.expert >= l.experts
        return [
          {
            symbol: "w",
            sub: "e",
            label: isShared ? `路由 Top-${l.top}` : `专家 #${r.expert} ↻`,
            title: "点击在示例命中的路由专家间切换，同步联动专家网格与路径图",
            active: !isShared,
            action: () => {
              const curIdx = selected.indexOf(r.expert)
              const next = selected[(curIdx + 1) % selected.length] ?? selected[0] ?? 0
              c.show("ffn", { expert: next })
            },
          },
          ...(l.shared > 0
            ? [
                {
                  symbol: "S",
                  label:
                    l.shared > 1 && isShared
                      ? `共享专家 #${r.expert - l.experts} ↻`
                      : `共享专家 (${l.shared})`,
                  title: "点击聚焦常驻共享专家分支",
                  active: isShared,
                  action: () =>
                    c.show("ffn", {
                      expert: l.experts + (isShared ? (r.expert - l.experts + 1) % l.shared : 0),
                    }),
                },
              ]
            : []),
          {
            symbol: "E",
            label: `专家 ${l.experts} 选 ${l.top}`,
            title: `每 Token 从 ${l.experts} 个专家中激活 ${l.top} 个`,
          },
        ]
      }
      case "draft": {
        if (step.id === "taps")
          return [
            {
              symbol: "h",
              sub: "tap",
              label: `抽取 ${m.spark!.targets.map((i) => "L" + i).join("/")}`,
              title: "从主干多层抽取隐藏状态",
            },
          ]
        return [
          { symbol: "b", label: `Markov 秩 ${m.spark!.rank}`, title: "由前一个 Token 生成的 logits 偏置" },
          {
            symbol: "t",
            sub: String(r.slot + 1),
            label: `Draft 位置 ${r.slot + 1}/${m.spark!.block} ↻`,
            title: "点击切换 Draft 预测位置",
            active: true,
            action: () => c.show(step.id, { slot: (r.slot + 1) % m.spark!.block }),
          },
        ]
      }
    }
  })

  const isMultiMhc = () => c.step().part === "mhc" && m.streams > 1

  return (
    <Show when={items().length > 0}>
      <div
        class={cn(
          "mt-3 flex items-center justify-center gap-x-2 gap-y-1.5 border-t border-line-subtle pt-2.5 text-caption",
          isMultiMhc() ? "flex-nowrap justify-center-safe overflow-x-auto" : "flex-wrap",
        )}
        aria-label="公式符号联动"
      >
        <For each={items()} keyed={false}>
          {(item) => (
            <Show
              when={item().action}
              fallback={
                <span
                  title={item().title}
                  class="inline-flex shrink-0 items-baseline gap-1.5 px-1.5 py-0.5 whitespace-nowrap text-soft"
                >
                  <SymbolLabel item={item()} />
                </span>
              }
            >
              <button
                type="button"
                title={item().title}
                aria-pressed={item().active === undefined ? undefined : pressed(!!item().active)}
                onClick={() => item().action?.()}
                class={cn(
                  "inline-flex shrink-0 items-baseline gap-1.5 rounded-md border px-2 py-0.5 font-medium whitespace-nowrap transition-colors",
                  item().active
                    ? "border-primary-border bg-primary-soft text-primary"
                    : "border-line bg-surface-subtle/70 text-body hover:border-line-strong hover:text-ink",
                )}
              >
                <SymbolLabel item={item()} />
              </button>
            </Show>
          )}
        </For>
      </div>
    </Show>
  )
}
