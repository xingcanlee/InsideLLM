import { For, Show, createMemo } from "solid-js"
import type { View } from "../controller"
import { inLoop } from "../domain/model"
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
            { symbol: "e", sub: "2,3", label: "N-gram 查表", title: "2-gram / 3-gram 哈希查表嵌入" },
            { symbol: "g", label: "门控权重", title: "Sigmoid 门控决定记忆注入强度" },
            { symbol: "Conv", label: "短卷积", title: "沿序列轴局部混合记忆特征" },
          ]
        }
        return [
          {
            symbol: "g",
            sub: "j",
            label: r.mask ? "门控已启用" : "门控=0（关闭）",
            title: "点击切换当前 Token 的 Engram 门控注入状态",
            active: r.mask,
            action: () => c.update({ mask: !r.mask }),
          },
          {
            symbol: "h",
            sub: `${r.gram + 2}`,
            label: `${r.gram + 2}-gram 哈希`,
            title: "点击切换 2-gram / 3-gram / 4-gram 示例",
            action: () => c.show("memory", { gram: (r.gram + 1) % Math.max(1, (m.memory?.max ?? 3) - 1) }),
          },
          {
            symbol: "W",
            sub: "kv",
            label: `投影 ${5 * m.dim}`,
            title: "将多头 N-gram 查表向量投影为每路残差流的 K/V",
          },
        ]
      }
      case "mhc": {
        if (m.streams > 1) {
          const nextStream = (r.stream + 1) % m.streams
          const read = isRead(step)
          return [
            {
              symbol: read ? "p" : "q",
              sub: "j",
              label: read ? "读出权重" : "写回权重",
              title: read ? "将多路残差流加权读出为子层输入" : "将子层输出 z 按权重写回各路残差流",
            },
            {
              symbol: "C",
              sub: "ij",
              label: "流混合矩阵",
              title: m.hy4 || m.gated ? "多路残差状态传递" : "经 Sinkhorn 归一化的双随机混合矩阵",
            },
            {
              symbol: "y",
              sub: String(r.stream),
              label: `流 ${r.stream} ↻`,
              title: "点击切换高亮的残差输出流编号 j，同步联动左侧结构图与混合矩阵列",
              active: true,
              action: () => c.show(isFFN(step) ? "write" : "inject", { stream: nextStream }),
            },
          ]
        }
        return [
          { symbol: "x", label: `残差流 d=${m.dim}`, title: "当前层输入隐状态" },
          { symbol: "rms", label: "均方根归一化", title: "按通道均方根缩放隐状态稳定数值" },
        ]
      }
      case "csa": {
        const a = l.attention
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
              label: `近距滑窗 ${m.window}`,
              title: "点击聚焦近距无损滑动窗口分支",
              active: r.path === 0,
              action: () => c.show("attn", { path: 0 }),
            },
            {
              symbol: a === "HCA" ? "C" : "I",
              label: a === "HCA" ? `压缩槽 ${l.ratio}:1` : `长程 Top-${m.budget}`,
              title: "点击聚焦长程压缩稀疏分支",
              active: r.path === 1,
              action: () => c.show("attn", { path: 1 }),
            },
            ...(m.flash
              ? [
                  {
                    symbol: "b",
                    sub: "sink",
                    label: "汇聚偏置",
                    title: "可学习 Attention Sink 吸收冗余概率质量",
                  },
                ]
              : []),
          ]
        }
        if (a === "DSA") {
          return [
            {
              symbol: "c",
              sub: "KV",
              label: `潜变量 ${m.kvRank}`,
              title: "点击聚焦 MLA 共享潜变量分支",
              active: r.path === 0,
              action: () => c.show("attn", { path: 0 }),
            },
            {
              symbol: "I",
              label: `Top-${m.budget}`,
              title: "点击聚焦稀疏索引分支",
              active: r.path === 1,
              action: () => c.show("attn", { path: 1 }),
            },
          ]
        }
        if (a === "GDN" || a === "KDA") {
          return [
            { symbol: "S", sub: "t", label: "定长状态矩阵", title: "恒定显存状态矩阵，不随上下文长度增长" },
            { symbol: "α", label: a === "KDA" ? "逐通道衰减" : "标量衰减", title: "旧记忆遗忘门控" },
            { symbol: "β", label: "Delta 写入步长", title: "控制新键值增量擦写强度" },
          ]
        }
        if (a === "GQA") {
          const n = m.heads / m.kvHeads
          return [
            { symbol: "Q", label: `${m.heads} 查询头`, title: `每 ${n} 个查询头共享 1 组 KV` },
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
          { symbol: "Q", label: `${m.heads} 查询头`, title: "当前层查询投影" },
          {
            symbol: "K,V",
            label: l.draft && phase === "decode" ? `滑窗+${m.spark!.block}` : `上下文缓存`,
            title: "键与值缓存",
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
                  label: `共享专家 (${l.shared})`,
                  title: "点击聚焦常驻共享专家分支",
                  active: isShared,
                  action: () => c.show("ffn", { expert: l.experts }),
                },
              ]
            : []),
          {
            symbol: "E",
            label: `池 ${l.experts} 选 ${l.top}`,
            title: `每 Token 从 ${l.experts} 个专家中激活 ${l.top} 个`,
          },
        ]
      }
      case "draft": {
        return [
          {
            symbol: "h",
            sub: "tap",
            label: `抽取 ${m.spark!.targets.map((i) => "L" + i).join("/")}`,
            title: "从主干多层抽取隐藏状态",
          },
          ...(phase === "decode"
            ? [
                {
                  symbol: "t",
                  sub: String(r.slot + 1),
                  label: `草稿位 ${r.slot + 1}/${m.spark!.block} ↻`,
                  title: "点击切换草稿预测位置",
                  active: true,
                  action: () => c.show(step.id, { slot: (r.slot + 1) % m.spark!.block }),
                },
              ]
            : []),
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
          isMultiMhc() ? "flex-nowrap overflow-x-auto" : "flex-wrap",
        )}
        aria-label="公式符号联动"
      >
        <For each={items()}>
          {(item) =>
            item.action ? (
              <button
                type="button"
                title={item.title}
                aria-pressed={item.active ? "true" : "false"}
                onClick={item.action}
                class={cn(
                  "inline-flex shrink-0 items-baseline gap-1.5 rounded-md border px-2 py-0.5 whitespace-nowrap transition-colors",
                  item.active
                    ? "border-primary-border bg-primary-soft text-primary"
                    : "border-line bg-surface-subtle/70 text-body hover:border-line-strong hover:text-ink",
                )}
              >
                <span class="font-serif text-[13.5px] font-semibold italic">
                  {item.symbol}
                  {item.sub && <sub class="not-italic">{item.sub}</sub>}
                </span>
                <span class="font-sans text-[12px] font-medium">{item.label}</span>
              </button>
            ) : (
              <span
                title={item.title}
                class="inline-flex shrink-0 items-baseline gap-1.5 px-1.5 py-0.5 whitespace-nowrap text-soft"
              >
                <span class="font-serif text-[13.5px] font-semibold text-ink italic">
                  {item.symbol}
                  {item.sub && <sub class="not-italic">{item.sub}</sub>}
                </span>
                <span class="font-sans text-[12px]">{item.label}</span>
              </span>
            )
          }
        </For>
      </div>
    </Show>
  )
}
