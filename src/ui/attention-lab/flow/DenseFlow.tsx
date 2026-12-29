import { For, Show, createMemo } from "solid-js"
import type { Phase } from "../../../domain/model"
import { InputTokenNode, RightAttentionColumn } from "./AttentionColumn"
import { CacheStack, FlowWire, ModuleBox, Reveal, VectorBar, WeightBox } from "./FlowPrimitives"
import type { Dimensions } from "./dimensions"
import type { ArchSpec, DrillId, NodeInspectInfo } from "./spec"

type ProjectionProps = {
  spec: ArchSpec
  phase: Phase
  dims: Dimensions
  onInspect: (info: NodeInspectInfo | null, pin?: boolean) => void
}

const projections = [
  {
    key: "q",
    weight: "wq",
    name: "Q",
    title: "Q ",
    y: 148,
    tone: "blue",
    detail: "每个 Q 头独立计算注意力分数。",
  },
  {
    key: "k",
    weight: "wk",
    name: "K",
    title: "K ",
    y: 298,
    tone: "orange",
    detail: "K 与 Q 沿最后一维做点积，因此两者的 head_dim 均为 dₖ。",
  },
  {
    key: "v",
    weight: "wv",
    name: "V",
    title: "V ",
    y: 452,
    tone: "teal",
    detail: "按注意力权重汇总各位置的 V，每头输出维度为 dᵥ。",
  },
] as const

export function HeadProjections(p: ProjectionProps) {
  return (
    <For each={projections}>
      {(row) => (
        <>
          <FlowWire d={`M 130 298 H 154 V ${row.y} H 182`} tone={row.tone} />
          <WeightBox
            x={186}
            y={row.y - 22}
            tex={p.spec.swaShared ? `f_${row.name}` : `W^${row.name}`}
            tone={row.tone}
            dimTex={p.spec.swaShared ? undefined : p.dims[row.weight].tex}
            inspect={
              p.spec.swaShared
                ? undefined
                : {
                    id: row.weight,
                    title: row.title + "投影",
                    shapeTex: p.dims[row.weight].shapeTex,
                    detail: "矩阵按所有头合并展示。整个批次和所有位置共用同一组参数，权重没有 B 轴。",
                  }
            }
            onInspect={p.onInspect}
          />
          <FlowWire d={`M 240 ${row.y} H 274`} tone={row.tone} />
          <VectorBar
            x={278}
            y={row.y - 11}
            w={116}
            tone={row.tone}
            stacked={row.key === "q" || p.spec.kvHeads > 1 ? 2 : 0}
            topTex={
              p.spec.swaShared
                ? row.name
                : `${row.name} = \\operatorname{split}(${p.phase === "prefill" ? "H" : "h_t"} W^${row.name})`
            }
            bottomTex={p.dims[row.key].tex}
            inspect={{
              id: `${p.spec.arch}-${row.key}`,
              title: row.title + "向量 " + row.name,
              shapeTex: p.dims[row.key].shapeTex,
              detail: p.spec.swaShared
                ? "图中按头展示逻辑视图，K 与 V 共享缓存。"
                : "投影后分头并转置为 [Batch, 头数, seq_len, head_dim]。" + row.detail,
            }}
            onInspect={p.onInspect}
          />
        </>
      )}
    </For>
  )
}

export function DenseFlow(p: ProjectionProps & { stage: number; onDrill: (id: DrillId) => void }) {
  const grouped = () => p.spec.arch === "gqa"
  const full = () => p.phase === "prefill"
  const ratio = () => p.spec.qHeads / p.spec.kvHeads
  const rows = createMemo(() => {
    const n = p.dims.n
    const count = Math.min(n, 8)
    return Array.from({ length: count }, (_, i) => ({
      label: (i === 0 && n > count ? "…" : "") + (n - count + i),
      highlighted: !full() && i === count - 1,
    }))
  })
  return (
    <>
      <InputTokenNode dims={p.dims} phase={p.phase} onInspect={p.onInspect} />
      <Reveal show={p.stage >= 0} dim={p.stage > 0 && p.stage < 3}>
        <HeadProjections spec={p.spec} dims={p.dims} phase={p.phase} onInspect={p.onInspect} />
      </Reveal>
      <Reveal show={p.stage >= 1} dim={p.stage === 2}>
        <Show when={grouped()}>
          <ModuleBox
            x={420}
            y={168}
            w={128}
            h={68}
            title={`GQA ${ratio()}:1 分组共享`}
            subtitle={`${p.spec.qHeads} Q 共享 ${p.spec.kvHeads} KV`}
            tone="blue"
            drillLabel="展开头分组图"
            onClick={() => p.onDrill("grouping")}
            inspect={{
              id: "gqa-group",
              title: "GQA 分组映射",
              shape: `${p.spec.qHeads} Q / ${p.spec.kvHeads} KV`,
              detail: "切换 MHA、GQA 和 MQA，比较 Q 头与 KV 头的对应关系。",
            }}
            onInspect={p.onInspect}
          />
        </Show>
        <For each={["k", "v"] as const}>
          {(key) => {
            const isKey = key === "k"
            const tone = isKey ? "orange" : "teal"
            const name = isKey ? "Key" : "Value"
            const shape = () => (isKey ? p.dims.kCache : p.dims.vCache)
            return (
              <>
                <FlowWire
                  d={isKey ? "M 398 298 H 492 V 268 H 562" : "M 398 452 H 562"}
                  tone={tone}
                  label={full() ? "整段写入" : "追加一行"}
                  labelX={482}
                  labelY={isKey ? 318 : 440}
                />
                <CacheStack
                  x={566}
                  y={isKey ? 92 : 316}
                  w={232}
                  h={204}
                  title={isKey ? "Key 缓存" : "Value 缓存"}
                  tone={tone}
                  stacked={p.spec.kvHeads > 1 ? 2 : 0}
                  badgeText={grouped() ? "组内共享" : "各头独立"}
                  rows={rows()}
                  footerTex={shape().tex}
                  inspect={{
                    id: `${p.spec.arch}-${key}cache`,
                    title: (grouped() ? "分组共享" : "独立") + name + " 缓存",
                    shapeTex: shape().shapeTex,
                    detail:
                      (full() ? "并行写入整段序列。" : "已有 N−1 个位置，追加本步后共 N 个。") +
                      "图中展示一个样本、一个 KV 头的末尾位置，行号从 0 开始。",
                  }}
                  onInspect={p.onInspect}
                />
              </>
            )
          }}
        </For>
      </Reveal>
      <RightAttentionColumn
        spec={p.spec}
        phase={p.phase}
        dims={p.dims}
        showScores={p.stage >= 2}
        showOutput={p.stage >= 3}
        scoreFormulaTex={
          grouped() ? "\\frac{Q_i K_{g(i)}^\\top}{\\sqrt{d_k}}" : "\\frac{Q_i K_i^\\top}{\\sqrt{d_k}}"
        }
        qWireStartX={398}
        qWireY={148}
        kWireX={800}
        kWireY={150}
        vWireX={800}
        vWireY={352}
        onInspect={p.onInspect}
      />
    </>
  )
}
