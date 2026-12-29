import { For, Show, createMemo } from "solid-js"
import type { Phase } from "../../../domain/model"
import type { Dimensions } from "./dimensions"
import type { ArchSpec, NodeInspectInfo } from "./spec"
import {
  FlowWire,
  Inspectable,
  ModuleBox,
  OpCircle,
  Reveal,
  SvgMath,
  VectorBar,
  WeightBox,
  svgTextStyle,
  sampleScores,
  sampleWeights,
  segmentFill,
} from "./FlowPrimitives"

// One illustrative head. A causal dense prefill is triangular. A single
// decode query or an already gathered sparse row only shows visible keys.
function AttentionSlice(p: {
  x: number
  y: number
  w: number
  dims: Dimensions
  phase: Phase
  weights?: boolean
  sink?: boolean
  tone: "orange" | "blue"
  inspect: NodeInspectInfo
  onInspect: (info: NodeInspectInfo | null, pin?: boolean) => void
}) {
  const count = () => Math.min(sampleScores.length, p.dims.read)
  const rows = createMemo(() => {
    const size = count()
    const height = p.phase === "prefill" && !p.dims.limited ? size : 1
    return Array.from({ length: height }, (_, i) => {
      const scores = sampleScores.slice(0, height === 1 ? size : i + 1)
      return p.weights ? sampleWeights(!!p.sink, scores) : scores
    })
  })
  return (
    <Inspectable inspect={p.inspect} onInspect={p.onInspect}>
      <rect
        x={p.x}
        y={p.y}
        width={p.w}
        height={22}
        fill="var(--color-surface-subtle)"
        stroke="var(--color-line)"
      />
      <For each={rows()}>
        {(row, i) => (
          <For each={row}>
            {(v, j) => (
              <rect
                x={p.x + (j() * p.w) / count()}
                y={p.y + (i() * 22) / rows().length}
                width={p.w / count()}
                height={22 / rows().length}
                fill={segmentFill(v, p.tone)}
                stroke="var(--color-paper)"
                stroke-width={0.65}
              />
            )}
          </For>
        )}
      </For>
    </Inspectable>
  )
}

export function RightAttentionColumn(p: {
  dims: Dimensions
  spec: ArchSpec
  phase: Phase
  showScores: boolean
  dimScores?: boolean
  showOutput: boolean
  dimOutput?: boolean
  sinkIntoSoftmax?: boolean
  scoreFormulaTex: string
  qWireY: number
  qWireStartX: number
  kWireX: number
  kWireY: number
  vWireX: number
  vWireY: number
  lowRankWo?: boolean
  inverseRope?: boolean
  onInspect: (info: NodeInspectInfo | null, pin?: boolean) => void
}) {
  const s = () => p.spec
  const isPrefill = () => p.phase === "prefill"
  const sink = () => p.sinkIntoSoftmax || s().arch === "csa" || s().arch === "csa2"
  const scoreX = 1004
  const scoreW = 144
  const mulScoreCx = 914
  const mulScoreCy = 150
  const mulValCx = 1076
  const mulValCy = 352

  return (
    <>
      <Reveal show={p.showScores} dim={p.dimScores}>
        {/* Q path sweeping cleanly across top into QK^T */}
        <FlowWire
          d={`M ${p.qWireStartX} ${p.qWireY} L ${p.qWireStartX + 16} ${p.qWireY} L ${p.qWireStartX + 16} 70 L ${mulScoreCx} 70 L ${mulScoreCx} ${mulScoreCy - 17}`}
          tone="blue"
        />
        {/* K / Concat KV path into QK^T */}
        <FlowWire d={`M ${p.kWireX} ${p.kWireY} L ${mulScoreCx - 17} ${mulScoreCy}`} tone="orange" />

        <OpCircle cx={mulScoreCx} cy={mulScoreCy} tex="\otimes" tone="orange" />
        <SvgMath
          x={p.dims.limited ? 944 : mulScoreCx}
          y={195}
          w={122}
          h={50}
          tex={p.scoreFormulaTex}
          color="var(--color-body)"
          size={12}
        />
        <FlowWire d={`M ${mulScoreCx + 17} ${mulScoreCy} L ${scoreX - 4} ${mulScoreCy}`} tone="slate" />

        {/* Attention Scores */}
        <text
          x={scoreX + scoreW / 2}
          y={102}
          text-anchor="middle"
          fill="var(--color-ink)"
          style={svgTextStyle(12.5, 700)}
        >
          {isPrefill() ? "因果注意力分数" : "注意力分数"}
          {p.dims.limited && "（上限）"}
        </text>
        <SvgMath
          x={scoreX + scoreW / 2}
          y={119}
          w={180}
          tex={p.dims.scores.tex}
          color="var(--color-soft)"
          size={11}
        />
        <AttentionSlice
          dims={p.dims}
          phase={p.phase}
          x={scoreX}
          y={139}
          w={scoreW}
          tone="orange"
          inspect={{
            id: p.sinkIntoSoftmax || s().arch === "dsa" || s().arch === "blocks" ? "ext-scores" : "scores",
            title: isPrefill() ? "因果注意力分数矩阵" : "单步注意力分数向量",
            shapeTex: p.dims.scores.shapeTex,
            detail: p.dims.limited
              ? "L 是单步查询可读位置数上限。不同位置的有效长度可以不同，图中省略填充与掩码。"
              : isPrefill()
                ? "Prefill 阶段对整段序列并行计算下三角因果点积，未来 Token 位置掩码为负无穷。"
                : "Decode 阶段仅用当前单步 Q 与历史缓存条目点积打分。",
          }}
          onInspect={p.onInspect}
        />

        {/* Down to SOFTMAX */}
        <FlowWire d={`M ${mulValCx} 163 L ${mulValCx} 188`} tone="slate" />
        <ModuleBox x={scoreX + 20} y={190} w={scoreW - 40} h={28} title="SOFTMAX" tone="slate" />
        <Show when={p.sinkIntoSoftmax}>
          <FlowWire d="M 914 240 H 990 V 204 H 1022" tone="orange" dashed />
        </Show>
        <FlowWire d={`M ${mulValCx} 220 L ${mulValCx} 248`} tone="slate" />

        <text
          x={scoreX - 10}
          y={264}
          text-anchor="end"
          fill="var(--color-ink)"
          style={svgTextStyle(12.5, 700)}
        >
          权重示意
        </text>
        <SvgMath
          x={scoreX + scoreW / 2}
          y={288}
          w={190}
          tex={p.dims.scores.tex}
          color="var(--color-soft)"
          size={10.5}
        />
        <AttentionSlice
          dims={p.dims}
          phase={p.phase}
          weights
          sink={sink()}
          x={scoreX}
          y={250}
          w={scoreW}
          tone="blue"
          inspect={{
            id: p.sinkIntoSoftmax || s().arch === "dsa" || s().arch === "blocks" ? "ext-weights" : "weights",
            title: "归一化注意力权重",
            shapeTex: p.dims.scores.shapeTex,
            detail: sink()
              ? "可见位置与 Sink 共享 Softmax 分母。图中仅列参与 Value 聚合的权重。"
              : "经 Softmax 将打分转换为概率分布，用于对历史 Value 加权聚合。",
          }}
          onInspect={p.onInspect}
        />
      </Reveal>

      <Reveal show={p.showOutput} dim={p.dimOutput}>
        <FlowWire d={`M ${mulValCx} 298 L ${mulValCx} ${mulValCy - 17}`} tone="blue" />
        <FlowWire d={`M ${p.vWireX} ${p.vWireY} L ${mulValCx - 17} ${mulValCy}`} tone="teal" />

        <OpCircle cx={mulValCx} cy={mulValCy} tex="\otimes" tone="teal" />
        <FlowWire d={`M ${mulValCx} ${mulValCy + 17} L ${mulValCx} 382`} tone="slate" />

        <text x={1140} y={397} fill="var(--color-soft)" style={svgTextStyle(11, 600)}>
          {p.inverseRope ? "Inv-RoPE" : "各头输出"}
        </text>
        <VectorBar
          x={scoreX + 18}
          y={384}
          w={scoreW - 36}
          h={17}
          segments={5}
          tone="teal"
          stacked={2}
          inspect={{
            id: "head-readout",
            title: p.inverseRope ? "加权输出与 Inverse RoPE" : "各头加权输出",
            shapeTex: p.dims.readout.shapeTex,
            detail: p.inverseRope
              ? `按概率加权求和，再对 ${s().ropeDim} 维 RoPE 通道执行 Inverse RoPE。`
              : "每个 Q 头分别加权汇总可见位置的 Value。",
          }}
          onInspect={p.onInspect}
        />
        <SvgMath
          x={scoreX + 10}
          y={393}
          w={174}
          align="right"
          tex={p.dims.readout.tex}
          color="var(--color-soft)"
          size={11}
        />

        <VectorBar
          x={scoreX + 10}
          y={408}
          w={scoreW - 20}
          h={17}
          segments={6}
          tone="blue"
          inspect={{
            id: "joined-heads",
            title: "多头拼接",
            shapeTex: p.dims.joined.shapeTex,
            detail: `将 ${s().qHeads} 个 Q 头的输出沿通道拼接，每个头输出 ${s().vHeadDim} 维。`,
          }}
          onInspect={p.onInspect}
        />
        <text
          x={scoreX + scoreW - 4}
          y={420}
          text-anchor="start"
          fill="var(--color-soft)"
          style={svgTextStyle(10.5, 600)}
        >
          拼接
        </text>
        <SvgMath
          x={scoreX + 4}
          y={416}
          w={174}
          align="right"
          tex={p.dims.joined.tex}
          color="var(--color-soft)"
          size={10.5}
        />

        <FlowWire d={`M ${mulValCx} 427 L ${mulValCx} 441`} tone="slate" />
        <Show when={!p.lowRankWo}>
          <SvgMath
            x={1026}
            y={458}
            w={176}
            align="right"
            tex={p.dims.wo.tex}
            color="var(--color-soft)"
            size={11}
          />
        </Show>
        <Show
          when={p.lowRankWo}
          fallback={
            <WeightBox
              x={mulValCx - 42}
              y={442}
              w={84}
              h={30}
              tex="W^O"
              tone="blue"
              inspect={{
                id: "wo",
                title: "输出投影矩阵",
                shapeTex: p.dims.wo.shapeTex,
                detail: `稠密线性投影，约 ${s().woDenseM.toFixed(1)}M 参数，将多头拼接结果映射回残差流维度。`,
              }}
              onInspect={p.onInspect}
            />
          }
        >
          <WeightBox
            x={mulValCx - 54}
            y={442}
            w={108}
            h={30}
            tex="W^O_a \cdot W^O_b"
            tone="orange"
            inspect={{
              id: "wo-lowrank",
              title: "分组低秩输出投影",
              shape: `${s().woGroups} 组 · 秩 ${s().woRank}`,
              detail: `将稠密输出矩阵参数量从 ${s().woDenseM.toFixed(1)}M 压降至 ${s().woFactorizedM.toFixed(1)}M（节省 ${s().woSavingPct}%）。`,
            }}
            onInspect={p.onInspect}
          />
        </Show>

        <FlowWire d={`M ${mulValCx} 474 L ${mulValCx} 494`} tone="slate" />
        <VectorBar
          x={scoreX + 8}
          y={496}
          w={scoreW - 16}
          h={22}
          segments={6}
          tone="slate"
          stacked={p.dims.sequenceStack}
          bottomTex={p.dims.input.tex}
          inspect={{
            id: "output",
            title: "注意力输出",
            shapeTex: p.dims.input.shapeTex,
            detail: "输出投影恢复隐藏维度 d，保持 Batch 与序列长度不变。",
          }}
          onInspect={p.onInspect}
        />
        <SvgMath
          x={scoreX + 2}
          y={507}
          w={120}
          align="right"
          tex={isPrefill() ? "U\\text{ (输出)}" : "u_t\\text{ (输出)}"}
          color="var(--color-ink)"
          size={11.5}
        />

        <Show when={!isPrefill()}>
          <FlowWire d={`M ${mulValCx} 538 L ${mulValCx} 574 L 78 574 L 78 344`} tone="orange" width={1.8} />
          <rect x={448} y={560} width={324} height={26} fill="var(--color-paper)" />
          <SvgMath
            x={610}
            y={573}
            w={316}
            h={26}
            tex="\text{自回归生成：}\; u_t \longrightarrow h_{t+1}"
            color="var(--color-mech-draft)"
            size={12}
          />
        </Show>
      </Reveal>
    </>
  )
}

export function InputTokenNode(p: {
  dims: Dimensions
  labelTex?: string
  extended?: boolean
  phase: Phase
  onInspect: (info: NodeInspectInfo | null, pin?: boolean) => void
}) {
  const isPrefill = () => p.phase === "prefill"
  return (
    <g>
      <text x={78} y={252} text-anchor="middle" fill="var(--color-ink)" style={svgTextStyle(12.5, 700)}>
        {isPrefill() ? "序列隐状态" : "当前 Token 隐状态"}
      </text>
      <SvgMath
        x={78}
        y={271}
        w={110}
        tex={isPrefill() ? "H" : (p.labelTex ?? "h_t")}
        color="var(--color-soft)"
        size={13}
      />
      <VectorBar
        x={28}
        y={286}
        w={100}
        h={24}
        segments={6}
        tone="slate"
        stacked={p.dims.sequenceStack}
        bottomTex={p.dims.input.tex}
        inspect={{
          id: p.extended ? "ext-input" : "input",
          title: isPrefill() ? "Prefill 并行输入序列" : "Decode 单步 Token 输入",
          shapeTex: p.dims.input.shapeTex,
          detail: isPrefill()
            ? "每条序列一次输入 N 个 Token。堆叠层表示多个 Token 位置，层数仅作示意。"
            : "每条序列只输入当前 Token，因此画成单层。历史信息从缓存或循环状态读取。",
        }}
        onInspect={p.onInspect}
      />
    </g>
  )
}
