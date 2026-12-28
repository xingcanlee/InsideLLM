import type { JSX } from "@solidjs/web"
import { Match, Show, Switch } from "solid-js"
import type { Phase } from "../../../domain/model"
import { DiagramCanvas, type CanvasControls } from "../../DiagramCanvas"
import {
  CacheStack,
  FlowDefs,
  FlowWire,
  ModuleBox,
  OpCircle,
  Reveal,
  SvgMath,
  VectorBar,
  WeightBox,
  svgTextStyle,
  sampleScores,
  sampleWeights,
} from "./FlowPrimitives"
import { fmtComma, type ArchSpec, type DrillId, type NodeInspectInfo } from "./spec"
import { ExtendedFlowContent } from "./ExtendedFlows"

const CONTEXT_TOKENS = ["<BOS>", "深度", "求索", "模型", "支持", "百万", "长文", "推理"]

function RightAttentionColumn(p: {
  spec: ArchSpec
  phase: Phase
  showScores: boolean
  dimScores?: boolean
  showOutput: boolean
  dimOutput?: boolean
  scoreDimTex: string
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

        <OpCircle cx={mulScoreCx} cy={mulScoreCy} tex="\otimes" tone="orange" subTex={p.scoreFormulaTex} />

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
        </text>
        <SvgMath
          x={scoreX + scoreW / 2}
          y={119}
          w={180}
          tex={p.scoreDimTex}
          color="var(--color-soft)"
          size={11}
        />
        <VectorBar
          x={scoreX}
          y={139}
          w={scoreW}
          h={22}
          values={sampleScores}
          tone="orange"
          stacked={isPrefill() ? 3 : 2}
          inspect={{
            id: "scores",
            title: isPrefill() ? "因果注意力分数矩阵" : "单步注意力分数向量",
            shapeTex: p.scoreDimTex,
            detail: isPrefill()
              ? "Prefill 阶段对整段序列并行计算下三角因果点积，未来词元位置掩码为负无穷。"
              : "Decode 阶段仅用当前单步查询与历史缓存条目点积打分。",
          }}
          onInspect={p.onInspect}
        />

        {/* Down to SOFTMAX */}
        <FlowWire d={`M ${mulValCx} 163 L ${mulValCx} 188`} tone="slate" />
        <ModuleBox x={scoreX + 20} y={190} w={scoreW - 40} h={28} title="SOFTMAX" tone="slate" />
        <FlowWire d={`M ${mulValCx} 220 L ${mulValCx} 248`} tone="slate" />

        {/* Attention Weights bar — label placed cleanly to LEFT with generous clearance from x=884 wire */}
        <text
          x={scoreX - 10}
          y={258}
          text-anchor="end"
          fill="var(--color-ink)"
          style={svgTextStyle(12.5, 700)}
        >
          权重示意
        </text>
        <SvgMath
          x={scoreX - 10}
          y={274}
          w={106}
          align="right"
          tex={p.scoreDimTex}
          color="var(--color-soft)"
          size={10.5}
        />
        <VectorBar
          x={scoreX}
          y={250}
          w={scoreW}
          h={22}
          values={sampleWeights(s().arch === "csa" || s().arch === "csa2")}
          tone="blue"
          stacked={isPrefill() ? 3 : 2}
          inspect={{
            id: "weights",
            title: "归一化注意力权重",
            shape: s().arch === "csa" || s().arch === "csa2" ? "含 Sink 后总和为 1" : "每行和为 1",
            detail:
              s().arch === "csa" || s().arch === "csa2"
                ? "长程槽、近距滑窗与可学习 Sink 共享同一 Softmax 分母。"
                : "经 Softmax 将打分转换为概率分布，用于对历史 Value 加权聚合。",
          }}
          onInspect={p.onInspect}
        />
      </Reveal>

      <Reveal show={p.showOutput} dim={p.dimOutput}>
        <FlowWire d={`M ${mulValCx} 274 L ${mulValCx} ${mulValCy - 17}`} tone="blue" />
        <FlowWire d={`M ${p.vWireX} ${p.vWireY} L ${mulValCx - 17} ${mulValCy}`} tone="teal" />

        <OpCircle cx={mulValCx} cy={mulValCy} tex="\otimes" tone="teal" />
        <FlowWire d={`M ${mulValCx} ${mulValCy + 17} L ${mulValCx} 382`} tone="slate" />

        {/* Per-head output + Concat */}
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
            title: p.inverseRope ? "加权读出与逆旋转" : "逐头加权读出",
            shapeTex: `${isPrefill() ? "N" : "1"} \\times ${s().qHeads} \\times ${s().vHeadDim}`,
            detail: p.inverseRope
              ? `按概率加权求和，再对 ${s().ropeDim} 维位置通道执行逆旋转。`
              : "每个查询头分别加权汇总可见位置的 Value。",
          }}
          onInspect={p.onInspect}
        />
        <SvgMath
          x={scoreX + 10}
          y={393}
          w={78}
          align="right"
          tex={p.inverseRope ? "R_t^{-1}o_{t,i}" : "o_{t,i}"}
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
            shapeTex: `${isPrefill() ? "N" : "1"} \\times ${fmtComma(s().qHeads * s().vHeadDim)}`,
            detail: `将 ${s().qHeads} 个查询头的读出结果沿通道拼接，每个头输出 ${s().vHeadDim} 维。`,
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
          w={92}
          align="right"
          tex={`${isPrefill() ? "N" : "1"} \\times (h \\cdot d_v)`}
          color="var(--color-soft)"
          size={10.5}
        />

        <FlowWire d={`M ${mulValCx} 427 L ${mulValCx} 441`} tone="slate" />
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
                shapeTex: `${fmtComma(s().qHeads * s().vHeadDim)} \\to ${fmtComma(s().dim)}`,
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
          stacked={isPrefill() ? 2 : 0}
          bottomTex={isPrefill() ? `N \\times ${fmtComma(s().dim)}` : `1 \\times ${fmtComma(s().dim)}`}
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
            tex="\text{自回归生成闭环：}\; u_t \longrightarrow h_{t+1}"
            color="var(--color-mech-draft)"
            size={12}
          />
        </Show>
      </Reveal>
    </>
  )
}

function InputTokenNode(p: {
  spec: ArchSpec
  phase: Phase
  labelTex?: string
  onInspect: (info: NodeInspectInfo | null, pin?: boolean) => void
}) {
  const isPrefill = () => p.phase === "prefill"
  return (
    <g>
      <text x={78} y={252} text-anchor="middle" fill="var(--color-ink)" style={svgTextStyle(12.5, 700)}>
        {isPrefill() ? "序列隐状态" : "当前词隐状态"}
      </text>
      <SvgMath
        x={78}
        y={271}
        w={110}
        tex={isPrefill() ? "H_{1:N}" : (p.labelTex ?? "h_t")}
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
        stacked={isPrefill() ? 2 : 0}
        bottomTex={isPrefill() ? `N \\times ${fmtComma(p.spec.dim)}` : `1 \\times ${fmtComma(p.spec.dim)}`}
        inspect={{
          id: "input",
          title: isPrefill() ? "Prefill 并行输入序列" : "Decode 单步词元输入",
          shapeTex: isPrefill() ? `N \\times ${fmtComma(p.spec.dim)}` : `1 \\times ${fmtComma(p.spec.dim)}`,
          detail: isPrefill()
            ? "一次送入提示词全部 N 个 Token，矩阵乘法计算密度高（Compute-Bound）。"
            : "每步仅送入刚生成的 1 个 Token，核心瓶颈在反复读取历史 KV 缓存（Memory-Bound）。",
        }}
        onInspect={p.onInspect}
      />
    </g>
  )
}

// The compressed attention variants have the same projection layout.
// The shared long-range cache and the per-layer window diverge after this point.
function CompressionProjections(p: {
  spec: ArchSpec
  phase: Phase
  onInspect: (info: NodeInspectInfo | null, pin?: boolean) => void
}) {
  const s = () => p.spec
  const shared = () => s().arch === "csa2"
  const sequence = () => (p.phase === "prefill" ? "N" : "1")
  const rows = (n: number) => `${sequence()} \\times ${fmtComma(n)}`
  return (
    <>
      <FlowWire d="M 130 298 L 146 298 L 146 146 L 164 146" tone="blue" />
      <FlowWire d="M 130 298 L 146 298 L 146 382 L 164 382" tone="teal" />
      <WeightBox
        x={168}
        y={124}
        w={48}
        h={44}
        tex="W^{DQ}"
        dimTex="d \times d_q"
        tone="orange"
        inspect={{
          id: "q-down",
          title: "查询降维投影",
          shapeTex: `${fmtComma(s().dim)} \\to ${fmtComma(s().qRank)}`,
          detail: "先将隐藏状态映射到低秩查询空间，供各查询头共用。",
        }}
        onInspect={p.onInspect}
      />
      <FlowWire d="M 218 146 L 236 146" tone="orange" />
      <VectorBar
        x={240}
        y={135}
        w={58}
        segments={3}
        tone="orange"
        topTex={p.phase === "prefill" ? "C^Q" : "c_t^Q"}
        bottomTex={rows(s().qRank)}
        inspect={{
          id: "q-latent",
          title: "查询潜变量",
          shapeTex: rows(s().qRank),
          detail: "每个词元生成一个低秩向量，再投影到各查询头。",
        }}
        onInspect={p.onInspect}
      />
      <FlowWire d="M 300 146 L 318 146" tone="blue" />
      <WeightBox
        x={322}
        y={124}
        w={48}
        h={44}
        tex="W^{UQ}"
        dimTex="d_q \times d_k"
        tone="blue"
        stacked={2}
        stackLabel={`\\times ${s().qHeads}`}
        inspect={{
          id: "q-up",
          title: "查询头投影",
          shapeTex: `${fmtComma(s().qRank)} \\to ${s().qHeads} \\times ${s().headDim}`,
          detail: "各头从同一潜变量中投影出独立的查询向量。",
        }}
        onInspect={p.onInspect}
      />
      <FlowWire d="M 380 146 L 398 146" tone="blue" />
      <VectorBar
        x={402}
        y={135}
        w={92}
        segments={4}
        tailSegments={1}
        tailTone="orange"
        tone="blue"
        stacked={2}
        topTex={p.phase === "prefill" ? "Q" : shared() ? "q_t^{(l)}\\text{ (本层独立)}" : "q_t"}
        bottomTex={p.phase === "prefill" ? "N \\times H_q \\times d_k" : "H_q \\times d_k"}
        inspect={{
          id: "main-q",
          title: "本层查询",
          shapeTex: `${sequence()} \\times ${s().qHeads} \\times ${s().headDim}`,
          detail: `各头的查询包含 ${s().ropeDim} 维旋转位置分量，用于与可见键打分。`,
        }}
        onInspect={p.onInspect}
      />
      <WeightBox
        x={168}
        y={360}
        w={48}
        h={44}
        tex="W^{KV}"
        tone="teal"
        inspect={{
          id: "kv-weight",
          title: "共享 KV 投影",
          shapeTex: `${fmtComma(s().dim)} \\to ${s().kvRank}`,
          detail: "每个位置投影出一条由多个查询头共享的 KV 向量。",
        }}
        onInspect={p.onInspect}
      />
      <FlowWire d="M 218 382 L 240 382" tone="teal" />
      <VectorBar
        x={244}
        y={371}
        w={94}
        segments={5}
        tone="teal"
        topTex={p.phase === "prefill" ? "C=H W^{KV}" : "c_t = h_t W^{KV}"}
        bottomTex={rows(s().kvRank)}
        inspect={{
          id: "window-kv",
          title: "当前 KV 向量",
          shapeTex: rows(s().kvRank),
          detail: shared()
            ? `本层保留独立滑窗，长程缓存由 L${s().ownerLayer} 写入。`
            : "本地滑窗按位置保留 KV，长程分支按步长形成压缩槽。",
        }}
        onInspect={p.onInspect}
      />
    </>
  )
}

export const flowOriginY = 48

export function MainFlowDiagram(p: {
  controls: (c: CanvasControls) => void
  onViewport: (width: number) => void
  spec: ArchSpec
  phase: Phase
  stage: number
  fullscreen?: boolean
  onFullscreen: () => void
  toolbar: JSX.Element
  onDrill: (id: DrillId) => void
  onInspect: (info: NodeInspectInfo | null, pin?: boolean) => void
}) {
  const s = () => p.spec
  const st = () => p.stage
  const maxStage = () => Math.max(0, s().steps.length - 1)
  // Step-focused spotlighting: when walking step-by-step (stage < maxStage), dim completed earlier steps.
  const isDim = (stepIdx: number) => st() < maxStage() && st() !== stepIdx
  const isPrefill = () => p.phase === "prefill"

  return (
    <DiagramCanvas
      width={1220}
      originY={flowOriginY}
      controls={p.controls}
      onViewport={p.onViewport}
      height={
        s().arch === "csa" || s().arch === "csa2" ? 576 : isPrefill() && s().arch !== "rope" ? 510 : 550
      }
      label={`${s().title} 架构数据流图`}
      viewKey={`flow-${s().arch}`}
      padding={14}
      maxFit={p.fullscreen ? 2.4 : 1.35}
      docked
      toolbar={p.toolbar}
      onFullscreen={p.onFullscreen}
      fullscreen={p.fullscreen}
    >
      <FlowDefs />

      <Switch>
        {/* 1. STANDARD MHA */}
        <Match when={s().arch === "mha"}>
          <InputTokenNode spec={s()} phase={p.phase} labelTex="h_{t+1}" onInspect={p.onInspect} />

          <Reveal show={st() >= 0} dim={isDim(0)}>
            <FlowWire d="M 130 298 L 154 298 L 154 148 L 182 148" tone="blue" />
            <FlowWire d="M 130 298 L 182 298" tone="orange" />
            <FlowWire d="M 130 298 L 154 298 L 154 452 L 182 452" tone="teal" />

            <WeightBox
              x={186}
              y={126}
              tex="W^Q"
              dimTex="d \times d_k"
              tone="blue"
              stacked={2}
              stackLabel={`\\times ${s().qHeads}`}
              inspect={{
                id: "wq",
                title: "查询投影",
                shapeTex: `${fmtComma(s().dim)} \\to ${s().qHeads} \\times ${s().headDim}`,
                detail: `为全部 ${s().qHeads} 个注意力头生成独立查询向量。`,
              }}
              onInspect={p.onInspect}
            />
            <WeightBox
              x={186}
              y={276}
              tex="W^K"
              dimTex="d \times d_k"
              tone="orange"
              stacked={2}
              stackLabel={`\\times ${s().kvHeads}`}
              inspect={{
                id: "wk",
                title: "键投影",
                shapeTex: `${fmtComma(s().dim)} \\to ${s().kvHeads} \\times ${s().headDim}`,
                detail: "标准 MHA 中每个查询头都配有独立的 Key 投影与独立 Key Cache。",
              }}
              onInspect={p.onInspect}
            />
            <WeightBox
              x={186}
              y={430}
              tex="W^V"
              dimTex="d \times d_k"
              tone="teal"
              stacked={2}
              stackLabel={`\\times ${s().kvHeads}`}
              inspect={{
                id: "wv",
                title: "值投影",
                shapeTex: `${fmtComma(s().dim)} \\to ${s().kvHeads} \\times ${s().headDim}`,
                detail: "标准 MHA 中每个查询头同样配有独立的 Value 投影与独立 Value Cache。",
              }}
              onInspect={p.onInspect}
            />

            <FlowWire d="M 244 148 L 274 148" tone="blue" />
            <FlowWire d="M 244 298 L 274 298" tone="orange" />
            <FlowWire d="M 244 452 L 274 452" tone="teal" />

            <VectorBar
              x={278}
              y={137}
              w={128}
              tone="blue"
              stacked={isPrefill() ? 2 : 0}
              topTex={isPrefill() ? "Q = H W^Q" : "q_{t+1} = h_{t+1}W^Q"}
              bottomTex={isPrefill() ? `N \\times ${s().headDim}` : `1 \\times ${s().headDim}`}
              inspect={{
                id: "mha-q",
                title: "查询向量 Q（Query）",
                shapeTex: isPrefill()
                  ? `${s().qHeads} \\times N \\times ${s().headDim}`
                  : `${s().qHeads} \\times 1 \\times ${s().headDim}`,
                detail: `表达当前词元要检索的语义特征，与全部历史 Key 点积计算相关性。`,
              }}
              onInspect={p.onInspect}
            />
            <VectorBar
              x={278}
              y={287}
              w={128}
              tone="orange"
              stacked={isPrefill() ? 2 : 0}
              topTex={isPrefill() ? "K = H W^K" : "k_{t+1} = h_{t+1}W^K"}
              bottomTex={isPrefill() ? `N \\times ${s().headDim}` : `1 \\times ${s().headDim}`}
              inspect={{
                id: "mha-k",
                title: "键向量 K（Key）",
                shapeTex: isPrefill()
                  ? `${s().kvHeads} \\times N \\times ${s().headDim}`
                  : `${s().kvHeads} \\times 1 \\times ${s().headDim}`,
                detail: "写入 Key Cache 作为历史词元的索引标签，供后续查询点积匹配。",
              }}
              onInspect={p.onInspect}
            />
            <VectorBar
              x={278}
              y={441}
              w={128}
              tone="teal"
              stacked={isPrefill() ? 2 : 0}
              topTex={isPrefill() ? "V = H W^V" : "v_{t+1} = h_{t+1}W^V"}
              bottomTex={isPrefill() ? `N \\times ${s().headDim}` : `1 \\times ${s().headDim}`}
              inspect={{
                id: "mha-v",
                title: "值向量 V（Value）",
                shapeTex: isPrefill()
                  ? `${s().kvHeads} \\times N \\times ${s().headDim}`
                  : `${s().kvHeads} \\times 1 \\times ${s().headDim}`,
                detail: "写入 Value Cache 存储实际语义内容，最终按注意力权重加权汇聚。",
              }}
              onInspect={p.onInspect}
            />
          </Reveal>

          <Reveal show={st() >= 1} dim={isDim(1)}>
            <FlowWire
              d="M 410 298 L 456 298 L 456 260 L 494 260"
              tone="orange"
              label={isPrefill() ? "批量写入" : "追加写入"}
              labelX={456}
              labelY={248}
            />
            <FlowWire
              d="M 410 452 L 456 452 L 456 474 L 494 474"
              tone="teal"
              label={isPrefill() ? "批量写入" : "追加写入"}
              labelX={456}
              labelY={492}
            />

            <CacheStack
              x={498}
              y={92}
              w={266}
              h={204}
              title="KEY CACHE（键缓存）"
              tone="orange"
              stacked={2}
              badgeText={`${s().kvHeads} 头独立`}
              rows={CONTEXT_TOKENS.map((tok, i) => ({
                label: tok,
                highlighted: i === CONTEXT_TOKENS.length - 1,
              }))}
              footerTex={`(t + 1) \\times ${s().headDim}`}
              inspect={{
                id: "mha-kcache",
                title: "独立 Key 缓存",
                shape: `每词 ${fmtComma(s().kvHeads * s().headDim)} 维`,
                detail: "长上下文时显存与解码带宽开销最大，是后续 GQA / MLA / CSA 的主要优化靶点。",
              }}
              onInspect={p.onInspect}
            />

            <CacheStack
              x={498}
              y={316}
              w={266}
              h={204}
              title="VALUE CACHE（值缓存）"
              tone="teal"
              stacked={2}
              badgeText={`${s().kvHeads} 头独立`}
              rows={CONTEXT_TOKENS.map((tok, i) => ({
                label: tok,
                highlighted: i === CONTEXT_TOKENS.length - 1,
              }))}
              footerTex={`(t + 1) \\times ${s().headDim}`}
              inspect={{
                id: "mha-vcache",
                title: "独立 Value 缓存",
                shape: `每词 ${fmtComma(s().kvHeads * s().headDim)} 维`,
                detail: `与 Key Cache 合计每词需存 ${fmtComma(s().mhaKvPerToken)} 个标量。`,
              }}
              onInspect={p.onInspect}
            />
          </Reveal>

          <RightAttentionColumn
            spec={s()}
            phase={p.phase}
            showScores={st() >= 2}
            dimScores={isDim(2)}
            showOutput={st() >= 3}
            dimOutput={isDim(3)}
            scoreDimTex={isPrefill() ? "N \\times N" : "1 \\times (t + 1)"}
            scoreFormulaTex={
              isPrefill() ? "\\frac{QK^\\top}{\\sqrt{d_k}}" : "\\frac{q_{t+1} K^\\top}{\\sqrt{d_k}}"
            }
            qWireStartX={410}
            qWireY={148}
            kWireX={766}
            kWireY={150}
            vWireX={766}
            vWireY={352}
            onInspect={p.onInspect}
          />
        </Match>

        {/* 2. GQA */}
        <Match when={s().arch === "gqa"}>
          <InputTokenNode spec={s()} phase={p.phase} labelTex="h_{t+1}" onInspect={p.onInspect} />

          <Reveal show={st() >= 0} dim={isDim(0)}>
            <FlowWire d="M 130 298 L 154 298 L 154 148 L 182 148" tone="blue" />
            <FlowWire d="M 130 298 L 182 298" tone="orange" />
            <FlowWire d="M 130 298 L 154 298 L 154 452 L 182 452" tone="teal" />

            <WeightBox
              x={186}
              y={126}
              tex="W^Q"
              dimTex="d \times d_k"
              tone="blue"
              stacked={3}
              stackLabel={`\\times ${s().qHeads}`}
            />
            <WeightBox
              x={186}
              y={276}
              tex="W^K"
              dimTex="d \times d_k"
              tone="orange"
              stacked={1}
              stackLabel={`\\times ${s().kvHeads}`}
            />
            <WeightBox
              x={186}
              y={430}
              tex="W^V"
              dimTex="d \times d_k"
              tone="teal"
              stacked={1}
              stackLabel={`\\times ${s().kvHeads}`}
            />

            <FlowWire d="M 244 148 L 274 148" tone="blue" />
            <FlowWire d="M 244 298 L 274 298" tone="orange" />
            <FlowWire d="M 244 452 L 274 452" tone="teal" />

            <VectorBar
              x={278}
              y={137}
              w={124}
              tone="blue"
              stacked={2}
              topTex={isPrefill() ? "Q = H W^Q" : "q_{t+1} = h_{t+1}W^Q"}
              bottomTex={`${s().qHeads} \\times ${s().headDim}`}
            />
            <VectorBar
              x={278}
              y={287}
              w={124}
              tone="orange"
              topTex={isPrefill() ? "K = H W^K" : "k_{t+1} = h_{t+1}W^K"}
              bottomTex={`${s().kvHeads} \\times ${s().headDim}`}
            />
            <VectorBar
              x={278}
              y={441}
              w={124}
              tone="teal"
              topTex={isPrefill() ? "V = H W^V" : "v_{t+1} = h_{t+1}W^V"}
              bottomTex={`${s().kvHeads} \\times ${s().headDim}`}
            />
          </Reveal>

          <Reveal show={st() >= 1} dim={isDim(1)}>
            {/* Clean unbroken orthogonal wires directly into GROUPED KEY/VALUE CACHE (x=554)! */}
            <FlowWire d="M 406 298 L 518 298 L 518 254 L 552 254" tone="orange" />
            <FlowWire d="M 406 452 L 552 452" tone="teal" />

            <ModuleBox
              x={416}
              y={168}
              w={124}
              h={68}
              title={`GQA ${Math.max(1, Math.round(s().qHeads / s().kvHeads))}:1 分组共享`}
              subtitle={`${s().qHeads} Q 共享 ${s().kvHeads} KV`}
              tone="blue"
              drillLabel="展开头分组图"
              onClick={() => p.onDrill("grouping")}
              inspect={{
                id: "gqa-group",
                title: "GQA 分组映射",
                shape: `${s().qHeads} Q / ${s().kvHeads} KV`,
                detail: `点击可交互切换 MHA / GQA / MQA，观察连线合并与显存压缩比。`,
              }}
              onInspect={p.onInspect}
            />

            <CacheStack
              x={556}
              y={104}
              w={226}
              h={188}
              title="分组 KEY 缓存"
              tone="orange"
              badgeText={`仅 ${s().kvHeads} 组`}
              rows={CONTEXT_TOKENS.slice(0, 7).map((tok, i) => ({
                label: tok,
                highlighted: i === 6,
              }))}
              footerTex={`(t+1) \\times ${s().kvHeads} \\times ${s().headDim}`}
              inspect={{
                id: "gqa-kcache",
                title: "分组共享 Key 缓存",
                shape: `显存省 ${Math.round((1 - s().kvHeads / s().qHeads) * 100)}%`,
                detail: `每 ${Math.max(1, Math.round(s().qHeads / s().kvHeads))} 个 Q 头读取同一份物理 Key 缓存，直接等比降低解码显存带宽。`,
              }}
              onInspect={p.onInspect}
            />

            <CacheStack
              x={556}
              y={324}
              w={226}
              h={188}
              title="分组 VALUE 缓存"
              tone="teal"
              badgeText={`仅 ${s().kvHeads} 组`}
              rows={CONTEXT_TOKENS.slice(0, 7).map((tok, i) => ({
                label: tok,
                highlighted: i === 6,
              }))}
              footerTex={`(t+1) \\times ${s().kvHeads} \\times ${s().headDim}`}
              inspect={{
                id: "gqa-vcache",
                title: "分组共享 Value 缓存",
                shape: `显存省 ${Math.round((1 - s().kvHeads / s().qHeads) * 100)}%`,
                detail: "各 Q 头按各自注意力权重读取同一份共享 Value，产生不同输出向量。",
              }}
              onInspect={p.onInspect}
            />
          </Reveal>

          <RightAttentionColumn
            spec={s()}
            phase={p.phase}
            showScores={st() >= 2}
            dimScores={isDim(2)}
            showOutput={st() >= 3}
            dimOutput={isDim(3)}
            scoreDimTex={isPrefill() ? `H_q \\times N \\times N` : `H_q (${s().qHeads}) \\times (t + 1)`}
            scoreFormulaTex="\frac{q^{(h)} (K^{(g)})^\top}{\sqrt{d_k}}"
            qWireStartX={406}
            qWireY={148}
            kWireX={784}
            kWireY={150}
            vWireX={784}
            vWireY={352}
            onInspect={p.onInspect}
          />
        </Match>

        {/* 3. MLA */}
        <Match when={s().arch === "mla"}>
          <InputTokenNode spec={s()} phase={p.phase} onInspect={p.onInspect} />

          <Reveal show={st() >= 0} dim={isDim(0)}>
            <FlowWire d="M 130 298 L 146 298 L 146 150 L 166 150" tone="blue" />
            <FlowWire d="M 130 298 L 146 298 L 146 364 L 166 364" tone="teal" />

            <WeightBox x={170} y={128} w={50} h={44} tex="W^{DQ}" dimTex="d \times d_q" tone="blue" />
            <FlowWire d="M 222 150 L 240 150" tone="blue" />
            <VectorBar
              x={244}
              y={139}
              w={60}
              segments={4}
              tone="blue"
              topTex="c_t^Q"
              bottomTex={`1 \\times ${fmtComma(s().qRank)}`}
            />
            <FlowWire d="M 306 150 L 324 150" tone="blue" />
            <WeightBox
              x={328}
              y={128}
              w={50}
              h={44}
              tex="W^{UQ}"
              dimTex="d_q \times d_k"
              tone="blue"
              stacked={2}
              stackLabel={`\\times ${s().qHeads}`}
            />
            <FlowWire d="M 388 150 L 406 150" tone="blue" />
            <VectorBar
              x={410}
              y={139}
              w={84}
              segments={4}
              tailSegments={1}
              tailTone="orange"
              tone="blue"
              stacked={2}
              topTex={s().noPE ? "q_t = [q^C, q^S]" : "q_t = [q^C, q^R]"}
              bottomTex={`H_q \\times ${s().headDim}`}
            />

            <WeightBox x={170} y={342} w={56} h={44} tex="W^{DKV}" dimTex="d \times d_c" tone="teal" />
            <FlowWire d="M 228 364 L 254 364" tone="teal" />
            <VectorBar
              x={258}
              y={353}
              w={124}
              segments={5}
              tailSegments={1}
              tailTone="orange"
              tone="teal"
              topTex={s().noPE ? "c_t^{KV}, k_t^S" : "c_t^{KV}, k_t^R"}
              bottomTex={`1 \\times (${s().kvRank} + ${s().keyWidth})`}
            />
          </Reveal>

          <Reveal show={st() >= 1} dim={isDim(1)}>
            <FlowWire d="M 386 364 L 444 364 L 444 322 L 474 322" tone="teal" />

            <CacheStack
              x={478}
              y={204}
              w={230}
              h={226}
              title="共享低秩 KV 缓存"
              tone="teal"
              tailSegments={1}
              tailTone="orange"
              badgeText="合并 K 与 V"
              rows={CONTEXT_TOKENS.slice(0, 6).map((tok, i) => ({
                label: tok,
                highlighted: i === 5,
              }))}
              footerTex={`T \\times (${s().kvRank} + ${s().keyWidth})`}
              footerNote="单条低秩潜变量替代全部头 K / V"
              inspect={{
                id: "mla-cache",
                title: "MLA 共享低秩潜变量缓存",
                shape: `每词 ${s().kvRank} + ${s().keyWidth} 维`,
                detail: s().noPE
                  ? `尾部 ${s().keyWidth} 维为共享键（NoPE），Q 和 K 均不做旋转。`
                  : `彻底合并 Key/Value 缓存，${s().kvSavingText}。尾部 ${s().keyWidth} 维为解耦 RoPE 位置键。`,
              }}
              onInspect={p.onInspect}
            />
          </Reveal>

          {/* Clean non-overlapping lane for Weight Absorption / Expand (wire enters LEFT side, zero cross over label!) */}
          <Reveal show={st() >= 2} dim={isDim(2)}>
            <FlowWire d="M 710 264 L 718 264 L 718 150 L 728 150" tone="orange" />
            <ModuleBox
              x={728}
              y={114}
              w={120}
              h={74}
              title={isPrefill() ? "并行上投影展开" : "解码矩阵吸收"}
              subtitleTex={isPrefill() ? "K^C = C U^K" : "q_{\\mathrm{abs}} = q^C (U^K)^\\top"}
              tone="orange"
              drillLabel="展开吸收等价性"
              onClick={() => p.onDrill("absorb")}
              inspect={{
                id: "mla-absorb",
                title: isPrefill() ? "Prefill 显式展开路径" : "Decode 矩阵吸收路径",
                shape: "数值误差 < 1e-6",
                detail: isPrefill()
                  ? "Prefill 计算密集时显式展开 K/V 以利用高矩阵算力；切至 Decode 可看矩阵吸收。"
                  : "Decode 时将上投影矩阵吸收到查询侧，全程直读紧凑缓存 C 而无需展开多头 K。",
              }}
              onInspect={p.onInspect}
            />
            <FlowWire d="M 710 352 L 880 352" tone="teal" arrow={false} />
            <SvgMath
              x={800}
              y={338}
              w={150}
              tex="\text{潜空间直读 }C\text{，后乘 }U^V"
              color="var(--color-soft)"
              size={10.5}
            />
          </Reveal>

          <RightAttentionColumn
            spec={s()}
            phase={p.phase}
            showScores={st() >= 3}
            dimScores={isDim(3)}
            showOutput={st() >= 4}
            dimOutput={isDim(4)}
            scoreDimTex={isPrefill() ? `H_q \\times N \\times N` : `H_q (${s().qHeads}) \\times T`}
            scoreFormulaTex={
              s().noPE
                ? "\\frac{q^C(K^C)^\\top + S^S}{\\sqrt{d_k}}"
                : isPrefill()
                  ? "\\frac{q^C(K^C)^\\top + S^R}{\\sqrt{d_k}}"
                  : "\\frac{q_{\\mathrm{abs}} C^\\top + S^R}{\\sqrt{d_k}}"
            }
            qWireStartX={500}
            qWireY={150}
            kWireX={848}
            kWireY={150}
            vWireX={878}
            vWireY={352}
            onInspect={p.onInspect}
          />
        </Match>

        {/* 4. CSA */}
        <Match when={s().arch === "csa"}>
          <InputTokenNode spec={s()} phase={p.phase} onInspect={p.onInspect} />

          <Reveal show={st() >= 0} dim={isDim(0)}>
            <CompressionProjections spec={s()} phase={p.phase} onInspect={p.onInspect} />
          </Reveal>

          <Show when={st() === 0}>
            <FlowWire d="M 342 382 L 420 382 L 420 264 L 494 264" tone="teal" />
            <CacheStack
              x={498}
              y={170}
              w={230}
              h={192}
              title="未压缩共享 KV 缓存"
              tone="teal"
              rows={CONTEXT_TOKENS.slice(0, 6).map((tok) => ({ label: tok }))}
              footerTex="T \times d_k\;\text{（随序列线性增长）}"
            />
          </Show>

          <Reveal show={st() >= 1} dim={isDim(1)}>
            <FlowWire d="M 342 382 L 364 382 L 364 242 L 380 242" tone="teal" />

            {/* Generous width w=128 so Chinese title fits with wide padding! */}
            <ModuleBox
              x={384}
              y={206}
              w={128}
              h={72}
              title={s().hca ? "分层压缩器" : "序列重叠压缩器"}
              subtitle={`${s().ratio} 倍步长门控压缩`}
              tone="teal"
              drillLabel="展开重叠压缩"
              onClick={s().hca ? undefined : () => p.onDrill("compressor")}
              inspect={{
                id: "csa-compressor",
                title: s().hca ? "分层压缩器" : "序列重叠压缩器",
                shape: `每 ${s().ratio} 词压为 1 条长程槽`,
                detail: s().hca
                  ? "完整分组形成长程槽，全部已完成槽参与注意力。"
                  : "点击展开查看 8 词重叠窗口（步长 4）与逐通道门控 Softmax 池化原理。",
              }}
              onInspect={p.onInspect}
            />

            <FlowWire d="M 514 242 L 534 242" tone="teal" />

            <CacheStack
              x={538}
              y={162}
              w={204}
              h={152}
              title="压缩长程 KV 缓存"
              tone="teal"
              tailSegments={2}
              tailTone="orange"
              rows={[
                { labelTex: "c_1^{\\mathrm{Comp}}", dim: !s().hca && st() >= 2 },
                { labelTex: "c_2^{\\mathrm{Comp}}", highlighted: !s().hca && st() >= 2 },
                { labelTex: "c_3^{\\mathrm{Comp}}", dim: !s().hca && st() >= 2 },
              ]}
              footerTex={`N_c \\times (${s().contentDim} + ${s().ropeDim})`}
              inspect={{
                id: "csa-comp-cache",
                title: "压缩长程 KV 缓存",
                shapeTex: String.raw`N_c=\lfloor T/${s().ratio}\rfloor`,
                detail: `每条长程槽包含 ${s().contentDim} 维内容 + ${s().ropeDim} 维旋转位置分量，K/V 共享同一存储。`,
              }}
              onInspect={p.onInspect}
            />
          </Reveal>

          <Reveal show={st() >= 2} dim={isDim(2)}>
            <FlowWire d="M 744 238 L 762 238" tone="orange" />
            <ModuleBox
              x={764}
              y={200}
              w={108}
              h={78}
              title={s().hca ? "全部已完成槽" : `稀疏 Top-${s().topK}`}
              subtitle={s().hca ? "无需索引器" : "轻量索引器筛选"}
              tone="orange"
              drillLabel="展开索引打分"
              onClick={s().hca ? undefined : () => p.onDrill("indexer")}
              inspect={
                s().hca
                  ? {
                      id: "hca-completed",
                      title: "全部已完成槽",
                      shapeTex: String.raw`N_c=\lfloor (t+1)/${s().ratio}\rfloor`,
                      detail: "每个完成压缩的长程槽都参与本层注意力，无需执行 Top-K 筛选。",
                    }
                  : {
                      id: "csa-indexer",
                      title: "Lightning Indexer 稀疏选择",
                      shape: `${s().indexHeads} 索引头 · 选 Top-${s().topK}`,
                      detail: "独立低维 ReLU 索引器快速打分，主注意力只读取最相关的 Top-K 长程槽。",
                    }
              }
              onInspect={p.onInspect}
            />
          </Reveal>

          <Reveal show={st() >= 3} dim={isDim(3)}>
            <FlowWire d="M 342 382 L 376 382 L 376 426 L 398 426" tone="blue" />
            <ModuleBox
              x={402}
              y={402}
              w={106}
              h={46}
              title="近距滑窗"
              subtitle={`最近 ${s().window} 词无损`}
              tone="blue"
            />
            <FlowWire d="M 510 426 L 534 426" tone="blue" />

            <CacheStack
              x={538}
              y={352}
              w={204}
              h={150}
              title="近距滑窗 KV 缓存"
              tone="blue"
              tailSegments={2}
              tailTone="orange"
              rows={[
                { labelTex: "c_{t-2}^{\\mathrm{Win}}" },
                { labelTex: "c_{t-1}^{\\mathrm{Win}}" },
                { labelTex: "c_{t}^{\\mathrm{Win}}" },
              ]}
              footerTex={`W \\times (${s().contentDim} + ${s().ropeDim})\\;(W=${s().window})`}
              inspect={{
                id: "csa-win-cache",
                title: "定长近距滑窗缓存",
                shape: `固定 ${s().window} 槽位`,
                detail: "保障局部语法与最近上下文完全无损，采用定长环形槽位循环覆写。",
              }}
              onInspect={p.onInspect}
            />

            <FlowWire d="M 818 280 L 818 320" tone="orange" />
            <FlowWire d="M 744 426 L 818 426 L 818 372" tone="blue" />

            <ModuleBox
              x={766}
              y={322}
              w={104}
              h={46}
              title="拼接 KV"
              subtitleTex={s().hca ? `(N_c+W) \\times d_k` : `(K+W) \\times d_k`}
              tone="slate"
            />

            <FlowWire d="M 870 336 L 884 336 L 884 150 L 896 150" tone="orange" arrow={false} />
          </Reveal>

          <RightAttentionColumn
            spec={s()}
            phase={p.phase}
            showScores={st() >= 4}
            dimScores={isDim(4)}
            showOutput={st() >= 5}
            dimOutput={isDim(5)}
            scoreDimTex={s().hca ? `H_q \\times (N_c+W)` : `H_q \\times ${s().topK + s().window}`}
            scoreFormulaTex={String.raw`\frac{Q_t (K^{\mathrm{${s().hca ? "HCA" : "CSA"}}})^\top}{\sqrt{d_k}}`}
            qWireStartX={502}
            qWireY={146}
            kWireX={884}
            kWireY={150}
            vWireX={872}
            vWireY={352}
            lowRankWo
            inverseRope
            onInspect={p.onInspect}
          />

          <Reveal show={st() >= 5}>
            <SvgMath
              x={610}
              y={606}
              w={980}
              tex={`W^O:\\; ${s().woDenseM.toFixed(1)}\\mathrm{M} \\;\\longrightarrow\\; W^O_a \\cdot W^O_b:\\; ${s().woFactorizedM.toFixed(1)}\\mathrm{M}\\quad (-${s().woSavingPct}\\%\\text{ 参数})`}
              color="var(--color-body)"
              size={12.5}
            />
          </Reveal>
        </Match>

        {/* 5. CSA2 */}
        <Match when={s().arch === "csa2"}>
          <InputTokenNode spec={s()} phase={p.phase} onInspect={p.onInspect} />

          <Reveal show={st() >= 0} dim={isDim(0)}>
            <CompressionProjections spec={s()} phase={p.phase} onInspect={p.onInspect} />

            <FlowWire
              d="M 342 382 L 368 382 L 368 242 L 494 242"
              tone="teal"
              dashed
              label={`L${s().ownerLayer} 写入 · 下游共享`}
              labelX={430}
              labelY={228}
            />

            <CacheStack
              x={498}
              y={162}
              w={230}
              h={154}
              title={`跨层共享长程池 (L${s().ownerLayer})`}
              tone="teal"
              tailSegments={2}
              tailTone="orange"
              badgeText="槽位示意"
              rows={[
                { labelTex: "B_0\\;[\\#0..1]", dim: st() >= 1 },
                { labelTex: "B_1\\;[\\#2..3]", highlighted: st() >= 1 },
                { labelTex: "B_2\\;[\\#4..5]", highlighted: st() >= 1 },
              ]}
              footerTex={`N_c \\times (${s().contentDim} + ${s().ropeDim})`}
              inspect={{
                id: "csa2-shared-kv",
                title: `L${s().ownerLayer} 全局共享长程 KV 池`,
                shape: "写入 1 份 · 多层只读共享",
                detail: `每 ${s().ratio} 个位置形成一个长程槽，同组下游层从源层读取。`,
              }}
              onInspect={p.onInspect}
            />
          </Reveal>

          <Reveal show={st() >= 1} dim={isDim(1) && isDim(2)}>
            <FlowWire d="M 730 238 L 752 238" tone="orange" />
            <ModuleBox
              x={756}
              y={192}
              w={120}
              h={84}
              title={
                s().reindexLayer === null
                  ? `共享 Top-${s().topK}`
                  : st() >= 2
                    ? `重筛 Top-${s().topK}`
                    : "块级候选池"
              }
              subtitle={
                st() >= 2 || s().reindexLayer === null
                  ? s().badges[0].text
                  : `块最大分 (${fmtComma(s().candidatePoolSize)})`
              }
              tone="orange"
              drillLabel="展开跨层共享"
              onClick={() => p.onDrill("crosslayer")}
              inspect={{
                id: "csa2-hierarchy",
                title: "CSA2 跨层共享",
                shape: s().badges[1].text,
                detail: s().subtitle,
              }}
              onInspect={p.onInspect}
            />
          </Reveal>

          <Reveal show={st() >= 3} dim={isDim(3)}>
            <FlowWire d="M 342 382 L 378 382 L 378 426 L 398 426" tone="blue" />
            <ModuleBox
              x={402}
              y={402}
              w={86}
              h={46}
              title="本层滑窗"
              subtitle={`W = ${s().window}`}
              tone="blue"
            />
            <FlowWire d="M 490 426 L 494 426" tone="blue" />

            <CacheStack
              x={498}
              y={352}
              w={230}
              h={150}
              title="每层私有近距滑窗"
              tone="blue"
              tailSegments={2}
              tailTone="orange"
              rows={[
                { labelTex: "c_{t-2}^{\\mathrm{Win}}" },
                { labelTex: "c_{t-1}^{\\mathrm{Win}}" },
                { labelTex: "c_{t}^{\\mathrm{Win}}" },
              ]}
              footerTex={`W \\times (${s().contentDim} + ${s().ropeDim})\\;+\\;b_{\\mathrm{sink}}`}
              inspect={{
                id: "csa2-win",
                title: "每层私有滑窗与 Sink",
                shape: `W = ${s().window}`,
                detail: "Prefill 阶段解码段可采用 SWA Bounded Replay 仅重放末尾窗口，兼顾速度与局部精度。",
              }}
              onInspect={p.onInspect}
            />

            <FlowWire d="M 816 278 L 816 320" tone="orange" />
            <FlowWire d="M 730 426 L 816 426 L 816 372" tone="blue" />

            <ModuleBox
              x={764}
              y={322}
              w={104}
              h={46}
              title="拼接 KV"
              subtitleTex={`(${s().topK}+${s().window}) \\times d_k`}
              tone="slate"
            />
            <FlowWire d="M 868 336 L 884 336 L 884 150 L 896 150" tone="orange" arrow={false} />
          </Reveal>

          <RightAttentionColumn
            spec={s()}
            phase={p.phase}
            showScores={st() >= 4}
            dimScores={isDim(4)}
            showOutput={st() >= 5}
            dimOutput={isDim(5)}
            scoreDimTex={`H_q \\times ${s().topK + s().window}`}
            scoreFormulaTex="\frac{Q_t^{(l)} (K^{\mathrm{CSA2}})^\top}{\sqrt{d_k}}"
            qWireStartX={502}
            qWireY={146}
            kWireX={884}
            kWireY={150}
            vWireX={870}
            vWireY={352}
            lowRankWo
            inverseRope
            onInspect={p.onInspect}
          />

          <Reveal show={st() >= 5}>
            <SvgMath
              x={610}
              y={606}
              w={1040}
              tex={`\\text{全局 KV：} L_{${s().ownerLayer}}\\text{ 写入，同组复用 } \\quad\\cdot\\quad W^O_a \\cdot W^O_b:\\; ${s().woDenseM.toFixed(1)}\\mathrm{M} \\to ${s().woFactorizedM.toFixed(1)}\\mathrm{M}\\;(-${s().woSavingPct}\\%)`}
              color="var(--color-body)"
              size={12}
            />
          </Reveal>
        </Match>

        {/* 6..10: RoPE, SWA, DSA, MSA/QSA, GDN/KDA */}
        <Match when={true}>
          <ExtendedFlowContent
            spec={s()}
            phase={p.phase}
            stage={st()}
            onDrill={p.onDrill}
            onInspect={p.onInspect}
          />
        </Match>
      </Switch>
    </DiagramCanvas>
  )
}
