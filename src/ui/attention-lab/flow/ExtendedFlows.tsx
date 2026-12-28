import { For, Match, Show, Switch } from "solid-js"
import type { Phase } from "../../../domain/model"
import {
  CacheStack,
  Inspectable,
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
  tonePale,
  toneStroke,
  toneWash,
} from "./FlowPrimitives"
import { fmtComma, type ArchSpec, type DrillId, type NodeInspectInfo } from "./spec"

const SWA_SLOTS = ["槽 0 · 覆写", "槽 1 · 历史", "槽 2 · 历史", "槽 3 · 最新"]
const DSA_TOKENS = ["<BOS>", "深度", "求索", "模型", "百万", "推理"]

/** Compact Right Attention Column shared by SWA, DSA, MSA/QSA */
function CompactRightAttention(p: {
  spec: ArchSpec
  phase: Phase
  showScores: boolean
  showOutput: boolean
  scoreDimTex: string
  scoreFormulaTex: string
  qWireStartX: number
  qWireY: number
  kWireX: number
  kWireY: number
  vWireX: number
  vWireY: number
  sinkIntoSoftmax?: boolean
  onInspect: (info: NodeInspectInfo | null, pin?: boolean) => void
}) {
  const isPrefill = () => p.phase === "prefill"
  const s = () => p.spec
  const scoreX = 1004
  const scoreW = 148
  const mulValCx = 1078
  const mulValCy = 352

  return (
    <>
      <Reveal show={p.showScores}>
        <FlowWire
          d={`M ${p.qWireStartX} ${p.qWireY} L ${p.qWireStartX + 18} ${p.qWireY} L ${p.qWireStartX + 18} 82 L 914 82 L 914 132`}
          tone="blue"
        />
        <FlowWire d={`M ${p.kWireX} ${p.kWireY} L 896 150`} tone="orange" />

        <OpCircle cx={914} cy={150} tex="\otimes" tone="orange" />
        <SvgMath
          x={914}
          y={184}
          w={104}
          h={34}
          tex={p.scoreFormulaTex}
          color="var(--color-body)"
          size={10.5}
        />

        <FlowWire d={`M 932 150 L ${scoreX - 4} 150`} tone="slate" />

        <text
          x={scoreX + scoreW / 2}
          y={104}
          text-anchor="middle"
          fill="var(--color-ink)"
          style={svgTextStyle(12.5, 700)}
        >
          {isPrefill() ? "因果注意力分数" : "注意力分数"}
        </text>
        <SvgMath
          x={scoreX + scoreW / 2}
          y={120}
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
            id: "ext-scores",
            title: isPrefill() ? "因果注意力分数" : "单步注意力分数",
            shapeTex: p.scoreDimTex,
            detail: "只对当前机制允许读取的词元/槽位集合进行缩放点积打分。",
          }}
          onInspect={p.onInspect}
        />

        <FlowWire d={`M ${mulValCx} 163 L ${mulValCx} 188`} tone="slate" />
        <ModuleBox x={scoreX + 20} y={190} w={scoreW - 40} h={28} title="SOFTMAX" tone="slate" />
        <Show when={p.sinkIntoSoftmax}>
          <FlowWire d="M 914 204 L 1022 204" tone="orange" dashed />
        </Show>
        <FlowWire d={`M ${mulValCx} 220 L ${mulValCx} 248`} tone="slate" />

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
          values={sampleWeights(!!p.sinkIntoSoftmax)}
          tone="blue"
          stacked={isPrefill() ? 3 : 2}
          inspect={{
            id: "ext-weights",
            title: "归一化注意力权重",
            shape: p.sinkIntoSoftmax ? "含 Sink 后总和为 1" : "每行和为 1",
            detail: p.sinkIntoSoftmax
              ? "窗口词元与可学习 Sink 共享同一分母，Sink 吸收多余概率但不贡献 Value。"
              : "经 Softmax 转为概率分布，对选中 Value 条目加权聚合。",
          }}
          onInspect={p.onInspect}
        />
      </Reveal>

      <Reveal show={p.showOutput}>
        <FlowWire d={`M ${mulValCx} 274 L ${mulValCx} ${mulValCy - 17}`} tone="blue" />
        <FlowWire d={`M ${p.vWireX} ${p.vWireY} L ${mulValCx - 17} ${mulValCy}`} tone="teal" />

        <OpCircle cx={mulValCx} cy={mulValCy} tex="\otimes" tone="teal" />
        <FlowWire d={`M ${mulValCx} ${mulValCy + 17} L ${mulValCx} 382`} tone="slate" />

        <VectorBar x={scoreX + 18} y={384} w={scoreW - 36} h={17} segments={5} tone="teal" stacked={2} />
        <SvgMath
          x={scoreX + 10}
          y={393}
          w={74}
          align="right"
          tex="o_{t,i}"
          color="var(--color-soft)"
          size={11}
        />

        <VectorBar x={scoreX + 10} y={408} w={scoreW - 20} h={17} segments={6} tone="blue" />
        <text
          x={scoreX + scoreW - 4}
          y={420}
          text-anchor="start"
          fill="var(--color-soft)"
          style={svgTextStyle(10.5, 600)}
        >
          拼接
        </text>
        <FlowWire d={`M ${mulValCx} 427 L ${mulValCx} 441`} tone="slate" />
        <WeightBox x={mulValCx - 42} y={443} w={84} h={34} tex="W^O" tone="blue" />
        <FlowWire d={`M ${mulValCx} 479 L ${mulValCx} 494`} tone="slate" />
        <VectorBar
          x={scoreX + 10}
          y={496}
          w={scoreW - 20}
          h={22}
          segments={6}
          tone="slate"
          stacked={isPrefill() ? 2 : 0}
          bottomTex={isPrefill() ? `N \\times ${fmtComma(s().dim)}` : `1 \\times ${fmtComma(s().dim)}`}
        />
        <SvgMath
          x={scoreX + 2}
          y={507}
          w={110}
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

function InputNode(p: {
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
      <VectorBar
        x={28}
        y={287}
        w={100}
        h={22}
        segments={6}
        tone="slate"
        stacked={isPrefill() ? 2 : 0}
        topTex={isPrefill() ? "H_{1:N}" : (p.labelTex ?? "h_t")}
        bottomTex={isPrefill() ? `N \\times ${fmtComma(p.spec.dim)}` : `1 \\times ${fmtComma(p.spec.dim)}`}
        inspect={{
          id: "ext-input",
          title: isPrefill() ? "输入序列隐状态" : "当前词元隐状态",
          shapeTex: isPrefill() ? `N \\times ${fmtComma(p.spec.dim)}` : `1 \\times ${fmtComma(p.spec.dim)}`,
          detail: isPrefill()
            ? "Prefill 阶段将整段输入词元并行送入注意力层。"
            : "Decode 阶段仅输入最新生成词元的单行隐状态。",
        }}
        onInspect={p.onInspect}
      />
    </g>
  )
}

export function ExtendedFlowContent(p: {
  spec: ArchSpec
  phase: Phase
  stage: number
  onDrill: (id: DrillId) => void
  onInspect: (info: NodeInspectInfo | null, pin?: boolean) => void
}) {
  const s = () => p.spec
  const st = () => p.stage
  const isPrefill = () => p.phase === "prefill"

  return (
    <Switch>
      {/* 6. RoPE */}
      <Match when={s().arch === "rope"}>
        <g>
          <text x={78} y={208} text-anchor="middle" fill="var(--color-ink)" style={svgTextStyle(12.5, 700)}>
            词元隐状态
          </text>
          <VectorBar
            x={28}
            y={242}
            w={100}
            h={22}
            segments={6}
            tone="slate"
            topTex="h_m,\; h_n"
            bottomTex={`1 \\times ${fmtComma(s().dim)}`}
            inspect={{
              id: "rope-in",
              title: "位置 m 与 n 的隐状态",
              shapeTex: `1 \\times ${fmtComma(s().dim)}`,
              detail: "词元内容本身尚未携带位置信息，将通过 Q / K 的正交旋转注入相对位置。",
            }}
            onInspect={p.onInspect}
          />
        </g>

        <Reveal show={st() >= 0}>
          <FlowWire d="M 130 253 L 154 253 L 154 140 L 182 140" tone="blue" />
          <FlowWire d="M 130 253 L 182 253" tone="orange" />
          <FlowWire d="M 130 253 L 154 253 L 154 364 L 182 364" tone="teal" />

          <WeightBox x={186} y={118} tex="W^Q" dimTex="d \times d_k" tone="blue" />
          <WeightBox x={186} y={231} tex="W^K" dimTex="d \times d_k" tone="orange" />
          <WeightBox x={186} y={342} tex="W^V" dimTex="d \times d_k" tone="teal" />

          <FlowWire d="M 244 140 L 270 140" tone="blue" />
          <FlowWire d="M 244 253 L 270 253" tone="orange" />
          <FlowWire d="M 244 364 L 270 364" tone="teal" />

          <VectorBar
            x={274}
            y={129}
            w={104}
            tone="blue"
            topTex="q_m = h_m W^Q"
            bottomTex={`1 \\times ${s().headDim}`}
            inspect={{
              id: "rope-q",
              title: "未旋转查询向量",
              shapeTex: `1 \\times ${s().headDim}`,
              detail: "纯语义内容向量，将按位置 m 做多频二维平面旋转。",
            }}
            onInspect={p.onInspect}
          />
          <VectorBar
            x={274}
            y={242}
            w={104}
            tone="orange"
            topTex="k_n = h_n W^K"
            bottomTex={`1 \\times ${s().headDim}`}
            inspect={{
              id: "rope-k",
              title: "未旋转键向量",
              shapeTex: `1 \\times ${s().headDim}`,
              detail: "纯语义内容向量，将按位置 n 做多频二维平面旋转。",
            }}
            onInspect={p.onInspect}
          />
          <VectorBar
            x={274}
            y={353}
            w={104}
            tone="teal"
            topTex="v_n = h_n W^V"
            bottomTex={`1 \\times ${s().headDim}`}
            inspect={{
              id: "rope-v",
              title: "值向量（不施加 RoPE）",
              shapeTex: `1 \\times ${s().headDim}`,
              detail: "标准 Attention 中 Value 不参与旋转，直接保持原始语义坐标系参与加权聚合。",
            }}
            onInspect={p.onInspect}
          />
        </Reveal>

        <Reveal show={st() >= 1}>
          <FlowWire d="M 382 140 L 424 140" tone="blue" />
          <FlowWire d="M 382 253 L 424 253" tone="orange" />

          <ModuleBox
            x={428}
            y={110}
            w={150}
            h={60}
            titleTex="\text{旋转 } R(m\theta)"
            subtitle="成对维度按位置 m 旋转"
            tone="blue"
            inspect={{
              id: "rope-rm",
              title: "查询侧多频旋转矩阵",
              shapeTex: "R(m\\theta_i),\\; i = 0..d/2-1",
              detail: "高频维度感知局部近距词序，低频维度捕捉长程相对位移。",
            }}
            onInspect={p.onInspect}
          />
          <ModuleBox
            x={428}
            y={223}
            w={150}
            h={60}
            titleTex="\text{旋转 } R(n\theta)"
            subtitle="成对维度按位置 n 旋转"
            tone="orange"
            inspect={{
              id: "rope-rn",
              title: "键侧多频旋转矩阵",
              shapeTex: "R(n\\theta_i),\\; i = 0..d/2-1",
              detail: "与查询侧共用同一套几何频率序列，为点积相消创造正交条件。",
            }}
            onInspect={p.onInspect}
          />

          <FlowWire d="M 582 140 L 614 140" tone="blue" />
          <FlowWire d="M 582 253 L 614 253" tone="orange" />

          <VectorBar x={618} y={129} w={96} tone="blue" topTex="q'_m = R_m q_m" />
          <VectorBar x={618} y={242} w={96} tone="orange" topTex="k'_n = R_n k_n" />

          <FlowWire
            d="M 382 364 L 1064 364"
            tone="teal"
            label="Value 不旋转，直通加权聚合"
            labelX={640}
            labelY={352}
          />
        </Reveal>

        <Reveal show={st() >= 2}>
          <FlowWire d="M 718 140 L 758 140 L 758 176" tone="blue" />
          <FlowWire d="M 718 253 L 758 253 L 758 214" tone="orange" />

          <OpCircle cx={758} cy={195} tex="\otimes" tone="orange" />
          <FlowWire d="M 776 195 L 804 195" tone="slate" />

          <ModuleBox
            x={808}
            y={150}
            w={196}
            h={90}
            title="绝对位置自动相消"
            subtitleTex="(R_m q)^\top (R_n k) = q^\top R_{n-m} k"
            tone="blue"
            drillLabel="展开旋转几何验证"
            onClick={() => p.onDrill("rope-geom")}
            inspect={{
              id: "rope-rel",
              title: "相对位移不变性",
              shapeTex: "R_m^\\top R_n = R_{(n-m)\\theta}",
              detail: "点击展开二维旋转几何验证：同时平移 m、n 时夹角与点积严格不变。",
            }}
            onInspect={p.onInspect}
          />

          <FlowWire d="M 1008 195 L 1084 195 L 1084 246" tone="blue" />
          <ModuleBox x={1034} y={248} w={100} h={30} title="SOFTMAX" tone="slate" />
          <FlowWire d="M 1084 280 L 1084 344" tone="blue" />
          <OpCircle cx={1084} cy={364} tex="\otimes" tone="teal" />
          <FlowWire d="M 1102 364 L 1126 364" tone="slate" />
          <VectorBar x={1130} y={353} w={62} segments={4} tone="slate" topTex="o_m" />
        </Reveal>

        <Reveal show={st() >= 3}>
          <g>
            <rect
              x={44}
              y={434}
              width={544}
              height={138}
              rx={12}
              fill="var(--color-paper)"
              stroke={tonePale("blue")}
              stroke-width="1.4"
            />
            <rect
              x={45}
              y={435}
              width={542}
              height={136}
              rx={11}
              fill={toneWash("blue")}
              fill-opacity="0.32"
            />
            <text x={66} y={462} fill={toneStroke("blue")} style={svgTextStyle(12.5, 700)}>
              架构演进 1 · MLA 解耦 RoPE（Decoupled RoPE）
            </text>
            <SvgMath
              x={316}
              y={496}
              w={510}
              tex="q_t = [q_t^C,\; R_m q_t^R],\quad k_j = [c_j U^K,\; R_j k_j^R]"
              color="var(--color-ink)"
              size={12.5}
            />
            <text x={66} y={534} fill="var(--color-body)" style={svgTextStyle(11.5, 500)}>
              若把位置旋转夹在内容矩阵之间会破坏结合律；拆出独立 64 维位置支路后，
            </text>
            <text x={66} y={554} fill="var(--color-soft)" style={svgTextStyle(11.5, 500)}>
              内容通道解码时可将上投影直接吸收到查询侧，全程直读紧凑潜变量。
            </text>
          </g>

          <g>
            <rect
              x={632}
              y={434}
              width={544}
              height={138}
              rx={12}
              fill="var(--color-paper)"
              stroke={tonePale("orange")}
              stroke-width="1.4"
            />
            <rect
              x={633}
              y={435}
              width={542}
              height={136}
              rx={11}
              fill={toneWash("orange")}
              fill-opacity="0.32"
            />
            <text x={654} y={462} fill={toneStroke("orange")} style={svgTextStyle(12.5, 700)}>
              架构演进 2 · DeepSeek-V4 输出逆旋转（Inverse RoPE）
            </text>
            <SvgMath
              x={904}
              y={496}
              w={510}
              tex="o_t = R_t^{-1}\!\left(\sum_j p_{t,j}\, R_j c_j\right) = \sum_j p_{t,j}\, R_{j-t} c_j"
              color="var(--color-ink)"
              size={12.5}
            />
            <text x={654} y={534} fill="var(--color-body)" style={svgTextStyle(11.5, 500)}>
              CSA / CSA2 中同一份旋转槽既当 Key 又当 Value，聚合结果仍带历史旋转角；
            </text>
            <text x={654} y={554} fill="var(--color-soft)" style={svgTextStyle(11.5, 500)}>
              在输出投影前乘查询位置的逆旋转矩阵，将其对齐回当前查询坐标系。
            </text>
          </g>
        </Reveal>
      </Match>

      {/* 7. SWA */}
      <Match when={s().arch === "swa"}>
        <InputNode spec={s()} phase={p.phase} labelTex="h_{t+1}" onInspect={p.onInspect} />

        <Reveal show={st() >= 0}>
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
            w={116}
            tone="blue"
            stacked={2}
            topTex="Q"
            bottomTex={`${s().qHeads} \\times ${s().headDim}`}
          />
          <VectorBar
            x={278}
            y={287}
            w={116}
            tone="orange"
            topTex="K"
            bottomTex={`${s().kvHeads} \\times ${s().headDim}`}
          />
          <VectorBar
            x={278}
            y={441}
            w={116}
            tone="teal"
            topTex="V"
            bottomTex={`${s().kvHeads} \\times ${s().headDim}`}
          />
        </Reveal>

        <Reveal show={st() >= 1}>
          <FlowWire d="M 398 298 L 516 298 L 516 246 L 548 246" tone="orange" />
          <FlowWire d="M 398 452 L 548 452" tone="teal" />

          <ModuleBox
            x={408}
            y={170}
            w={128}
            h={70}
            title="定长环形覆写"
            subtitle={`槽位 = t mod ${s().window}`}
            tone="teal"
            drillLabel="展开环形覆写"
            onClick={() => p.onDrill("swa-ring")}
            inspect={{
              id: "swa-ring-box",
              title: "Ring Buffer 循环覆写",
              shape: `固定 ${s().window} 槽位`,
              detail: "超出窗口 W 的最旧词元直接被新词元原地覆盖，显存上限恒定不变。",
            }}
            onInspect={p.onInspect}
          />

          <CacheStack
            x={552}
            y={104}
            w={226}
            h={186}
            title={s().swaShared ? "滑窗 K 读取示意" : "滑窗 KEY 环形缓存"}
            tone="orange"
            badgeText={`定长 W = ${s().window}`}
            rows={SWA_SLOTS.map((lbl, i) => ({
              label: lbl,
              dim: i === 0,
              highlighted: i === 3,
            }))}
            footerTex={
              s().swaShared
                ? `\\text{共享缓存 } W \\times ${s().archKvPerToken}`
                : `W \\times ${s().kvHeads} \\times ${s().headDim}`
            }
            inspect={{
              id: "swa-kcache",
              title: "定长滑窗 Key 缓存",
              shape: `固定 W = ${s().window}`,
              detail: "最旧槽位自动淘汰，注意力计算与显存占用均与总上下文长度无关。",
            }}
            onInspect={p.onInspect}
          />

          <CacheStack
            x={552}
            y={326}
            w={226}
            h={186}
            title={s().swaShared ? "滑窗 V 读取示意" : "滑窗 VALUE 环形缓存"}
            tone="teal"
            badgeText={`定长 W = ${s().window}`}
            rows={SWA_SLOTS.map((lbl, i) => ({
              label: lbl,
              dim: i === 0,
              highlighted: i === 3,
            }))}
            footerTex={
              s().swaShared
                ? `\\text{共享缓存 } W \\times ${s().archKvPerToken}`
                : `W \\times ${s().kvHeads} \\times ${s().headDim}`
            }
          />
        </Reveal>

        <Reveal show={st() >= 2}>
          <ModuleBox
            x={794}
            y={192}
            w={118}
            h={68}
            title="可学习 Sink"
            subtitleTex="b_{\mathrm{sink}}\text{（零 V）}"
            tone="orange"
            drillLabel="展开 Sink 泄洪"
            onClick={() => p.onDrill("swa-ring")}
            inspect={{
              id: "swa-sink",
              title: "Attention Sink 标量",
              shapeTex: "\\exp(b_{\\mathrm{sink}}) \\to \\text{Softmax 分母}",
              detail: "当窗口内缺少强匹配词元时吸收多余概率质量，防止权重被强行挤向无关词。",
            }}
            onInspect={p.onInspect}
          />
        </Reveal>

        <CompactRightAttention
          spec={s()}
          phase={p.phase}
          showScores={st() >= 2}
          showOutput={st() >= 3}
          scoreDimTex={`H_q \\times (W + 1)`}
          scoreFormulaTex="\frac{q K_{\mathrm{win}}^\top}{\sqrt{d_k}}"
          qWireStartX={398}
          qWireY={148}
          kWireX={780}
          kWireY={150}
          vWireX={780}
          vWireY={352}
          sinkIntoSoftmax
          onInspect={p.onInspect}
        />
      </Match>

      {/* The paired slot recomputes scores with a new query, keeping both KV banks. */}
      <Match when={s().arch === "dsa" && s().steps[st()]?.id === "loop"}>
        <InputNode spec={s()} phase={p.phase} labelTex="h^{(2)}_t" onInspect={p.onInspect} />
        <FlowWire d="M 130 298 H 164 V 146 H 208" tone="blue" />
        <ModuleBox
          x={212}
          y={116}
          w={166}
          h={60}
          title="第二轮查询"
          subtitle="复用投影权重"
          tone="blue"
          inspect={{
            id: "pass-q",
            title: "第二轮查询",
            shapeTex: `${s().qHeads}\\times ${s().headDim}`,
            detail: "用第二轮隐状态重新投影查询，与两组 KV 分别打分。",
          }}
          onInspect={p.onInspect}
        />
        <FlowWire d="M 382 146 H 430" tone="blue" />
        <VectorBar x={434} y={135} w={88} segments={5} tone="blue" topTex="Q_2" />
        <FlowWire d="M 130 298 H 164 V 440 H 208" tone="teal" />
        <ModuleBox
          x={212}
          y={408}
          w={166}
          h={64}
          title="第二轮 KV 投影"
          subtitle="独立写入滑窗"
          tone="teal"
          inspect={{
            id: "pass-window",
            title: "第二轮滑窗 KV",
            shape: `至多 ${s().loopWindow} 个位置`,
            detail: "当前词也在窗口内。写入本轮 KV 时保留首轮的缓存。",
          }}
          onInspect={p.onInspect}
        />
        <FlowWire d="M 382 440 H 432" tone="teal" />
        <ModuleBox
          x={212}
          y={232}
          w={166}
          h={64}
          title="首轮位置快照"
          subtitle={s().indexSource === null ? "本层首次选出" : `复用 L${s().indexSource} 的索引`}
          tone="orange"
          inspect={{
            id: "saved",
            title: "首轮 Top-K",
            shape: `至多 ${s().topK} 个位置`,
            detail: "读取配对的首轮执行槽保存的索引，第二轮跳过索引器。",
          }}
          onInspect={p.onInspect}
        />
        <FlowWire d="M 382 264 H 432" tone="orange" dashed />
        <ModuleBox
          x={436}
          y={232}
          w={190}
          h={64}
          title="首轮稀疏 KV"
          subtitle={`至多 ${s().topK} 个位置`}
          tone="orange"
        />
        <ModuleBox
          x={436}
          y={408}
          w={190}
          h={64}
          title="第二轮局部 KV"
          subtitle={`窗口 ${s().loopWindow}`}
          tone="teal"
        />
        <FlowWire d="M 630 264 H 656 V 334 H 700" tone="orange" />
        <FlowWire d="M 630 440 H 656 V 370 H 700" tone="teal" />
        <ModuleBox
          x={704}
          y={314}
          w={158}
          h={76}
          title="联合读取"
          subtitle="两组 KV"
          tone="blue"
          active
          inspect={{
            id: "banks",
            title: "联合读取",
            shape: `每次查询至多 ${s().topK + s().loopWindow} 个位置`,
            detail: "两次访问即使位置相同，KV 也来自不同的隐状态，分别参与联合归一化。",
          }}
          onInspect={p.onInspect}
        />
        <FlowWire d="M 784 310 V 150 H 874" tone="orange" arrow={false} />
        <CompactRightAttention
          spec={s()}
          phase={p.phase}
          showScores
          showOutput
          scoreDimTex="H_q\times(K+W)"
          scoreFormulaTex="[S_{2,1};S_{2,2}]"
          qWireStartX={526}
          qWireY={146}
          kWireX={874}
          kWireY={150}
          vWireX={864}
          vWireY={352}
          onInspect={p.onInspect}
        />
      </Match>
      {/* 8. DSA */}
      <Match when={s().arch === "dsa"}>
        <InputNode spec={s()} phase={p.phase} onInspect={p.onInspect} />

        <Reveal show={st() >= 0}>
          <FlowWire d="M 130 298 L 146 298 L 146 146 L 164 146" tone="blue" />
          <FlowWire d="M 130 298 L 146 298 L 146 392 L 164 392" tone="teal" />

          <WeightBox x={168} y={124} w={48} h={44} tex="W^{DQ}" dimTex="d \times d_q" tone="blue" />
          <FlowWire d="M 218 146 L 238 146" tone="blue" />
          <VectorBar x={242} y={135} w={60} segments={3} tone="blue" topTex="c_t^Q" />
          <FlowWire d="M 304 146 L 322 146" tone="blue" />
          <WeightBox
            x={326}
            y={124}
            w={48}
            h={44}
            tex="W^{UQ}"
            tone="blue"
            stacked={2}
            stackLabel={`\\times ${s().qHeads}`}
          />
          <FlowWire d="M 384 146 L 402 146" tone="blue" />
          <VectorBar
            x={406}
            y={135}
            w={82}
            segments={4}
            tailSegments={1}
            tailTone="orange"
            tone="blue"
            stacked={2}
            topTex="q_t"
            bottomTex={`H_q \\times ${s().headDim}`}
          />

          <WeightBox x={168} y={370} w={54} h={44} tex="W^{DKV}" dimTex="d \times d_c" tone="teal" />
          <FlowWire d="M 224 392 L 246 392" tone="teal" />
          <VectorBar
            x={250}
            y={381}
            w={118}
            segments={5}
            tailSegments={1}
            tailTone="orange"
            tone="teal"
            topTex={s().noPE ? "c_t^{KV}, k_t^{\\text{NoPE}}" : "c_t^{KV}, k_t^R"}
            bottomTex={`1 \\times (${s().kvRank}+${s().keyWidth})`}
          />
          <FlowWire d="M 372 392 L 484 392" tone="teal" />

          <CacheStack
            x={488}
            y={316}
            w={226}
            h={194}
            title="MLA 共享潜变量缓存"
            tone="teal"
            tailSegments={1}
            tailTone="orange"
            badgeText="全量保存"
            rows={DSA_TOKENS.map((tok, i) => ({
              label: tok,
              dim: st() >= 2 && i !== 1 && i !== 4 && i !== 5,
              highlighted: st() >= 2 && (i === 1 || i === 4 || i === 5),
            }))}
            footerTex={`T \\times (${s().kvRank} + ${s().keyWidth})`}
            inspect={{
              id: "dsa-kv",
              title: s().noPE ? "MLA 潜变量与共享键（NoPE）" : "MLA 持久潜变量缓存",
              shape: `每词 ${s().kvRank}+${s().keyWidth} 维`,
              detail: "未命中位置仍保存在显存中，但解码主注意力完全跳过读取，直接节省 HBM 带宽。",
            }}
            onInspect={p.onInspect}
          />
        </Reveal>

        <Reveal show={st() >= 1}>
          <Show when={s().indexSource === null}>
            <FlowWire d="M 272 158 L 272 224 L 484 224" tone="orange" dashed />
          </Show>
          <g>
            <rect
              x={488}
              y={170}
              width={226}
              height={118}
              rx={12}
              fill="var(--color-paper)"
              stroke={toneStroke("orange")}
              stroke-width="1.6"
            />
            <rect
              x={489.5}
              y={171.5}
              width={223}
              height={115}
              rx={10.5}
              fill={toneWash("orange")}
              fill-opacity="0.28"
            />
            <text
              x={601}
              y={191}
              text-anchor="middle"
              fill={toneStroke("orange")}
              style={svgTextStyle(11.5, 700)}
            >
              {s().indexSource === null ? "LIGHTNING INDEXER（轻量索引器）" : `索引来源 L${s().indexSource}`}
            </text>
            <SvgMath
              x={601}
              y={216}
              w={210}
              tex={`\\sum_{h=1}^{${s().indexHeads}} w_h \\operatorname{ReLU}(q_h^I \\cdot k_j^I)`}
              color="var(--color-ink)"
              size={11}
            />
            <VectorBar
              x={510}
              y={238}
              w={182}
              h={18}
              values={[0.14, 0.92, 0.22, 0.1, 0.86, 0.78]}
              tone="orange"
            />
            <text
              x={601}
              y={276}
              text-anchor="middle"
              fill="var(--color-soft)"
              style={svgTextStyle(10.5, 500)}
            >
              {s().indexSource === null ? "低维索引打分示意" : "源层打分示意 · 本层复用位置"}
            </text>
          </g>

          <FlowWire d="M 716 228 L 748 228" tone="orange" />
          <ModuleBox
            x={752}
            y={188}
            w={118}
            h={80}
            title={`上限 ${s().topK} 位置`}
            subtitle="多主头共享索引"
            tone="orange"
            drillLabel="展开索引打分"
            onClick={() => p.onDrill("indexer")}
            inspect={{
              id: "dsa-topk",
              title: "Top-K 稀疏位置索引",
              shape: `选 Top-${s().topK}`,
              detail: "索引头与主注意力头相互独立，选出的位置编号由全部主查询头共享。",
            }}
            onInspect={p.onInspect}
          />
        </Reveal>

        <Reveal show={st() >= 2}>
          <FlowWire
            d="M 811 270 L 811 322"
            tone="orange"
            dashed
            label="Top-K 位置"
            labelX={846}
            labelY={298}
          />
          <FlowWire d="M 716 392 L 748 392 L 748 354" tone="teal" />
          <ModuleBox
            x={752}
            y={324}
            w={118}
            h={56}
            title="稀疏 Gather"
            subtitle={`至多 ${s().topK} 个位置`}
            tone="teal"
          />
          <FlowWire d="M 872 340 L 884 340 L 884 150 L 896 150" tone="orange" arrow={false} />
        </Reveal>

        <CompactRightAttention
          spec={s()}
          phase={p.phase}
          showScores={st() >= 2}
          showOutput={st() >= 3}
          scoreDimTex={`H_q \\times ${s().topK}`}
          scoreFormulaTex={
            s().noPE
              ? "\\frac{q_{\\mathrm{abs}} C_{\\mathrm{topK}}^\\top + S^S}{\\sqrt{d_k}}"
              : "\\frac{q_{\\mathrm{abs}} C_{\\mathrm{topK}}^\\top + S^R}{\\sqrt{d_k}}"
          }
          qWireStartX={492}
          qWireY={146}
          kWireX={884}
          kWireY={150}
          vWireX={872}
          vWireY={352}
          onInspect={p.onInspect}
        />
      </Match>

      {/* 9. MSA / QSA (Block Sparse) */}
      <Match when={s().arch === "blocks"}>
        <InputNode spec={s()} phase={p.phase} onInspect={p.onInspect} />

        <Reveal show={st() >= 0}>
          <FlowWire d="M 130 298 L 152 298 L 152 146 L 176 146" tone="blue" />
          <FlowWire d="M 130 298 L 176 298" tone="orange" />
          <FlowWire d="M 130 298 L 152 298 L 152 446 L 176 446" tone="teal" />

          <WeightBox x={180} y={124} tex="W^Q" tone="blue" stacked={2} stackLabel={`\\times ${s().qHeads}`} />
          <WeightBox
            x={180}
            y={276}
            tex="W^K"
            tone="orange"
            stacked={1}
            stackLabel={`\\times ${s().kvHeads}`}
          />
          <WeightBox
            x={180}
            y={424}
            tex="W^V"
            tone="teal"
            stacked={1}
            stackLabel={`\\times ${s().kvHeads}`}
          />

          <FlowWire d="M 238 146 L 266 146" tone="blue" />
          <FlowWire d="M 238 298 L 266 298" tone="orange" />
          <FlowWire d="M 238 446 L 266 446" tone="teal" />

          <VectorBar
            x={270}
            y={135}
            w={112}
            tone="blue"
            stacked={2}
            topTex="Q"
            bottomTex={`${s().qHeads} \\times ${s().headDim}`}
          />
          <VectorBar x={270} y={287} w={112} tone="orange" topTex="K" />
          <VectorBar x={270} y={435} w={112} tone="teal" topTex="V" />
        </Reveal>

        <Reveal show={st() >= 1}>
          <FlowWire d="M 386 298 L 430 298 L 430 232 L 444 232" tone="orange" />
          <FlowWire d="M 386 446 L 444 446" tone="teal" />

          <CacheStack
            x={448}
            y={122}
            w={242}
            h={214}
            title={`定长分块 KV 缓存（每块 ${s().blockSize} 词）`}
            tone="teal"
            badgeText="块级粗筛对象"
            rows={[
              { labelTex: "B_0", dim: st() >= 2 },
              { labelTex: "B_1", highlighted: st() >= 2 },
              { labelTex: "B_2", dim: st() >= 2 },
              { labelTex: "B_3", highlighted: st() >= 2 },
            ]}
            footerTex={`N_b \\times ${s().blockSize} \\times d_k`}
            inspect={{
              id: "blk-cache",
              title: "块切分长程 KV 缓存",
              shape: `每块 ${s().blockSize} 词元`,
              detail: "先按整块粒度做粗粒度打分，跳过整块无关历史，减少离散随机访存。",
            }}
            onInspect={p.onInspect}
          />

          <CacheStack
            x={448}
            y={366}
            w={242}
            h={144}
            title={s().qsa ? "未完成块的可见位置" : "当前局部块的可见位置"}
            tone="blue"
            rows={[
              { labelTex: "c_{t-2}^{\\mathrm{Win}}" },
              { labelTex: "c_{t-1}^{\\mathrm{Win}}" },
              { labelTex: "c_t^{\\mathrm{Win}}" },
            ]}
            footerTex={`W \\le ${s().window}`}
          />
        </Reveal>

        <Reveal show={st() >= 2}>
          <FlowWire d="M 692 224 L 722 224" tone="orange" />
          <ModuleBox
            x={726}
            y={180}
            w={136}
            h={86}
            title={`块级粗筛 Top-${s().topBlocks}`}
            subtitle="MSA 块最大 / QSA 块键"
            tone="orange"
            drillLabel="MSA vs QSA 对比"
            onClick={() => p.onDrill("block-cmp")}
            inspect={{
              id: "blk-select",
              title: "块级粗筛路由",
              shape: `选出 Top-${s().topBlocks} 块`,
              detail: "点击展开对比 MSA（块内取最大分）与 QSA（压缩单块代表键）两种块粗筛策略。",
            }}
            onInspect={p.onInspect}
          />
          <FlowWire d="M 794 268 L 794 318" tone="orange" />
          <FlowWire d="M 692 438 L 794 438 L 794 378" tone="blue" />

          <ModuleBox
            x={726}
            y={320}
            w={136}
            h={56}
            title="读取所选位置"
            subtitle={`至多 ${s().topBlocks * s().blockSize + s().window} 词`}
            tone="slate"
          />
          <FlowWire d="M 864 338 L 884 338 L 884 150 L 896 150" tone="orange" arrow={false} />
        </Reveal>

        <CompactRightAttention
          spec={s()}
          phase={p.phase}
          showScores={st() >= 2}
          showOutput={st() >= 3}
          scoreDimTex={`H_q \\times (${s().topBlocks}\\cdot ${s().blockSize}+W)`}
          scoreFormulaTex="\frac{Q K_{\mathrm{blk}}^\top}{\sqrt{d_k}}"
          qWireStartX={386}
          qWireY={146}
          kWireX={884}
          kWireY={150}
          vWireX={864}
          vWireY={352}
          onInspect={p.onInspect}
        />
      </Match>

      {/* 10. GDN / KDA (Linear Recurrent State Matrix — Distinct Non-Softmax Topology!) */}
      <Match when={s().arch === "delta"}>
        <InputNode spec={s()} phase={p.phase} labelTex="x_t" onInspect={p.onInspect} />

        <Reveal show={st() >= 0}>
          <FlowWire d="M 130 298 L 154 298" tone="slate" />
          <ModuleBox
            x={158}
            y={270}
            w={82}
            h={56}
            title="QKV 投影"
            subtitle="短卷积 + SiLU"
            tone="slate"
            inspect={{
              id: "delta-conv",
              title: "因果短卷积 + SiLU",
              shape: `核宽 ${s().convKernel} · 通道独立`,
              detail: "在进入递归状态前补充局部 n-gram 交互特征，弥补纯线性递归的近距建模短板。",
            }}
            onInspect={p.onInspect}
          />

          <FlowWire d="M 242 298 L 266 298 L 266 132 L 292 132" tone="blue" />
          <FlowWire d="M 242 298 L 266 298 L 266 238 L 292 238" tone="orange" />
          <FlowWire d="M 242 298 L 266 298 L 266 344 L 292 344" tone="teal" />
          <FlowWire d="M 142 298 V 446 H 292" tone="orange" />

          <VectorBar
            x={296}
            y={121}
            w={104}
            tone="blue"
            topTex="q_t\;\text{(查询)}"
            bottomTex={`1 \\times ${s().headDim}`}
          />
          <VectorBar
            x={296}
            y={227}
            w={104}
            tone="orange"
            topTex="k_t\;\text{(键)}"
            bottomTex={`1 \\times ${s().headDim}`}
          />
          <VectorBar
            x={296}
            y={333}
            w={104}
            tone="teal"
            topTex="v_t\;\text{(新值)}"
            bottomTex={`1 \\times ${s().vHeadDim}`}
          />
          <ModuleBox
            x={296}
            y={422}
            w={104}
            h={48}
            titleTex="\alpha_t,\;\beta_t"
            subtitle="遗忘门与写入步长"
            tone="orange"
          />
        </Reveal>

        <Reveal show={st() >= 1}>
          {/* Fixed-Size 2D Recurrent State Matrix S_t (NOT a growing token KV cache!) */}
          <Inspectable
            onInspect={p.onInspect}
            inspect={{
              id: "delta-state",
              title: "定长递归状态矩阵 S_t",
              shapeTex: `${s().stateHeads} \\times ${s().headDim} \\times ${s().vHeadDim}`,
              detail: "递归状态按步更新，存储大小不随上下文长度增长。",
            }}
          >
            <rect
              x={490}
              y={162}
              width={254}
              height={244}
              rx={14}
              fill="var(--color-paper)"
              stroke={toneStroke("teal")}
              stroke-width="1.8"
            />
            <rect
              x={492}
              y={164}
              width={250}
              height={240}
              rx={12}
              fill={toneWash("teal")}
              fill-opacity="0.26"
            />
            <text
              x={617}
              y={185}
              text-anchor="middle"
              fill={toneStroke("teal")}
              style={svgTextStyle(12, 700)}
            >
              定长递归状态矩阵（显存恒定）
            </text>
            <SvgMath
              x={617}
              y={205}
              w={230}
              tex={`S_t \\in \\mathbb{R}^{${s().stateHeads} \\times ${s().headDim} \\times ${s().vHeadDim}}`}
              color="var(--color-soft)"
              size={11}
            />

            {/* 5x5 monochrome teal state matrix cells */}
            <For each={[0, 1, 2, 3, 4]}>
              {(r) => (
                <For each={[0, 1, 2, 3, 4]}>
                  {(c) => {
                    const intensity = ((r * 3 + c * 5 + 2) % 7) / 7
                    const pct = Math.round(14 + intensity * 68)
                    return (
                      <rect
                        x={525 + c * 38}
                        y={222 + r * 30}
                        width={32}
                        height={24}
                        rx={5}
                        fill={`color-mix(in srgb, ${toneStroke("teal")} ${pct}%, var(--color-paper))`}
                        stroke={tonePale("teal")}
                        stroke-width="1"
                      />
                    )
                  }}
                </For>
              )}
            </For>
            <text x={617} y={394} text-anchor="middle" fill="var(--color-body)" style={svgTextStyle(11, 600)}>
              原地覆盖更新 · 4K 与 1M 显存相同
            </text>
          </Inspectable>

          {/* Recurrent loop S_{t-1} -> S_t along top of matrix */}
          <FlowWire d="M 690 162 V 134 H 544 V 160" tone="teal" dashed />
          <SvgMath
            x={617}
            y={110}
            w={140}
            tex="S_{t-1} \longrightarrow S_t"
            color={toneStroke("teal")}
            size={12.5}
          />
        </Reveal>

        <Reveal show={st() >= 2}>
          <FlowWire d="M 404 238 L 486 238" tone="orange" />
          <FlowWire d="M 404 344 L 486 344" tone="teal" />
          <FlowWire d="M 404 446 L 444 446 L 444 472 L 486 472" tone="orange" />

          <ModuleBox
            x={490}
            y={430}
            w={254}
            h={84}
            title="衰减遗忘 + Delta 精准擦写"
            subtitleTex="S_t = \hat S_t + \beta_t k_t (v_t - \hat S_t^\top k_t)^\top"
            tone="orange"
            drillLabel="展开 GDN vs KDA 衰减对比"
            onClick={() => p.onDrill("delta-decay")}
            inspect={{
              id: "delta-rule",
              title: "Gated Delta Rule 更新律",
              shapeTex: "\\Delta = v_t - \\hat S_t^\\top k_t",
              detail: "先按遗忘门 α 衰减旧状态，再用 k 读出旧值并写入增量误差，避免记忆互相污染。",
            }}
            onInspect={p.onInspect}
          />
          <FlowWire d="M 617 428 L 617 410" tone="orange" />
        </Reveal>

        <Reveal show={st() >= 3}>
          {/* Query meets State S_t directly (NO Softmax!) */}
          <FlowWire d="M 404 132 H 444 V 86 H 844 V 264" tone="blue" />
          <FlowWire d="M 746 284 L 824 284" tone="teal" />

          <OpCircle cx={844} cy={284} tex="\otimes" tone="teal" />
          <SvgMath x={844} y={316} w={110} tex="o_t = S_t^\top q_t" color="var(--color-ink)" size={11.5} />
          <FlowWire d="M 862 284 L 906 284" tone="teal" />

          <VectorBar x={910} y={273} w={92} segments={5} tone="teal" topTex="o_t\;\text{(读出)}" />
          <FlowWire d="M 1006 284 L 1034 284" tone="teal" />

          <OpCircle cx={1052} cy={284} tex="\odot" tone="blue" />
          <FlowWire d="M 1052 224 L 1052 264" tone="blue" />
          <ModuleBox
            x={1004}
            y={180}
            w={96}
            h={42}
            title="输出门控"
            subtitleTex="g_t = \sigma(W^G x_t)"
            tone="blue"
          />

          <FlowWire d="M 1052 304 L 1052 346" tone="slate" />
          <WeightBox x={1012} y={348} w={80} h={36} tex="W^O" tone="blue" />
          <FlowWire d="M 1052 386 L 1052 414" tone="slate" />
          <VectorBar
            x={996}
            y={416}
            w={112}
            h={22}
            segments={6}
            tone="slate"
            bottomTex={`1 \\times ${fmtComma(s().dim)}`}
          />
          <SvgMath
            x={990}
            y={427}
            w={96}
            align="right"
            tex="u_t\text{ (输出)}"
            color="var(--color-ink)"
            size={11.5}
          />

          <Show when={!isPrefill()}>
            <FlowWire d="M 1052 460 L 1052 574 L 78 574 L 78 344" tone="orange" width={1.9} />
            <rect
              x={424}
              y={558}
              width={372}
              height={30}
              rx={15}
              fill="var(--color-paper)"
              stroke="var(--color-mech-draft-pale)"
              stroke-width="1.2"
            />
            <SvgMath
              x={610}
              y={573}
              w={356}
              h={26}
              tex="\text{常数内存自回归：}\; (x_t, S_{t-1}) \longrightarrow (u_t, S_t)"
              color="var(--color-mech-draft)"
              size={12}
            />
          </Show>
        </Reveal>
      </Match>
    </Switch>
  )
}
