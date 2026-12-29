import type { Dimensions } from "./dimensions"
import { For, Match, Show, Switch, createMemo, createSignal } from "solid-js"
import { pressed, type Phase } from "../../../domain/model"
import { topKIndices } from "../../../domain/attention-lab/math"
import { Icon } from "../../../visuals"
import { DiagramCanvas } from "../../DiagramCanvas"
import { button, cn, segmented, segmentedItem } from "../../styles"
import {
  FlowDefs,
  FlowWire,
  ModuleBox,
  OpCircle,
  SvgMath,
  VectorBar,
  WeightBox,
  svgTextStyle,
  toneStroke,
  toneWash,
} from "./FlowPrimitives"
import { fmtComma, type ArchSpec, type DrillId } from "./spec"
import { ExtendedDrillContent } from "./ExtendedDrills"

const TWELVE_TOKENS = [
  "深度",
  "求索",
  "通过",
  "重叠",
  "压缩",
  "机制",
  "大幅",
  "降低",
  "百万",
  "长文",
  "推理",
  "显存",
]

/** 1. Token-Level Compressor Interactive Drill-Down */
function CompressorDrill(p: { dims: Dimensions; spec: ArchSpec; fullscreen?: boolean }) {
  const [mode, setMode] = createSignal<"gating" | "overlap">("overlap")
  const [focusSlot, setFocusSlot] = createSignal<0 | 1 | 2>(1)

  const slotTokenRange = (): [number, number] => {
    if (focusSlot() === 0) return [0, 3]
    if (focusSlot() === 1) return [0, 7]
    return [4, 11]
  }

  return (
    <div class="relative flex min-h-0 flex-1 flex-col overflow-hidden">
      <div class="flex shrink-0 flex-wrap items-center justify-center gap-3 border-b border-line-subtle bg-paper px-4 py-2">
        <div
          class={cn(segmented, "max-w-full max-sm:[&>button]:px-1.5")}
          role="group"
          aria-label="压缩器内部视角"
        >
          <button
            type="button"
            class={cn(segmentedItem, "px-3")}
            aria-pressed={pressed(mode() === "gating")}
            onClick={() => setMode("gating")}
          >
            1. 逐通道门控池化
          </button>
          <button
            type="button"
            class={cn(segmentedItem, "px-3")}
            aria-pressed={pressed(mode() === "overlap")}
            onClick={() => setMode("overlap")}
          >
            2. 8-Token 重叠窗口（步长 4）
          </button>
        </div>

        <Show when={mode() === "overlap"}>
          <div class="flex items-center gap-1.5 text-caption text-soft">
            <span class="max-sm:sr-only">聚焦压缩条目</span>
            <div class={segmented} role="group" aria-label="聚焦压缩条目">
              {([0, 1, 2] as const).map((sIdx) => (
                <button
                  type="button"
                  class={cn(segmentedItem, "px-2.5")}
                  aria-pressed={pressed(focusSlot() === sIdx)}
                  onClick={() => setFocusSlot(sIdx)}
                >
                  {sIdx === 0 ? "条目 1 (1..4)" : sIdx === 1 ? "条目 2 (1..8)" : "条目 3 (5..12)"}
                </button>
              ))}
            </div>
          </div>
        </Show>
      </div>

      <div class="relative flex min-h-0 flex-1 flex-col overflow-hidden">
        <DiagramCanvas
          fitContent
          width={1160}
          height={520}
          label="序列重叠压缩器内部结构图"
          viewKey={`drill-comp-${mode()}`}
          padding={14}
          maxFit={p.fullscreen ? 2.4 : 1.65}
          fullscreen={p.fullscreen}
        >
          <FlowDefs />

          <Switch>
            <Match when={mode() === "gating"}>
              <text
                x={100}
                y={36}
                text-anchor="middle"
                fill="var(--color-mech-draft)"
                style={svgTextStyle(13, 700)}
              >
                连续 4 个输入 Token
              </text>
              <For each={TWELVE_TOKENS.slice(0, 4)}>
                {(tok, idx) => (
                  <g>
                    <rect
                      x={36}
                      y={60 + idx() * 44}
                      width={128}
                      height={32}
                      rx={7}
                      fill="var(--color-surface-subtle)"
                      stroke="var(--color-line)"
                    />
                    <rect
                      x={44}
                      y={68 + idx() * 44}
                      width={4}
                      height={16}
                      rx={2}
                      fill={idx() % 2 === 0 ? "var(--color-mech-attn)" : "var(--color-mech-draft)"}
                    />
                    <text
                      x={104}
                      y={81 + idx() * 44}
                      text-anchor="middle"
                      fill="var(--color-ink)"
                      style={svgTextStyle(13, 600)}
                    >
                      {tok}
                    </text>
                  </g>
                )}
              </For>
              <SvgMath
                x={100}
                y={258}
                w={160}
                tex={p.dims.groupInput.tex}
                color="var(--color-soft)"
                size={12}
              />

              <FlowWire d="M 170 116 L 242 116" tone="teal" />
              <WeightBox x={246} y={88} w={92} h={56} tex="W^{KV}" dimTex={p.dims.wLatent.tex} tone="teal" />
              <FlowWire d="M 342 116 L 430 116" tone="teal" />
              <SvgMath
                x={386}
                y={100}
                w={110}
                tex="c_i = h_i W^{KV}"
                color="var(--color-mech-linear)"
                size={11.5}
              />

              <text
                x={526}
                y={36}
                text-anchor="middle"
                fill="var(--color-mech-linear)"
                style={svgTextStyle(13, 700)}
              >
                逐 Token KV 向量
              </text>
              <For each={[0, 1, 2, 3]}>
                {(i) => (
                  <g>
                    <SvgMath
                      x={450}
                      y={76 + i * 40}
                      w={42}
                      tex={`c_${i + 1}`}
                      color="var(--color-ink)"
                      size={12}
                    />
                    <VectorBar
                      x={472}
                      y={66 + i * 40}
                      w={118}
                      h={20}
                      segments={5}
                      seed={301 + i * 53}
                      tone="teal"
                    />
                    <OpCircle cx={616} cy={76 + i * 40} r={10} tex="\odot" tone="slate" />
                  </g>
                )}
              </For>

              <FlowWire d="M 170 196 L 210 196 L 210 348 L 242 348" tone="orange" />
              <WeightBox x={246} y={320} w={92} h={56} tex="W^Z" dimTex={p.dims.wLatent.tex} tone="orange" />
              <FlowWire d="M 342 348 L 424 348" tone="orange" />
              <SvgMath
                x={384}
                y={332}
                w={110}
                tex="Z_1 = H_1 W^Z"
                color="var(--color-mech-draft)"
                size={11.5}
              />

              <ModuleBox
                x={428}
                y={312}
                w={196}
                h={72}
                titleTex="\text{门控打分 } Z_1 + B"
                subtitle="逐通道 Softmax（替代平均池化）"
                tone="orange"
              />
              <FlowWire
                d="M 626 348 L 704 348 L 704 224"
                tone="orange"
                label="Softmax"
                labelX={666}
                labelY={336}
              />

              <text
                x={706}
                y={36}
                text-anchor="middle"
                fill="var(--color-mech-draft)"
                style={svgTextStyle(13, 700)}
              >
                逐通道门控权重
              </text>
              <For
                each={[
                  [0.12, 0.78, 0.14, 0.22, 0.08],
                  [0.68, 0.09, 0.18, 0.12, 0.74],
                  [0.14, 0.08, 0.56, 0.16, 0.11],
                  [0.06, 0.05, 0.12, 0.5, 0.07],
                ]}
              >
                {(rowWeights, i) => (
                  <g>
                    <VectorBar x={648} y={66 + i() * 40} w={114} h={20} values={rowWeights} tone="orange" />
                    <FlowWire d={`M 766 ${76 + i() * 40} L 832 136`} tone="slate" width={1.5} />
                  </g>
                )}
              </For>

              <OpCircle cx={856} cy={136} r={24} tex="\sum" tone="blue" />
              <FlowWire d="M 884 136 L 944 136" tone="blue" />
              <VectorBar
                x={948}
                y={122}
                w={170}
                h={28}
                segments={6}
                tone="blue"
                topTex="c_1^{\mathrm{Comp}}\;(1 \to 4)"
                bottomTex={p.dims.groupOutput.tex}
              />

              <SvgMath
                x={780}
                y={448}
                w={640}
                tex="c_1^{\mathrm{Comp}} = \sum_{i=1}^{4} \operatorname{softmax}_i(Z_1 + B) \odot c_i"
                color="var(--color-ink)"
                size={15}
              />
            </Match>

            <Match when={mode() === "overlap"}>
              <SvgMath
                x={620}
                y={28}
                w={680}
                tex="c_j^{\mathrm{Comp}} = \sum_{i \in \mathrm{Prev}\,4} s_i^{\mathrm{prev}} \odot c_i^{\mathrm{prev}} + \sum_{i \in \mathrm{Curr}\,4} s_i^{\mathrm{curr}} \odot c_i^{\mathrm{curr}}"
                color="var(--color-ink)"
                size={14}
              />

              <text
                x={82}
                y={50}
                text-anchor="middle"
                fill="var(--color-mech-draft)"
                style={svgTextStyle(12, 700)}
              >
                12 个输入 Token
              </text>
              <For each={TWELVE_TOKENS}>
                {(tok, idx) => {
                  const inRange = () => {
                    const [lo, hi] = slotTokenRange()
                    return idx() >= lo && idx() <= hi
                  }
                  return (
                    <g opacity={inRange() ? 1 : 0.32} style={{ transition: "opacity 220ms ease" }}>
                      <rect
                        x={26}
                        y={60 + idx() * 33}
                        width={112}
                        height={25}
                        rx={5}
                        fill={inRange() ? "var(--color-paper)" : "var(--color-surface-subtle)"}
                        stroke={inRange() ? "var(--color-mech-attn)" : "var(--color-line)"}
                        stroke-width={inRange() ? "1.5" : "1"}
                      />
                      <text
                        x={82}
                        y={76 + idx() * 33}
                        text-anchor="middle"
                        fill="var(--color-ink)"
                        style={svgTextStyle(11.5, 600)}
                      >
                        {`${idx() + 1}. ${tok}`}
                      </text>
                    </g>
                  )
                }}
              </For>

              <rect
                x={26}
                y={466}
                width={112}
                height={28}
                rx={6}
                fill="var(--color-mech-draft-wash)"
                stroke="var(--color-mech-draft)"
              />
              <text
                x={82}
                y={484}
                text-anchor="middle"
                fill="var(--color-mech-draft)"
                style={svgTextStyle(11, 700)}
              >
                尾部未满组
              </text>
              <FlowWire d="M 142 480 L 182 480" tone="orange" />
              <ModuleBox x={186} y={464} w={252} h={32} title="不足 4 Token：暂留局部滑窗" tone="orange" />

              <g
                class="cursor-pointer"
                opacity={focusSlot() === 0 ? 1 : 0.34}
                style={{ transition: "opacity 220ms ease" }}
                onClick={() => setFocusSlot(0)}
              >
                <FlowWire d="M 142 110 L 346 110" tone="blue" />
                <SvgMath
                  x={244}
                  y={98}
                  w={80}
                  tex="W_{\mathrm{curr}}"
                  color="var(--color-mech-attn)"
                  size={11}
                />
                <ModuleBox
                  x={350}
                  y={88}
                  w={118}
                  h={44}
                  titleTex="C_1\;(\text{本组})"
                  subtitle="Token 1–4"
                  tone="blue"
                />
                <SvgMath x={491} y={110} w={24} tex="\odot" color="var(--color-soft)" size={14} />
                <ModuleBox
                  x={514}
                  y={88}
                  w={118}
                  h={44}
                  titleTex="S_1\;(\text{门控})"
                  subtitle="4 Token Softmax"
                  tone="teal"
                />
                <FlowWire d="M 634 110 L 672 110" tone="blue" />
                <OpCircle cx={692} cy={110} r={16} tex="\sum" tone="blue" />
                <FlowWire d="M 710 110 L 856 110" tone="blue" />
                <VectorBar
                  x={862}
                  y={98}
                  w={220}
                  h={24}
                  segments={6}
                  tone="blue"
                  topTex="c_1^{\mathrm{Comp}}\;(1 \to 4)"
                  highlight={focusSlot() === 0}
                />
              </g>

              <g
                class="cursor-pointer"
                opacity={focusSlot() === 1 ? 1 : 0.34}
                style={{ transition: "opacity 220ms ease" }}
                onClick={() => setFocusSlot(1)}
              >
                <FlowWire d="M 142 136 C 210 136, 230 212, 346 212" tone="orange" />
                <SvgMath
                  x={260}
                  y={188}
                  w={80}
                  tex="W_{\mathrm{prev}}"
                  color="var(--color-mech-draft)"
                  size={11}
                />
                <ModuleBox
                  x={350}
                  y={190}
                  w={118}
                  h={44}
                  titleTex="C_1\;(\text{前组})"
                  subtitle="重叠 Token 1–4"
                  tone="orange"
                />
                <SvgMath x={491} y={212} w={24} tex="\odot" color="var(--color-soft)" size={14} />
                <ModuleBox
                  x={514}
                  y={190}
                  w={118}
                  h={44}
                  titleTex="S_1\;(\text{前组})"
                  subtitle="8 Token Softmax"
                  tone="teal"
                />
                <FlowWire d="M 634 212 L 672 212" tone="orange" />
                <OpCircle cx={692} cy={212} r={16} tex="\sum" tone="orange" />

                <FlowWire d="M 142 254 L 346 272" tone="blue" />
                <SvgMath
                  x={244}
                  y={252}
                  w={80}
                  tex="W_{\mathrm{curr}}"
                  color="var(--color-mech-attn)"
                  size={11}
                />
                <ModuleBox
                  x={350}
                  y={250}
                  w={118}
                  h={44}
                  titleTex="C_2\;(\text{本组})"
                  subtitle="Token 5–8"
                  tone="blue"
                />
                <SvgMath x={491} y={272} w={24} tex="\odot" color="var(--color-soft)" size={14} />
                <ModuleBox
                  x={514}
                  y={250}
                  w={118}
                  h={44}
                  titleTex="S_2\;(\text{本组})"
                  subtitle="8 Token Softmax"
                  tone="teal"
                />
                <FlowWire d="M 634 272 L 672 272" tone="blue" />
                <OpCircle cx={692} cy={272} r={16} tex="\sum" tone="blue" />

                <FlowWire d="M 710 212 L 766 236" tone="orange" />
                <FlowWire d="M 710 272 L 766 248" tone="blue" />
                <OpCircle cx={786} cy={242} r={16} tex="+" tone="teal" />
                <FlowWire d="M 804 242 L 856 242" tone="teal" />
                <VectorBar
                  x={862}
                  y={230}
                  w={220}
                  h={24}
                  segments={6}
                  tone="teal"
                  topTex="c_2^{\mathrm{Comp}}\;(1 \to 8)"
                  highlight={focusSlot() === 1}
                />
              </g>

              <g
                class="cursor-pointer"
                opacity={focusSlot() === 2 ? 1 : 0.34}
                style={{ transition: "opacity 220ms ease" }}
                onClick={() => setFocusSlot(2)}
              >
                <FlowWire d="M 142 284 C 210 284, 230 364, 346 364" tone="orange" />
                <SvgMath
                  x={260}
                  y={338}
                  w={80}
                  tex="W_{\mathrm{prev}}"
                  color="var(--color-mech-draft)"
                  size={11}
                />
                <ModuleBox
                  x={350}
                  y={342}
                  w={118}
                  h={44}
                  titleTex="C_2\;(\text{前组})"
                  subtitle="重叠 Token 5–8"
                  tone="orange"
                />
                <SvgMath x={491} y={364} w={24} tex="\odot" color="var(--color-soft)" size={14} />
                <ModuleBox
                  x={514}
                  y={342}
                  w={118}
                  h={44}
                  titleTex="S_2\;(\text{前组})"
                  subtitle="8 Token Softmax"
                  tone="teal"
                />
                <FlowWire d="M 634 364 L 672 364" tone="orange" />
                <OpCircle cx={692} cy={364} r={16} tex="\sum" tone="orange" />

                <FlowWire d="M 142 402 L 346 424" tone="blue" />
                <SvgMath
                  x={244}
                  y={404}
                  w={80}
                  tex="W_{\mathrm{curr}}"
                  color="var(--color-mech-attn)"
                  size={11}
                />
                <ModuleBox
                  x={350}
                  y={402}
                  w={118}
                  h={44}
                  titleTex="C_3\;(\text{本组})"
                  subtitle="Token 9–12"
                  tone="blue"
                />
                <SvgMath x={491} y={424} w={24} tex="\odot" color="var(--color-soft)" size={14} />
                <ModuleBox
                  x={514}
                  y={402}
                  w={118}
                  h={44}
                  titleTex="S_3\;(\text{本组})"
                  subtitle="8 Token Softmax"
                  tone="teal"
                />
                <FlowWire d="M 634 424 L 672 424" tone="blue" />
                <OpCircle cx={692} cy={424} r={16} tex="\sum" tone="blue" />

                <FlowWire d="M 710 364 L 766 388" tone="orange" />
                <FlowWire d="M 710 424 L 766 400" tone="blue" />
                <OpCircle cx={786} cy={394} r={16} tex="+" tone="teal" />
                <FlowWire d="M 804 394 L 856 394" tone="teal" />
                <VectorBar
                  x={862}
                  y={382}
                  w={220}
                  h={24}
                  segments={6}
                  tone="teal"
                  topTex="c_3^{\mathrm{Comp}}\;(5 \to 12)"
                  highlight={focusSlot() === 2}
                />
              </g>
            </Match>
          </Switch>
        </DiagramCanvas>
      </div>
    </div>
  )
}

/** 2. MLA Weight Absorption Drill-Down (synced bidirectionally with top Prefill/Decode toolbar) */
function AbsorbDrill(p: {
  dims: Dimensions
  spec: ArchSpec
  phase: Phase
  onPhaseChange: (ph: Phase) => void
  fullscreen?: boolean
}) {
  const absorbed = () => p.phase === "decode"
  return (
    <div class="relative flex min-h-0 flex-1 flex-col overflow-hidden">
      <div class="flex shrink-0 items-center justify-center border-b border-line-subtle bg-paper px-4 py-2">
        <div
          class={cn(segmented, "max-w-full max-sm:[&>button]:px-2")}
          role="group"
          aria-label="切换 MLA 计算路径"
        >
          <button
            type="button"
            class={cn(segmentedItem, "px-4")}
            aria-pressed={pressed(!absorbed())}
            onClick={() => p.onPhaseChange("prefill")}
          >
            Prefill · 显式展开 K / V
          </button>
          <button
            type="button"
            class={cn(segmentedItem, "px-4")}
            aria-pressed={pressed(absorbed())}
            onClick={() => p.onPhaseChange("decode")}
          >
            Decode · 矩阵吸收（直读 Latent）
          </button>
        </div>
      </div>

      <div class="relative flex min-h-0 flex-1 flex-col overflow-hidden">
        <DiagramCanvas
          fitContent
          width={1120}
          height={420}
          label="MLA 矩阵吸收等价性结构图"
          viewKey={`drill-absorb-${absorbed()}`}
          padding={16}
          maxFit={p.fullscreen ? 2.4 : 1.65}
          fullscreen={p.fullscreen}
        >
          <FlowDefs />
          <SvgMath
            x={520}
            y={34}
            w={820}
            tex={
              absorbed()
                ? "\\text{Decode 吸收：}\\; q_t^C (U^K)^\\top C^\\top = \\big(q_t^C (U^K)^\\top\\big) C^\\top\\quad\\text{（全程不展开 }K^C\\text{）}"
                : "\\text{Prefill 展开：}\\; Q^C \\big(C U^K\\big)^\\top\\quad\\text{（批量还原多头 }K^C\\text{，计算密度高）}"
            }
            color="var(--color-ink)"
            size={14}
          />

          <Show
            when={absorbed()}
            fallback={
              <g>
                <VectorBar
                  x={64}
                  y={134}
                  w={132}
                  h={26}
                  tone="blue"
                  topTex="Q^C"
                  bottomTex={p.dims.contentQuery.tex}
                />
                <FlowWire d="M 200 147 L 548 147" tone="blue" />

                <VectorBar
                  x={64}
                  y={248}
                  w={132}
                  h={26}
                  tone="teal"
                  topTex="C\;\text{(低秩缓存)}"
                  bottomTex={p.dims.latentRows.tex}
                />
                <FlowWire d="M 200 261 L 260 261" tone="teal" />
                <WeightBox x={264} y={236} w={74} h={50} tex="U^K" dimTex={p.dims.upKey.tex} tone="slate" />
                <FlowWire d="M 342 261 L 392 261" tone="orange" />
                <VectorBar
                  x={396}
                  y={240}
                  w={150}
                  h={42}
                  tone="orange"
                  stacked={2}
                  topTex="K^C\;\text{(显式展开)}"
                  bottomTex={p.dims.expandedKey.tex}
                />
                <FlowWire d="M 556 261 L 568 261 L 568 166" tone="orange" />

                <OpCircle cx={568} cy={147} r={17} tex="\otimes" tone="orange" />
                <FlowWire d="M 588 147 L 664 147" tone="slate" />
                <VectorBar
                  x={668}
                  y={134}
                  w={140}
                  h={26}
                  tone="blue"
                  topTex="S^C"
                  bottomTex={p.dims.contentScores.tex}
                />
                <FlowWire d="M 812 147 L 876 147" tone="blue" />
                <ModuleBox
                  x={880}
                  y={120}
                  w={184}
                  h={54}
                  titleTex={p.spec.noPE ? "+S^S" : "+S^R"}
                  subtitle={p.spec.noPE ? "共享 Key 单独打分" : "解耦 RoPE Key 单独打分"}
                  tone="orange"
                />
              </g>
            }
          >
            <g>
              <rect
                x={44}
                y={92}
                width={452}
                height={122}
                rx={14}
                fill={toneWash("blue")}
                fill-opacity="0.38"
                stroke={toneStroke("blue")}
                stroke-dasharray="6 4"
                stroke-width="1.5"
              />
              <SvgMath
                x={270}
                y={112}
                w={340}
                tex="\text{将上投影 }(U^K)^\top\text{ 提前吸收至单步 Q 侧}"
                color={toneStroke("blue")}
                size={11.5}
              />
              <VectorBar
                x={64}
                y={142}
                w={116}
                h={24}
                tone="blue"
                topTex="q_t^C"
                bottomTex={p.dims.contentQuery.tex}
              />
              <FlowWire d="M 184 154 L 214 154" tone="blue" />
              <WeightBox x={218} y={132} w={74} h={44} tex="(U^K)^\top" tone="blue" />
              <FlowWire d="M 296 154 L 330 154" tone="blue" />
              <VectorBar
                x={334}
                y={142}
                w={140}
                h={24}
                tone="blue"
                topTex="q_{\mathrm{abs}}"
                bottomTex={p.dims.absorbed.tex}
              />

              <FlowWire d="M 478 154 L 550 154" tone="blue" />

              <VectorBar
                x={334}
                y={266}
                w={140}
                h={26}
                tone="teal"
                topTex="C^\top\;\text{(直读压缩缓存)}"
                bottomTex={p.dims.transposedRows.tex}
              />
              <FlowWire d="M 478 279 L 570 279 L 570 174" tone="teal" />

              <OpCircle cx={570} cy={154} r={17} tex="\otimes" tone="teal" />
              <FlowWire d="M 590 154 L 664 154" tone="slate" />
              <VectorBar
                x={668}
                y={141}
                w={140}
                h={26}
                tone="blue"
                topTex="S^C\;\text{(严格等价)}"
                bottomTex={p.dims.contentScores.tex}
              />
              <FlowWire d="M 812 154 L 876 154" tone="blue" />
              <ModuleBox
                x={880}
                y={127}
                w={184}
                h={54}
                titleTex={p.spec.noPE ? "+S^S" : "+S^R"}
                subtitle={p.spec.noPE ? "共享 Key 单独打分" : "RoPE 随 j 变化，单独计算"}
                tone="orange"
              />
            </g>
          </Show>

          <rect
            x={110}
            y={336}
            width={900}
            height={54}
            rx={12}
            fill="var(--color-surface-subtle)"
            stroke="var(--color-line)"
          />
          <SvgMath
            x={560}
            y={363}
            w={860}
            tex="\text{Value 吸收同理：}\;(A C) U^V = A (C U^V)\quad\Longrightarrow\quad\text{先在低秩 Latent 空间加权聚合 }AC\text{，再统一乘 }U^V\text{ 与 }W^O"
            color="var(--color-body)"
            size={13}
          />
        </DiagramCanvas>
      </div>
    </div>
  )
}

/** 3. Lightning Indexer Drill-Down */
function IndexerDrill(p: { dims: Dimensions; spec: ArchSpec; fullscreen?: boolean }) {
  const initialScores = [0.24, 0.89, 0.31, 0.18, 0.78, 0.42]
  const [scores, setScores] = createSignal(initialScores)
  const [focus, setFocus] = createSignal(0)
  const selected = createMemo(() => topKIndices(scores(), 2))
  const unit = () => (p.spec.arch === "csa" ? "压缩条目" : p.spec.indexPool ? "历史组" : "位置")
  const hits = () =>
    selected()
      .map((i) => "#" + (i + 1))
      .join("、")
  return (
    <div class="relative flex min-h-0 flex-1 flex-col overflow-hidden">
      <div class="flex shrink-0 flex-wrap items-center justify-center gap-x-4 gap-y-2 border-b border-line-subtle px-3 py-2 text-caption text-body">
        <span>示例 · 从 6 个{unit()}中选 2 个</span>
        <div class={cn(segmented, "sm:hidden")} role="group" aria-label="选择打分项">
          <For each={initialScores}>
            {(_, i) => (
              <button
                type="button"
                class={cn(segmentedItem, "px-2.5")}
                aria-pressed={pressed(i() === focus())}
                onClick={() => setFocus(i())}
              >
                #{i() + 1}
              </button>
            )}
          </For>
        </div>
        <label class="inline-flex items-center gap-2">
          #{focus() + 1} 分数
          <input
            type="range"
            min="0"
            max="1"
            step="0.01"
            class="w-24 accent-primary"
            value={scores()[focus()]}
            onInput={(e) => {
              const n = e.currentTarget.valueAsNumber
              setScores((cur) => cur.map((v, i) => (i === focus() ? n : v)))
            }}
          />
          <span class="font-mono">{scores()[focus()].toFixed(2)}</span>
        </label>
        <span aria-live="polite" class="font-medium text-primary">
          命中 {hits()}
        </span>
        <button
          type="button"
          class={cn(button, "h-7 text-caption")}
          onClick={() => {
            setScores(initialScores)
            setFocus(0)
          }}
        >
          重置分数
        </button>
      </div>
      <div class="relative flex min-h-0 flex-1 flex-col overflow-hidden">
        <DiagramCanvas
          fitContent
          width={1120}
          height={460}
          label="Lightning Indexer 稀疏打分与 Top-K 读取"
          viewKey="drill-indexer"
          padding={16}
          maxFit={p.fullscreen ? 2.4 : 1.65}
          fullscreen={p.fullscreen}
        >
          <FlowDefs />
          <text x={520} y={32} text-anchor="middle" fill="var(--color-ink)" style={svgTextStyle(14.5, 700)}>
            点击柱条选中条目，调整分数后重新计算 Top-2
          </text>

          <VectorBar
            x={56}
            y={96}
            w={128}
            h={24}
            tone="orange"
            topTex="q_t^I"
            bottomTex={p.dims.indexQuery.tex}
          />
          <FlowWire d="M 188 108 L 238 108" tone="orange" />
          <OpCircle
            cx={256}
            cy={108}
            r={16}
            tex="\otimes"
            tone="orange"
            subTex="\operatorname{ReLU}(q_t^I \cdot k_s^I)"
          />
          <VectorBar
            x={56}
            y={176}
            w={128}
            h={24}
            tone="teal"
            topTex="K^I\;\text{(索引 Key)}"
            bottomTex={p.dims.indexKeys.tex}
          />
          <FlowWire d="M 188 188 L 256 188 L 256 126" tone="teal" />

          <FlowWire d="M 276 108 L 348 108" tone="orange" />
          <ModuleBox
            x={352}
            y={84}
            w={150}
            h={48}
            title="多头加权汇总"
            subtitleTex="I_{t,s} = \sum w_h \cdot \operatorname{ReLU}(\cdot)"
            tone="orange"
          />
          <FlowWire d="M 506 108 L 560 108" tone="orange" />

          <For each={initialScores}>
            {(_, idx) => {
              const x = 568 + idx() * 84
              const hit = () => selected().includes(idx())
              const barH = () => Math.round(scores()[idx()] * 60)
              return (
                <g
                  class="cursor-pointer"
                  role="button"
                  tabindex={0}
                  aria-label={`${unit()} ${idx() + 1}，分数 ${scores()[idx()].toFixed(2)}`}
                  aria-pressed={pressed(focus() === idx())}
                  onClick={() => setFocus(idx())}
                  onKeyDown={(e) => {
                    if (e.key === "Enter" || e.key === " ") {
                      e.preventDefault()
                      setFocus(idx())
                    }
                  }}
                >
                  <rect
                    x={x}
                    y={64}
                    width={72}
                    height={110}
                    rx={10}
                    fill={hit() ? toneWash("orange") : "var(--color-surface-subtle)"}
                    stroke={
                      focus() === idx()
                        ? toneStroke("blue")
                        : hit()
                          ? toneStroke("orange")
                          : "var(--color-line)"
                    }
                    stroke-width={focus() === idx() || hit() ? "2" : "1.2"}
                  />
                  <rect
                    x={x + 22}
                    y={144 - barH()}
                    width={28}
                    height={barH()}
                    rx={4}
                    fill={hit() ? toneStroke("orange") : "var(--color-line-strong)"}
                  />
                  <SvgMath
                    x={x + 36}
                    y={160}
                    w={50}
                    tex={scores()[idx()].toFixed(2)}
                    color={hit() ? toneStroke("orange") : "var(--color-soft)"}
                    size={11.5}
                  />

                  <Show when={hit()}>
                    <FlowWire d={`M ${x + 36} 178 L ${x + 36} 252`} tone="orange" dashed />
                  </Show>

                  <rect
                    x={x}
                    y={258}
                    width={72}
                    height={56}
                    rx={8}
                    fill={hit() ? toneWash("teal") : "var(--color-paper)"}
                    stroke={hit() ? toneStroke("teal") : "var(--color-line)"}
                    stroke-width={hit() ? "2" : "1.1"}
                    opacity={hit() ? 1 : 0.4}
                  />
                  <text
                    x={x + 36}
                    y={283}
                    text-anchor="middle"
                    fill="var(--color-ink)"
                    style={svgTextStyle(11, 600)}
                  >
                    {`${unit()} #${idx() + 1}`}
                  </text>
                  <text
                    x={x + 36}
                    y={301}
                    text-anchor="middle"
                    fill={hit() ? toneStroke("teal") : "var(--color-faint)"}
                    style={svgTextStyle(10, 500)}
                  >
                    {hit() ? "命中读取" : "跳过"}
                  </text>
                </g>
              )
            }}
          </For>

          <FlowWire d="M 816 320 L 816 362" tone="teal" />
          <ModuleBox
            x={648}
            y={366}
            w={336}
            h={52}
            title={`示例命中 ${hits()} · ${unit()}`}
            subtitle={
              p.spec.indexPool
                ? `历史组展开后合并当前组，最多 ${p.spec.topK} 个位置`
                : `主图 Top-K 上限为 ${p.spec.topK} 个${unit()}`
            }
            tone="blue"
          />
        </DiagramCanvas>
      </div>
    </div>
  )
}

/** 4. CSA2 Interactive Cross-Layer Shared KV & Candidate Pool Drill-Down */
function CrossLayerDrill(p: { spec: ArchSpec; fullscreen?: boolean }) {
  const s = () => p.spec
  const reindex = () => s().reindexLayer !== null
  const [focusLayer, setFocusLayer] = createSignal<"all" | "owner" | "reindex" | "reuse">("all")

  const rowOp = (role: "owner" | "reindex" | "reuse") =>
    focusLayer() === "all" || focusLayer() === role ? 1 : 0.32

  return (
    <div class="relative flex min-h-0 flex-1 flex-col overflow-hidden">
      <div class="flex shrink-0 items-center justify-center border-b border-line-subtle bg-paper px-4 py-2">
        <div
          class={cn(segmented, "max-w-full max-md:grid max-md:grid-cols-2 max-md:[&>button]:px-1.5")}
          role="group"
          aria-label="聚焦跨层角色"
        >
          {[
            { id: "all" as const, label: "共享总览" },
            { id: "owner" as const, label: `L${s().ownerLayer} 源层·写 KV` },
            { id: "reindex" as const, label: `L${s().reindexLayer} Reindex 层` },
            { id: "reuse" as const, label: `L${s().reuseLayer} 复用层` },
          ]
            .filter(
              (tab) => (tab.id !== "reindex" || reindex()) && (tab.id !== "reuse" || s().reuseLayer !== null),
            )
            .map((tab) => (
              <button
                type="button"
                class={cn(segmentedItem, "px-3")}
                aria-pressed={pressed(focusLayer() === tab.id)}
                onClick={() => setFocusLayer(tab.id)}
              >
                {tab.label}
              </button>
            ))}
        </div>
      </div>

      <div class="relative flex min-h-0 flex-1 flex-col overflow-hidden">
        <DiagramCanvas
          fitContent
          width={1160}
          height={reindex() ? 490 : 338}
          label="CSA2 跨层共享 KV 与索引"
          viewKey="drill-crosslayer"
          padding={14}
          maxFit={p.fullscreen ? 2.4 : 1.65}
          fullscreen={p.fullscreen}
        >
          <FlowDefs />

          <rect
            x={36}
            y={32}
            width={236}
            height={reindex() ? 418 : 266}
            rx={14}
            fill={toneWash("teal")}
            fill-opacity="0.28"
            stroke={toneStroke("teal")}
            stroke-width="1.8"
          />
          <text x={154} y={60} text-anchor="middle" fill={toneStroke("teal")} style={svgTextStyle(13, 700)}>
            共享全局 KV · 条目与权重示意
          </text>
          <text x={154} y={79} text-anchor="middle" fill="var(--color-soft)" style={svgTextStyle(11, 500)}>
            {`仅源层 L${s().ownerLayer} 写入 · 下游只读`}
          </text>
          <For each={reindex() ? [0, 1, 2, 3] : [0, 1]}>
            {(b) => {
              const by = 104 + b * 80
              const cand = reindex() && (b === 1 || b === 2)
              return (
                <g>
                  <rect
                    x={56}
                    y={by}
                    width={196}
                    height={64}
                    rx={9}
                    fill="var(--color-paper)"
                    stroke={cand ? toneStroke("orange") : "var(--color-line)"}
                    stroke-width={cand ? "1.8" : "1.2"}
                  />
                  <text
                    x={72}
                    y={by + 20}
                    fill={cand ? toneStroke("orange") : "var(--color-soft)"}
                    style={svgTextStyle(11, 700)}
                  >
                    {`数据块 B${b}${cand ? "（入选候选池）" : ""}`}
                  </text>
                  <VectorBar
                    x={70}
                    y={by + 30}
                    w={168}
                    h={20}
                    segments={5}
                    tailSegments={1}
                    tailTone="orange"
                    tone="teal"
                    dim={!cand}
                  />
                </g>
              )
            }}
          </For>

          <g
            class="cursor-pointer"
            opacity={rowOp("owner")}
            style={{ transition: "opacity 220ms ease" }}
            onClick={() => setFocusLayer(focusLayer() === "owner" ? "all" : "owner")}
          >
            <rect
              x={336}
              y={32}
              width={788}
              height={118}
              rx={12}
              fill="var(--color-paper)"
              stroke={toneStroke("teal")}
              stroke-width="1.6"
            />
            <text x={356} y={58} fill={toneStroke("teal")} style={svgTextStyle(13.5, 700)}>
              {`L${s().ownerLayer} · 源层（${reindex() ? "全量打分并生成候选池" : "计算全局 KV 和 Top-K"}）`}
            </text>
            <FlowWire d="M 336 92 L 274 92" tone="teal" label="写入 KV" labelX={305} labelY={84} />
            <ModuleBox
              x={360}
              y={72}
              w={196}
              h={56}
              title="全量索引扫描"
              subtitle={reindex() ? "按块取 Max 得分" : "对全部已完成条目打分"}
              tone="teal"
            />
            <FlowWire d="M 558 100 L 606 100" tone="orange" />
            <ModuleBox
              x={610}
              y={72}
              w={220}
              h={56}
              title={reindex() ? `块级候选池（上限 ${fmtComma(s().candidatePoolSize)}）` : "共享 Top-K 索引"}
              subtitle={reindex() ? "保留高分块 B1 与 B2 全部条目" : "直接传递给下游层"}
              tone="orange"
            />
            <FlowWire d="M 832 100 L 882 100" tone="blue" />
            <ModuleBox
              x={886}
              y={72}
              w={214}
              h={56}
              title={`本层 Top-${s().topK} 主注意力`}
              subtitle="条目 #2 占 70% · 条目 #4 占 30%"
              tone="blue"
            />
          </g>

          <FlowWire d="M 720 130 L 720 182" tone="orange" dashed />

          <Show when={reindex()}>
            <g
              class="cursor-pointer"
              opacity={rowOp("reindex")}
              style={{ transition: "opacity 220ms ease" }}
              onClick={() => setFocusLayer(focusLayer() === "reindex" ? "all" : "reindex")}
            >
              <rect
                x={336}
                y={184}
                width={788}
                height={118}
                rx={12}
                fill="var(--color-paper)"
                stroke={toneStroke("blue")}
                stroke-width="1.6"
              />
              <text x={356} y={210} fill={toneStroke("blue")} style={svgTextStyle(13.5, 700)}>
                {`L${s().reindexLayer} · Reindex 层（仅扫描候选池，跳过大部分历史）`}
              </text>
              <FlowWire d="M 274 244 L 356 244" tone="teal" dashed label="读 KV" labelX={305} labelY={236} />
              <ModuleBox
                x={360}
                y={224}
                w={216}
                h={56}
                title="独立索引 Q 重打分"
                subtitle="仅扫描候选块 B1 与 B2"
                tone="blue"
              />
              <FlowWire d="M 578 252 L 626 252" tone="orange" />
              <ModuleBox
                x={630}
                y={224}
                w={200}
                h={56}
                title={`Reindex Top-${s().topK}`}
                subtitle="从同块候选中新选出（#3、#5）"
                tone="orange"
              />
              <FlowWire d="M 832 252 L 882 252" tone="blue" />
              <ModuleBox
                x={886}
                y={224}
                w={214}
                h={56}
                title={`L${s().reindexLayer} 主 Q 注意力`}
                subtitle="条目 #3 占 88% · 条目 #5 占 12%"
                tone="blue"
              />
            </g>

            <FlowWire d="M 730 282 L 730 334" tone="orange" dashed />
          </Show>

          <g
            class="cursor-pointer"
            display={s().reuseLayer === null ? "none" : undefined}
            transform={reindex() ? undefined : "translate(0 -152)"}
            opacity={rowOp("reuse")}
            style={{ transition: "opacity 220ms ease" }}
            onClick={() => setFocusLayer(focusLayer() === "reuse" ? "all" : "reuse")}
          >
            <rect
              x={336}
              y={336}
              width={788}
              height={114}
              rx={12}
              fill="var(--color-paper)"
              stroke={toneStroke("orange")}
              stroke-width="1.6"
            />
            <text x={356} y={362} fill={toneStroke("orange")} style={svgTextStyle(13.5, 700)}>
              {`L${s().reuseLayer} · Reuse 复用层（零索引计算 · 同 KV 同 Top-K 算出不同权重）`}
            </text>
            <FlowWire d="M 274 394 L 356 394" tone="teal" dashed label="读 KV" labelX={305} labelY={386} />
            <ModuleBox
              x={360}
              y={376}
              w={216}
              h={54}
              title="零索引开销"
              subtitle={`直接沿用 L${s().reindexLayer ?? s().ownerLayer} Top-${s().topK}`}
              tone="slate"
            />
            <FlowWire d="M 578 403 L 882 403" tone="orange" />
            <ModuleBox
              x={886}
              y={376}
              w={214}
              h={54}
              title={`L${s().reuseLayer} 独立主 Q 注意力`}
              subtitle={reindex() ? "条目 #3 占 10% · 条目 #5 占 90%" : "条目 #2 占 10% · 条目 #4 占 90%"}
              tone="orange"
            />
          </g>
        </DiagramCanvas>
      </div>
    </div>
  )
}

/** 5. GQA Head Grouping Drill-Down */
function GroupingDrill(p: { spec: ArchSpec; fullscreen?: boolean }) {
  const [kvCount, setKvCount] = createSignal<1 | 2 | 4 | 8>(2)
  const queryCount = 8
  const pitch = 116
  const center = 530
  const groups = createMemo(() => {
    const count = kvCount()
    const size = queryCount / count
    return Array.from({ length: count }, (_, index) => ({
      index,
      cx: center + (index - (count - 1) / 2) * size * pitch,
      queries: Array.from({ length: size }, (_, offset) => index * size + offset),
    }))
  })

  return (
    <div class="relative flex min-h-0 flex-1 flex-col overflow-hidden">
      <div class="flex shrink-0 items-center justify-center border-b border-line-subtle bg-paper px-4 py-2">
        <div
          class={cn(segmented, "max-w-full max-md:grid max-md:grid-cols-2 max-md:[&>button]:px-1.5")}
          role="group"
          aria-label="切换 KV 头数对比"
        >
          {[
            { k: 8 as const, label: "MHA (8 KV · 100%)" },
            { k: 4 as const, label: "GQA (4 KV · 50%)" },
            { k: 2 as const, label: "GQA (2 KV · 25%)" },
            { k: 1 as const, label: "MQA (1 KV · 12.5%)" },
          ].map((opt) => (
            <button
              type="button"
              class={cn(segmentedItem, "px-3")}
              aria-pressed={pressed(kvCount() === opt.k)}
              onClick={() => setKvCount(opt.k)}
            >
              {opt.label}
            </button>
          ))}
        </div>
      </div>

      <div class="relative flex min-h-0 flex-1 flex-col overflow-hidden">
        <DiagramCanvas
          fitContent
          width={1060}
          height={360}
          label="MHA / GQA / MQA 头分组对比图"
          viewKey="drill-grouping"
          padding={16}
          maxFit={p.fullscreen ? 2.4 : 1.65}
          fullscreen={p.fullscreen}
        >
          <FlowDefs />
          <text x={center} y={32} text-anchor="middle" fill="var(--color-ink)" style={svgTextStyle(14, 700)}>
            示例 · 每组 {queryCount / kvCount()} 个 Q 头 · KV 缓存较 MHA 节省{" "}
            {(1 - kvCount() / queryCount) * 100}%
          </text>

          <For each={groups()}>
            {(group) => (
              <g data-kv-group={group.index}>
                <For each={group.queries}>
                  {(q) => {
                    const qx = center + (q - (queryCount - 1) / 2) * pitch
                    return (
                      <g>
                        <VectorBar
                          x={qx - 40}
                          y={66}
                          w={80}
                          h={24}
                          segments={4}
                          tone="blue"
                          topTex={`Q_${q}`}
                        />
                        <path
                          data-query-head={q}
                          d={`M ${qx} 94 C ${qx} 145, ${group.cx} 145, ${group.cx} 196`}
                          fill="none"
                          stroke={toneStroke(group.index % 2 === 0 ? "blue" : "teal")}
                          stroke-width="var(--stroke-wire)"
                          stroke-opacity="0.75"
                        />
                      </g>
                    )
                  }}
                </For>
                <rect
                  x={group.cx - 50}
                  y={200}
                  width={100}
                  height={76}
                  rx={6}
                  fill={toneWash("teal")}
                  fill-opacity="0.35"
                  stroke={toneStroke("teal")}
                  stroke-width="var(--stroke-node)"
                />
                <SvgMath
                  x={group.cx}
                  y={222}
                  w={100}
                  tex={`K_${group.index},\\; V_${group.index}`}
                  color="var(--color-ink)"
                  size={13.5}
                />
                <VectorBar x={group.cx - 40} y={240} w={80} h={22} segments={6} tone="teal" />
              </g>
            )}
          </For>

          <SvgMath
            x={530}
            y={324}
            w={780}
            tex={`\\text{当前参考模型配置：}\\; ${p.spec.qHeads}\\text{ Q 头} \\;/\\; ${p.spec.kvHeads}\\text{ KV 头}\\quad(d_h = ${p.spec.headDim})`}
            color="var(--color-soft)"
            size={13}
          />
        </DiagramCanvas>
      </div>
    </div>
  )
}

const DRILL_TITLES: Record<DrillId, { title: string; subtitle: string }> = {
  compressor: {
    title: "重叠压缩器 · 门控池化与重叠窗口",
    subtitle: "以步长 4 滑动，结合前组 4 Token 与本组 4 Token 联合门控池化，避免切块边界割裂语义",
  },
  indexer: {
    title: "轻量稀疏 Indexer · Top-K 筛选",
    subtitle: "独立低维 ReLU 索引头对压缩条目打分，主注意力仅读取命中条目",
  },
  absorb: {
    title: "MLA 矩阵吸收 · Prefill 展开与 Decode 吸收对比",
    subtitle: "Decode 阶段将上投影矩阵吸收到 Q 侧，直读低秩 Latent 而不展开多头 KV",
  },
  crosslayer: {
    title: "CSA2 跨层共享 KV 与块级候选池",
    subtitle: "源层写一次全局 KV 并生成块级候选池，下游层 Reindex 或零索引直接复用",
  },
  grouping: {
    title: "GQA 头分组共享 KV",
    subtitle: "多个独立 Q 头共享同一份 KV 缓存，在保留多头表达能力的同时成倍降低显存带宽",
  },
  "rope-geom": {
    title: "RoPE 二维平面旋转几何",
    subtitle: "同时平移 Q 与 K 的绝对位置，观察相对夹角与点积保持严格不变",
  },
  "swa-ring": {
    title: "SWA Ring Buffer 覆写与 Attention Sink",
    subtitle: "定长 Slot 循环覆写最旧 Token，可学习 Sink 在 Softmax 分母中吸收多余权重",
  },
  "block-cmp": {
    title: "MSA 与 QSA 块级稀疏对比",
    subtitle: "比较块内取最大值（MSA）与单块压缩索引 Key（QSA）两种块级筛选策略",
  },
  "delta-decay": {
    title: "GDN 标量衰减与 KDA 逐通道衰减",
    subtitle: "比较全矩阵统一衰减与按通道控制历史保留率的差异",
  },
}

export function DrillDiagramView(p: {
  dims: Dimensions
  drill: DrillId
  spec: ArchSpec
  phase: Phase
  onPhaseChange: (ph: Phase) => void
  fullscreen?: boolean
  hideHeader?: boolean
  onBack: () => void
}) {
  const meta = () => DRILL_TITLES[p.drill]
  return (
    <div class="flex min-h-0 flex-1 flex-col overflow-hidden">
      <Show when={!p.hideHeader}>
        <div class="flex shrink-0 flex-wrap items-center justify-between gap-2 border-b border-line-subtle bg-paper px-4 py-2.5">
          <div class="flex items-center gap-3">
            <button type="button" class={cn(button, "h-8 px-2.5")} onClick={p.onBack}>
              <Icon name="back" />
              <span>返回主架构图</span>
            </button>
            <div>
              <h3 class="text-ui font-bold text-ink">{meta().title}</h3>
              <p class="text-caption text-soft">{meta().subtitle}</p>
            </div>
          </div>
        </div>
      </Show>

      <div class="relative flex min-h-0 flex-1 flex-col overflow-hidden">
        <Switch>
          <Match when={p.drill === "compressor"}>
            <CompressorDrill dims={p.dims} spec={p.spec} fullscreen={p.fullscreen} />
          </Match>
          <Match when={p.drill === "absorb"}>
            <AbsorbDrill
              dims={p.dims}
              spec={p.spec}
              phase={p.phase}
              onPhaseChange={p.onPhaseChange}
              fullscreen={p.fullscreen}
            />
          </Match>
          <Match when={p.drill === "indexer"}>
            <IndexerDrill dims={p.dims} spec={p.spec} fullscreen={p.fullscreen} />
          </Match>
          <Match when={p.drill === "crosslayer"}>
            <CrossLayerDrill spec={p.spec} fullscreen={p.fullscreen} />
          </Match>
          <Match when={p.drill === "grouping"}>
            <GroupingDrill spec={p.spec} fullscreen={p.fullscreen} />
          </Match>
          <Match when={true}>
            <ExtendedDrillContent drill={p.drill} spec={p.spec} fullscreen={p.fullscreen} />
          </Match>
        </Switch>
      </div>
    </div>
  )
}
