import { ffnPlan, latentSymbols } from "../domain/mechanisms/ffn"
import { attnRes, inLoop, range, type Model, type Layer } from "../domain/model"
import { SignalBars } from "./Projections"
import { residualSources } from "../domain/regions"
import { Add, MathLabel, Matrix, Summation, Wire } from "./Glyphs"

type Props = { m: Model; l: Layer }

function Norm(p: { x: number; y: number }) {
  return (
    <g transform={`translate(${p.x} ${p.y})`}>
      <ellipse rx="48" ry="19" class="normShape" />
      <text class="mid" y="5">
        RMSNorm
      </text>
    </g>
  )
}

// Shared with the layer and module drawings. The router sees the full-width input.
export function LatentExperts(p: Props & { selected?: number[]; expert?: number }) {
  const { m, l } = p
  const plan = ffnPlan(m, l)
  return (
    <g class="moe" color="var(--accent)" data-mechanism="latent">
      <text class="layerNumber" x="25" y="79">
        {m.dim}
      </text>
      <Wire d="M49 74H93" />
      <path class="shape" d="M94 49L138 62V86L94 99Z M447 62L491 49V99L447 86Z" />
      <MathLabel x={116} y={75} width={44} tex={latentSymbols["latent-in"]} />
      <MathLabel x={469} y={75} width={44} tex={latentSymbols["latent-out"]} />
      <text class="caption" x="116" y="115">
        降维
      </text>
      <text class="caption" x="469" y="115">
        升维
      </text>
      <Wire d="M138 74H164" />
      <path class="wire" d="M65 74V24H206V48" stroke-dasharray="4 3" marker-end="url(#arr)" />
      <text class="mid" x="100" y="17">
        Router
      </text>
      <text class="mid" x="206" y="17">
        {l.experts} 选 {l.top}
      </text>
      <circle cx="65" cy="74" r="3" fill="currentColor" />
      {range(l.top).map((i) => (
        <rect
          x={166 + (80 * i) / l.top}
          y="53"
          width={80 / l.top - 1}
          height="42"
          rx="1"
          fill={p.expert !== undefined && p.selected?.[i] === p.expert ? "var(--accent)" : "var(--mark)"}
        />
      ))}
      <text class="layerNumber" x="206" y="115">
        {plan.width}
      </text>
      <Wire d="M246 74H270" />
      <Summation x={287} y={74} />
      {plan.preUpNorm ? (
        <>
          <Wire d="M303 74H326" />
          <Norm x={375} y={74} />
          <Wire d="M423 74H446" />
        </>
      ) : (
        <Wire d="M303 74H446" />
      )}
      {l.shared ? (
        <>
          <Wire d="M491 74H527" />
          <path class="wire" d="M65 74V134H225" />
          <Wire d="M383 134H543V90" />
          <text
            class="mid"
            x="304"
            y="139"
            fill={p.expert !== undefined && p.expert >= l.experts ? "var(--accent)" : "var(--color-soft)"}
          >
            {l.shared} 共享专家 · {m.dim}
          </text>
          <Add x={543} y={74} />
        </>
      ) : (
        <Wire d="M491 74H558" />
      )}
      {plan.postNorm ? (
        <>
          <Wire d="M558 74H580" />
          <SignalBars x={583} y={74} scale={0.55} normalized />
          <text class="caption" x="590" y="115">
            RMSNorm
          </text>
        </>
      ) : (
        <Wire d="M558 74H619" />
      )}
    </g>
  )
}

export function DepthResidual(p: Props & { ffn?: boolean; write?: boolean }) {
  const ffn = !!p.ffn
  const nodes = residualSources(p.m, p.l, ffn)
  const isNew = attnRes(p.m, p.l, ffn).boundary
  if (p.write)
    return (
      <g class="mhc" color="var(--accent)">
        {isNew ? (
          <>
            <text class="mid" x="115" y="39">
              {p.l.index ? "上一块完整前缀" : "原始嵌入"}
            </text>
            <Wire d="M185 34H400" />
            <text class="mid" x="474" y="39">
              存入历史块
            </text>
            <text class="mid" x="115" y="114">
              Attention 输出
            </text>
            <Wire d="M185 109H400" />
            <text class="mid" x="474" y="114">
              新块前缀
            </text>
          </>
        ) : (
          <>
            <text class="mid" x="115" y="42">
              当前块前缀
            </text>
            <text class="mid" x="115" y="117">
              {ffn ? "FFN" : "Attention"} 输出
            </text>
            <Wire d="M183 37H301V57" />
            <Wire d="M183 112H301V91" />
            <Add x={301} y={74} />
            <Wire d="M318 74H437" />
            <text class="mid" x="504" y="79">
              更新后前缀
            </text>
          </>
        )}
      </g>
    )
  return (
    <g data-mechanism="depth" class="mhc">
      {nodes.map((name, i) => {
        const y = nodes.length === 1 ? 74 : 10 + (i * 128) / (nodes.length - 1)
        return (
          <g>
            <text x="140" text-anchor="end" y={y + 5}>
              {name}
            </text>
            <rect
              x="153"
              y={y - 5}
              width="70"
              height="10"
              rx="1"
              fill={i === nodes.length - 1 ? "var(--color-mech-attn-mark)" : "var(--color-mech-mhc-pale)"}
            />
            <path
              d={`M223 ${y}C296 ${y} 287 74 ${nodes.length === 1 ? 432 : 348} 74`}
              fill="none"
              stroke={i === nodes.length - 1 ? "var(--color-mech-attn)" : "var(--color-mech-mhc-mark)"}
              stroke-width="1.7"
            />
          </g>
        )
      })}
      {nodes.length > 1 && (
        <>
          <text x="366" y="32" class="mid">
            深度 Softmax
          </text>
          <Wire d="M366 40V53" />
          <Summation x={366} y={74} />
          <Wire d="M382 74H432" />
          <text x="366" y="127" class="caption">
            加权读出
          </text>
        </>
      )}
      <Norm x={483} y={74} />
      <Wire d="M531 74H617" />
    </g>
  )
}

export function SparseBanks(p: Props & { second: boolean }) {
  const { l, m } = p
  const local = l.selection === l.index
  return (
    <g class="csa">
      {p.second ? (
        <>
          <text class="mid" x="73" y="79">
            本轮输入
          </text>
          <Wire d="M119 74H161V34H210" />
          <Wire d="M161 74V113H210" />
          <MathLabel x={171} y={16} tex="Q_2" />
          <MathLabel x={165} y={134} tex="Q_2,KV_2" />
          <rect
            x="213"
            y="8"
            width="162"
            height="52"
            rx="5"
            fill="var(--color-mech-mhc-wash)"
            stroke="var(--color-mech-mhc-pale)"
          />
          <text class="mid" x="294" y="29">
            首轮 L{l.index} KV
          </text>
          <text class="caption" x="294" y="49">
            沿用 Top-K 位置
          </text>
          <rect x="213" y="87" width="162" height="52" rx="5" class="shape" />
          <text class="mid" x="294" y="118">
            本轮 SWA {m.loop!.window}
          </text>
          <Wire d="M375 34H410V63H439" />
          <Wire d="M375 113H410V87H439" />
          <text x="499" y="79" class="mid">
            联合 Softmax
          </text>
          <Wire d="M556 74H618" />
        </>
      ) : (
        <>
          <text x="85" y="40" class="mid">
            {local ? "本层 Indexer" : `复用 L${l.selection} 索引`}
          </text>
          <text class="caption" x="85" y="61">
            Top-{m.budget}
          </text>
          <Wire d="M160 42H215V67H260" />
          <text x="85" y="115" class="mid">
            L{l.index} 的 Q 与 KV
          </text>
          <Wire d="M161 110H215V84H260" />
          <Matrix
            x={266}
            y={48}
            rows={6}
            cols={10}
            size={9}
            fill={(i, j) =>
              j <= i + 4 && (i + j) % 3 ? "var(--color-mech-attn-mark)" : "var(--color-matrix-empty)"
            }
          />
          <Wire d="M356 74H416" />
          <text x="499" y="79" class="mid">
            稀疏注意力
          </text>
          <Wire d="M563 74H618" />
          {inLoop(m, l) && (
            <>
              <path
                d="M311 103V129H393"
                fill="none"
                stroke="var(--color-mech-mhc-mark)"
                stroke-dasharray="4 3"
                stroke-width="1.7"
                marker-end="url(#arr)"
              />
              <text class="mid" fill="var(--color-mech-mhc)" x="494" y="134">
                保存 KV 与位置
              </text>
            </>
          )}
        </>
      )}
    </g>
  )
}
