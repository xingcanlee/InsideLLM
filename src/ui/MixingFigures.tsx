import { attnRes, inLoop, range, type Model, type Layer } from "../domain/model"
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
  return (
    <g class="moe" color="var(--accent)" data-mechanism="latent">
      <text class="layerNumber" x="32" y="81">
        {m.dim}
      </text>
      <Wire d="M59 76H109" />
      <path class="shape" d="M111 49L163 63V89L111 103Z M440 63L492 49V103L440 89Z" />
      <text class="caption" x="137" y="118">
        降维
      </text>
      <text class="caption" x="466" y="118">
        升维
      </text>
      <Wire d="M163 76H198" />
      <path class="wire" d="M82 76V20H245V49" stroke-dasharray="4 3" marker-end="url(#arr)" />
      <text class="mid" x="161" y="15">
        Router
      </text>
      <text class="mid" x="334" y="25">
        {l.experts} 选 {l.top}
      </text>
      <circle cx="82" cy="76" r="3" fill="currentColor" />
      {range(l.top).map((i) => (
        <rect
          x={201 + (92 * i) / l.top}
          y="55"
          width={92 / l.top - 1.4}
          height="42"
          rx="1"
          fill={p.expert !== undefined && p.selected?.[i] === p.expert ? "var(--accent)" : "var(--mark)"}
        />
      ))}
      <text class="layerNumber" x="247" y="115">
        {m.kimi!.latent}
      </text>
      <Wire d="M295 76H307" />
      <Summation x={324} y={76} />
      <Norm x={390} y={76} />
      <Wire d="M492 76H535" />
      <path class="wire" d="M82 76V137H300M465 137H551V93" marker-end="url(#arr)" />
      <text
        class="mid"
        x="382"
        y="142"
        fill={p.expert !== undefined && p.expert >= l.experts ? "var(--accent)" : "#52657b"}
      >
        {l.shared} 共享专家 · {m.dim}
      </text>
      <Add x={551} y={76} />
      <Wire d="M567 76H619" />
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
            <text class="mid" x="78" y={y + 5}>
              {name}
            </text>
            <rect
              x="153"
              y={y - 5}
              width="70"
              height="10"
              rx="1"
              fill={i === nodes.length - 1 ? "#638bdb" : "#74bfaf"}
            />
            <path
              d={`M223 ${y}C296 ${y} 287 74 ${nodes.length === 1 ? 432 : 348} 74`}
              fill="none"
              stroke={i === nodes.length - 1 ? "#416ac4" : "#168777"}
              stroke-width="1.7"
            />
          </g>
        )
      })}
      {nodes.length > 1 && (
        <>
          <text x="366" y="21" class="mid">
            深度 Softmax
          </text>
          <Wire d="M366 29V56" />
          <Summation x={366} y={74} />
          <Wire d="M382 74H432" />
          <text x="375" y="127" class="caption">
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
          <rect x="213" y="8" width="162" height="52" rx="5" fill="#ecf9f6" stroke="#93cfbf" />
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
            fill={(i, j) => (j <= i + 4 && (i + j) % 3 ? "#487cc7" : "#dce8f7")}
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
                stroke="#13877d"
                stroke-dasharray="4 3"
                stroke-width="1.7"
                marker-end="url(#arr)"
              />
              <text class="mid" fill="#0b746a" x="494" y="134">
                保存 KV 与位置
              </text>
            </>
          )}
        </>
      )}
    </g>
  )
}
