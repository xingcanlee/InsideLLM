import { attentionPlan } from "../domain/mechanisms/attention"
import { LatentExperts } from "./MixingFigures"
import { FlashPath, Sigmoid } from "./FlashPath"
import { ffnPlan } from "../domain/mechanisms/ffn"
import { range } from "../domain/model"
import type { View } from "../controller"
import { PickRegion, Add, MathLabel, Matrix, Wire, Summation } from "./Glyphs"
import { DensePath, Weight, SignalBars, ScoreBars } from "./Projections"

// Reusable 620 by 148 computational paths. Both the layer and the module
// canvas use the same coordinates and the same layer facts.
export function TokenTable(p: {
  x: number
  y: number
  cols: number
  rows: number
  size?: number
  selected?: number
}) {
  return (
    <Matrix
      {...p}
      size={p.size ?? 7}
      fill={(r, c) =>
        r === p.selected ? "var(--accent)" : (r * 7 + c * 5) % 9 < 3 ? "var(--mark)" : "var(--pale)"
      }
    />
  )
}

export function MemoryPath(p: View & { interactive?: boolean }) {
  if (p.ctx.l.ple)
    return (
      <>
        {[2, 3].map((n, i) => (
          <g transform={`translate(0 ${35 + i * 72})`}>
            <text class="mid" x="43" y="5">
              {n}-gram
            </text>
            <Wire d="M80 0H104" />
            <TokenTable x={108} y={-18} rows={5} cols={p.ctx.m.gated!.heads} selected={i + 1} />
            <Wire d={`M167 0H182V${i ? -36 : 36}H203`} />
          </g>
        ))}
        <Weight x={226} y={71} rows={6} cols={5} label="W_{kv}" />
        <Wire d="M248 71H295" />
        <Sigmoid x={321} y={71} />
        <text class="caption" x="321" y="120">
          Gate
        </text>
        <Wire d="M350 71H410" />
        <Wire d="M376 71V18H552V53" />
        <SignalBars x={418} y={71} />
        <text class="caption" x="449" y="120">
          Conv1d
        </text>
        <Wire d="M484 71H535" />
        <Add x={552} y={71} />
        <Wire d="M569 71H619" />
      </>
    )

  const { m } = p.ctx,
    mem = m.memory!
  return (
    <>
      {range(mem.max - 1).map((i) => (
        <g transform={`translate(0 ${36 + 36 * i})`}>
          <text class="caption" x="41" y="5">
            {i + 2}-gram
          </text>
          <Matrix
            x={78}
            y={-6}
            cols={mem.heads}
            rows={1}
            size={11}
            fill={(_, j) => (j === (p.c.route.token + 3 * i) % mem.heads ? "var(--accent)" : "var(--pale)")}
          />
          <path class="wire" d={`M169 0Q193 0 193 ${36 - 36 * i}`} />
          {p.interactive && (
            <PickRegion
              x={0}
              y={-17}
              w={174}
              h={34}
              name={`${i + 2}-gram`}
              selected={i === p.c.route.gram}
              pick={() => p.c.show("memory", { gram: i, tab: 0 })}
            />
          )}
        </g>
      ))}
      <Wire d="M193 72H212" />
      <TokenTable x={216} y={36} cols={7} rows={9} size={8} selected={p.c.route.gram + 2} />
      <text x="244" y="132" class="caption">
        Lookup
      </text>
      <Wire d="M275 72H307" />
      <Weight x={335} y={72} rows={8} cols={6} label="W_{kv}" />
      <Wire d="M358 72H380V40H404" />
      <Wire d="M380 72V110H404" />
      <Matrix
        x={408}
        y={22}
        rows={4}
        cols={5}
        size={9}
        fill={(r) => (r === p.c.route.stream ? "var(--accent)" : "var(--pale)")}
      />
      <Matrix x={408} y={105} rows={1} cols={5} size={9} fill={() => "var(--mark)"} />
      <MathLabel x={431} y={76} tex="K_j" />
      <MathLabel x={430} y={131} tex="V" />
      <Wire d="M455 40H485" />
      <Sigmoid x={514} y={40} />
      <MathLabel x={510} y={11} tex={m.hy4 ? "g_j" : "w_q w_k"} />
      <MathLabel x={513} y={75} tex={p.c.route.mask ? (m.hy4 ? "g_j+s_j" : "g_j") : "0"} />
      <Wire d="M541 40H579V91" />
      <Wire d="M455 110H561" />
      <Add x={579} y={110} times />
      <Wire d="M595 110H618" />
    </>
  )
}

export function AttentionMask(p: { x: number; y: number; sparse?: boolean; all?: boolean; draft?: boolean }) {
  return (
    <Matrix
      x={p.x}
      y={p.y}
      cols={9}
      rows={6}
      size={7}
      fill={(r, c) => {
        const visible = p.draft || (c <= r + 3 && (p.all || (p.sparse ? (r * 3 + c * 7) % 10 < 4 : c >= r)))
        return visible ? "var(--mark)" : "var(--color-matrix-empty)"
      }}
    />
  )
}
export function SparsePath(p: View & { interactive?: boolean }) {
  const { attention: a } = p.ctx.l
  if (a === "GDN" || a === "KDA")
    return (
      <>
        <Wire d="M0 74H52" />
        <SignalBars x={57} y={74} />
        <text class="caption" x="88" y="125">
          Conv1d
        </text>
        <Wire d="M122 74H195" />
        <Matrix
          x={200}
          y={46}
          size={9}
          rows={6}
          cols={9}
          fill={(i, j) => (i === j ? "var(--mark)" : "var(--pale)")}
        />
        <MathLabel x={240} y={126} tex="S_{t-1}" />
        <Wire d="M285 74H342" />
        <text class="mid" x="381" y="79">
          Delta
        </text>
        <Wire d="M418 74H475" />
        <Matrix
          x={480}
          y={46}
          size={9}
          rows={6}
          cols={9}
          fill={(i, j) => ((i + j) % 4 ? "var(--pale)" : "var(--mark)")}
        />
        <MathLabel x={520} y={126} tex="S_t" />
        <Wire d="M564 74H619" />
      </>
    )
  if (a === "QSA" || a === "MSA") {
    const { m } = p.ctx
    return (
      <>
        <Wire d="M0 74H45" />
        <Weight x={72} y={74} rows={6} cols={6} label="W_I" />
        <Wire d="M96 74H157" />
        <TokenTable x={162} y={51} rows={6} cols={9} size={8} selected={3} />
        <text class="caption" x="198" y="124">
          {a === "MSA" ? "Block max" : "Compress"} · {m.blockSize}
        </text>
        <Wire d="M236 74H291" />
        <ScoreBars x={299} y={98} top={4} />
        <text class="caption" x="343" y="124">
          Top-{attentionPlan(m, p.ctx.l).blocks}
        </text>
        <Wire d="M392 74H449" />
        <AttentionMask x={455} y={52} sparse />
        <text class="caption" x="486" y="124">
          {a === "QSA" ? "GQA + Gate" : "GQA"}
        </text>
        <Wire d="M522 74H619" />
        <Wire d="M20 74V17H486V47" />
        <text x="252" y="36" class="caption">
          Q / K / V
        </text>
      </>
    )
  }

  const { m, l } = p.ctx
  const windowOnly = l.attention === "SWA",
    all = l.attention === "HCA"
  const indexed = !windowOnly
  const prefill = l.draft && p.ctx.phase === "prefill"
  if (prefill) return <CachePath {...p} />
  if (m.hy4) return <GatedMLAPath {...p} />
  if (m.flash) return <FlashPath {...p} />
  return (
    <>
      <path d="M0 74H23V31H45M23 74V105H45" class="wire" />
      <Weight x={66} y={31} rows={4} cols={5} label="W_Q" />
      <Weight x={66} y={105} rows={4} cols={5} label="W_{kv}" />
      <Wire d="M87 31H123" />
      <Wire d="M87 105H123" />
      <text x="154" y="36" class="mid">
        RoPE
      </text>
      <text x="154" y="110" class="mid">
        RoPE
      </text>
      <Wire d="M182 31H454" />
      <MathLabel x={337} y={16} tex={`Q\\in\\mathbb R^{${m.heads}\\times ${m.width}}`} />
      <Wire d="M182 105H224" />
      <g opacity={indexed && p.interactive && p.c.route.path === 1 ? 0.48 : 1}>
        <AttentionMask x={229} y={80} draft={l.draft} />
      </g>
      <text class="caption" x="260" y="141">
        {l.draft ? "Draft" : `SWA ${m.window}`}
      </text>
      {windowOnly ? (
        <>
          <Wire d="M295 101H365C405 101 416 91 454 91" />
          <MathLabel x={363} y={81} tex={l.draft ? `W+${m.spark!.block}` : "W"} />
        </>
      ) : (
        <>
          <path class="wire" d="M295 101H308V49H440Q448 49 454 74" />
          <path class="wire" d="M23 74H99V63H331V101H344" stroke-dasharray="4 3" />
          <g opacity={p.interactive && p.c.route.path === 0 ? 0.48 : 1}>
            <AttentionMask x={347} y={80} sparse={!all} all={all} />
          </g>
          <text class="caption" x="379" y="141">
            {all ? `Stride ${l.ratio}` : `Top-${m.budget}`}
          </text>
          <text x="384" y="71" class="caption">
            {`Compress ${l.ratio}`}
          </text>
          <Wire d="M413 101H431Q442 101 454 94" />
        </>
      )}
      <path class="shape" d="M459 22H518V114H459Z" />
      <Matrix
        x={468}
        y={37}
        rows={8}
        cols={5}
        size={8}
        fill={(r, c) => (c === (r * 7) % 5 ? "var(--accent)" : (r + c) % 3 ? "var(--pale)" : "var(--mark)")}
      />
      <text x="488" y="137" class="caption">
        Attention
      </text>
      {!windowOnly && p.interactive && (
        <>
          <PickRegion
            x={215}
            y={75}
            w={86}
            h={72}
            name="SWA"
            selected={p.c.route.path === 0}
            pick={() => p.c.show("attn", { path: 0, tab: 0 })}
          />
          <PickRegion
            x={332}
            y={74}
            w={97}
            h={73}
            name={all ? "压缩 KV" : "Top-K"}
            selected={p.c.route.path === 1}
            pick={() => p.c.show("attn", { path: 1, tab: 0 })}
          />
        </>
      )}
      <Wire d="M519 74H554" />
      <Weight x={578} y={74} rows={6} cols={5} label="W_O" />
      <path class="wire" d="M597 74H620" />
    </>
  )
}

export function ExpertPath(p: View) {
  const { l } = p.ctx
  if (!l.experts)
    return (
      <g transform="translate(-230 -41) scale(.8)">
        <DensePath {...p} />
      </g>
    )
  const plan = ffnPlan(p.ctx.m, l)
  if (plan.kind === "latent")
    return <LatentExperts m={p.ctx.m} l={l} selected={p.c.selected()} expert={p.c.route.expert} />
  const count = l.top
  const bottom = l.shared ? 99 : 119
  const lane = (bottom - 15) / count
  return (
    <>
      <path class="wire" d="M0 74H38" />
      <Weight x={62} y={74} rows={8} cols={5} label="W_r" />
      <Wire d="M85 74H110" />
      <ScoreBars x={115} y={94} top={l.hash ? undefined : count} />
      <text class="caption" x="158" y="116">
        {p.ctx.m.router === "sqrtsoftplus"
          ? "Sqrt-Softplus"
          : p.ctx.m.router === "sigmoid"
            ? "Sigmoid"
            : "Router"}
      </text>
      <Wire d="M209 74H235" />
      <path class="shape" d="M238 41L302 58V90L238 107Z" />
      <text class="mid" x="266" y="79">
        {l.hash ? "Hash" : "Top-K"}
      </text>
      {range(count).map((j) => {
        const y = 15 + (j + 0.5) * lane
        const active = () => p.c.selected()[j] === p.c.route.expert
        return (
          <g>
            <path
              d={`M302 74C329 74 318 ${y} 350 ${y}M449 ${y}C491 ${y} 478 74 510 74`}
              stroke={active() ? "var(--accent)" : "var(--mark)"}
              fill="none"
              stroke-width={active() ? 2 : 1.1}
            />
            {range(3).map((i) => (
              <rect
                x={350 + i * 34}
                y={y - lane * 0.34}
                height={lane * 0.68}
                width={30}
                fill={active() ? "var(--accent)" : i === 1 ? "var(--pale)" : "var(--wash)"}
                stroke={active() ? "var(--accent)" : "var(--mark)"}
                stroke-width={active() ? 1 : 0.75}
              />
            ))}
          </g>
        )
      })}
      <Summation x={524} y={74} />
      <text x="524" y="41" class="caption">
        {l.top} / {l.experts}
      </text>
      {l.shared > 0 ? (
        <>
          <path class="wire" d="M19 74V132H349" />
          <rect
            x="349"
            y="119"
            height="25"
            width="104"
            rx="3"
            fill={p.c.route.expert >= l.experts ? "var(--accent)" : "var(--wash)"}
            stroke="var(--mark)"
            stroke-width="1.3"
          />
          <text
            x="401"
            y="137"
            class="mid"
            fill={p.c.route.expert >= l.experts ? "var(--color-primary-fg)" : "var(--accent)"}
          >
            {l.shared > 1 ? `Shared · ${l.shared}` : "Shared"}
          </text>
          <Wire d="M453 132H586V91" />
          <Wire d="M540 74H569" />
          <Add x={586} y={74} />
          <path d="M602 74H620" class="wire" />
        </>
      ) : (
        <path d="M540 74H620" class="wire" />
      )}
      <text x="399" y={bottom + 14} class="caption">
        {plan.limit ? `${plan.activation} · 限幅 ${plan.limit}` : plan.activation}
      </text>
    </>
  )
}

export function TapPath(p: View) {
  const { m } = p.ctx
  return (
    <>
      {m.spark!.targets.map((layer, i) => (
        <g transform={`translate(0 ${30 + 43 * i})`}>
          <text class="mid" x="30" y="5">
            L{layer}
          </text>
          {range(m.streams).map((j) => (
            <path d={`M61 ${j * 6 - 9}H131Q161 ${j * 6 - 9} 178 0H215`} class="wire" />
          ))}
          <Matrix x={215} y={-5} rows={1} cols={6} size={10} fill={() => "var(--mark)"} />
          <path class="wire" d={`M278 0Q312 0 321 ${(1 - i) * 28}`} />
        </g>
      ))}
      <text x="167" y="144" class="caption">
        Mean
      </text>
      <Matrix
        x={323}
        y={40}
        cols={6}
        rows={9}
        size={8}
        fill={(r) => (r < 3 ? "var(--mark)" : r < 6 ? "var(--pale)" : "var(--accent)")}
      />
      <text class="caption" x="346" y="134">
        Concat
      </text>
      <Wire d="M375 74H417" />
      <Weight x={443} y={74} rows={9} cols={5} label="W" />
      <Wire d="M464 74H528" />
      <SignalBars x={538} y={74} normalized />
      <text class="caption" x="567" y="119">
        RMSNorm
      </text>
    </>
  )
}

export function CachePath(p: View) {
  return (
    <>
      <MathLabel x={54} y={74} width={88} tex={"x_{\\mathrm{main}}"} />
      <Wire d="M102 74H143" />
      <Weight x={175} y={74} rows={6} cols={7} label="W_{kv}" />
      <Wire d="M206 74H220" />
      <SignalBars x={223} y={74} normalized scale={0.55} />
      <text class="caption" x="239" y="110">
        Norm
      </text>
      <Wire d="M256 74H271" />
      <text class="mid" x="300" y="79">
        RoPE
      </text>
      <Wire d="M335 74H400" />
      <TokenTable x={409} y={37} rows={8} cols={19} size={9} selected={6} />
      <text class="caption" x="494" y="132">
        DS{p.ctx.l.index} · KV cache · {p.ctx.m.window}
      </text>
    </>
  )
}

export function DraftHead(_p: View) {
  return (
    <>
      <SignalBars x={18} y={36} normalized scale={0.8} />
      <text class="caption" x="48" y="73">
        Norm
      </text>
      <Wire d="M70 36H137" />
      <Weight x={164} y={36} rows={5} cols={6} label="W_{lm}" />
      <Wire d="M190 36H366" />
      <MathLabel x={276} y={19} tex={"\\ell_i"} />
      <MathLabel x={48} y={113} tex="t_{i-1}" />
      <Wire d="M78 113H131" />
      <Matrix
        x={138}
        y={96}
        rows={4}
        cols={7}
        size={8}
        fill={(i, j) => ((i * 3 + j) % 4 ? "var(--pale)" : "var(--mark)")}
      />
      <Wire d="M197 113H246" />
      <text class="mid" x="303" y="118">
        Markov
      </text>
      <Wire d="M350 113H383V54" />
      <Add x={383} y={36} />
      <Wire d="M400 36H476" />
      <text x="542" y="40" class="mid">
        Sample
      </text>
      <path d="M216 113V140H448V108H461M3 36V82H448V108" class="wire" stroke-dasharray="4 3" />
      <MathLabel x={479} y={108} tex="W_c" />
      <Wire d="M500 108H520" />
      <Sigmoid x={548} y={108} />
      <text x="548" y="141" class="caption">
        Confidence
      </text>
    </>
  )
}

function GatedMLAPath(p: View & { interactive?: boolean }) {
  const { m, l } = p.ctx
  const pool = m.hy4!.flash,
    window = l.attention === "SWA",
    reuse = l.selection !== null && l.selection !== l.index
  const selector = window
    ? `SWA ${m.window}`
    : pool
      ? "IndexPool"
      : reuse
        ? `Top-K · L${l.selection}`
        : "Indexer"
  return (
    <g data-mechanism="gated-mla">
      <path class="wire" d="M0 74H25V33H61M25 74V110H61" />
      <Weight x={84} y={33} rows={4} cols={5} label="W_{qa}" />
      <Weight x={84} y={110} rows={4} cols={5} label="W_{kv}" />
      <Wire d="M105 33H133" />
      <Wire d="M105 110H133" />
      <text class="mid" x="181" y="38">
        Q latent
      </text>
      <text class="mid" x="181" y="115">
        KV latent
      </text>
      <Wire d="M225 33H365V49" />
      <Wire d="M225 110H365V96" />
      <text class="caption" x="276" y="23">
        RoPE
      </text>
      <text class="caption" x="276" y="134">
        RoPE
      </text>
      {!reuse && !window && <Wire d="M181 46V73H211" dashed />}
      <text class="mid" x="264" y="78">
        {selector}
      </text>
      <Wire d="M314 73H332" dashed />
      <AttentionMask x={336} y={52} sparse={!window} />
      <Wire d="M399 73H445" />
      <Add x={463} y={73} times />
      <path class="wire" d="M25 33V5H463V11" />
      <Sigmoid x={463} y={31} />
      <Wire d="M463 48V55" />
      <text x="463" y="112" class="caption">
        Gate
      </text>
      <Wire d="M480 73H514" />
      <Weight x={537} y={73} rows={5} cols={5} label="W_o" />
      {pool ? (
        <>
          <Wire d="M559 73H576" />
          <SignalBars x={579} y={73} normalized scale={0.6} />
          <text class="caption" x="585" y="133">
            RMSNorm
          </text>
        </>
      ) : (
        <Wire d="M559 73H619" />
      )}
      {p.interactive && !window && (
        <>
          <PickRegion
            x={52}
            y={10}
            w={169}
            h={132}
            name="MLA Latent"
            selected={p.c.route.path === 0}
            pick={() => p.c.show("attn", { path: 0, tab: 0 })}
          />
          <PickRegion
            x={211}
            y={51}
            w={103}
            h={43}
            name={selector}
            selected={p.c.route.path === 1}
            pick={() => p.c.show("attn", { path: 1, tab: 0 })}
          />
        </>
      )}
    </g>
  )
}
