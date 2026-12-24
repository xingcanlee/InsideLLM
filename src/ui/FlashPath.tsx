import type { View } from "../controller"
import { sharing, outputProjection } from "../domain/mechanisms/flash"
import { Matrix, MathLabel, Wire, PickRegion } from "./Glyphs"
import { SignalBars } from "./Projections"

export function GroupProjection(p: { x: number; y: number; groups: number; scale?: number }) {
  return (
    <g transform={`translate(${p.x} ${p.y}) scale(${p.scale ?? 1})`}>
      <Matrix
        x={-20}
        y={-20}
        rows={p.groups}
        cols={p.groups}
        size={40 / p.groups}
        fill={(r, c) => (r === c ? "var(--accent)" : "var(--wash)")}
      />
    </g>
  )
}
export function Sigmoid(p: { x: number; y: number }) {
  return (
    <path
      transform={`translate(${p.x} ${p.y})`}
      d="M-23 12 C7 12 -7 -12 23 -12"
      stroke="var(--accent)"
      stroke-width="2.5"
      fill="none"
    />
  )
}
function Normalized(p: { y: number; tex: string; detail: string }) {
  return (
    <g transform={`translate(0 ${p.y})`}>
      <Wire d="M20 0H45" />
      <MathLabel x={71} y={0} tex={p.tex} />
      <Wire d="M96 0H117" />
      <SignalBars x={122} y={0} normalized scale={0.52} />
      <text class="caption" x="136" y="24">
        {p.detail}
      </text>
      <Wire d="M157 0H179" />
    </g>
  )
}
export function FlashPath(p: View & { interactive?: boolean }) {
  const { m, l } = p.ctx,
    plan = sharing(m, l),
    o = outputProjection(m)
  const detail = () => p.interactive
  const winY = plan.indexed || l.draft ? 70 : 94
  return (
    <>
      <path class="wire" d={`M0 74H20M20 ${plan.producer ? 122 : Math.max(winY, 74)}V19`} />
      <circle cx="20" cy="74" r="3" fill="var(--accent)" />
      <Normalized y={19} tex="W_{q,a}" detail={`Norm · ${m.qRank}`} />
      <MathLabel x={207} y={19} tex="W_{q,b}" />
      <Wire d="M234 19H268" />
      <text class="mid" x="297" y="24">
        RoPE
      </text>
      <Wire d="M326 19H405Q424 19 424 41" />
      <Normalized y={winY} tex="W_{kv}" detail="KV norm" />
      <text class="mid" x="207" y={winY + 5}>
        RoPE
      </text>
      <Wire d={`M237 ${winY}H267`} />
      <g transform={`translate(274 ${winY - 13})`}>
        <Matrix
          x={0}
          y={0}
          rows={4}
          cols={9}
          size={6.5}
          fill={(i, j) => (l.draft || (j >= i && j <= i + 4) ? "var(--mark)" : "var(--color-matrix-empty)")}
        />
        <text class="caption" x="29" y="42">
          {l.draft ? `Draft ${m.spark!.block}` : `SWA ${m.window}`}
        </text>
      </g>
      <Wire d={`M337 ${winY}H359C376 ${winY} 369 70 399 70`} />
      {l.draft && (
        <>
          <text class="caption" x="116" y="129">
            DS{l.index} · Context KV
          </text>
          <Wire d="M195 124H239" dashed />
          <Matrix
            x={245}
            y={115}
            rows={2}
            cols={11}
            size={8}
            fill={(_, j) => (j % 3 ? "var(--pale)" : "var(--mark)")}
          />
          <Wire d="M338 123H354Q380 123 380 107V99Q380 85 400 85" />
          <MathLabel x={425} y={129} tex={`W+${m.spark!.block}`} />
        </>
      )}
      {plan.indexed && (
        <>
          {plan.producer ? (
            <>
              <Wire d="M20 122H54" />
              <text class="mid" x="117" y="127">
                {l.ratio > 1 ? `Compress ${l.ratio}` : "Long Wkv"}
              </text>
            </>
          ) : (
            <text class="mid" x="101" y="127">
              {plan.reselect ? `KV + 候选 · L${l.kv}` : `KV · L${l.kv}`}
            </text>
          )}
          <path class="wire" d="M174 122H187V146H344V122" />
          {plan.localIndex ? (
            <>
              <Wire d="M187 122H206" dashed={!plan.producer} />
              <text class="caption" x="260" y="127">{`Top-${m.budget}`}</text>
            </>
          ) : (
            <>
              <text class="caption" x="222" y="127">{`L${plan.index}`}</text>
              <Wire d="M240 122H262" dashed />
              <text class="caption" x="290" y="127">
                Top-K
              </text>
            </>
          )}
          <Wire d="M316 122H341" dashed />
          <circle cx="344" cy="122" r="3" fill="var(--accent)" />
          <Wire d="M344 122H354Q380 122 380 105V99Q380 85 400 85" />
          {detail() && (
            <>
              <PickRegion
                x={264}
                y={48}
                w={78}
                h={53}
                name="SWA"
                selected={p.c.route.path === 0}
                pick={() => p.c.show("attn", { path: 0, tab: 0 })}
              />
              <PickRegion
                x={205}
                y={104}
                w={111}
                h={38}
                name="Top-K"
                selected={p.c.route.path === 1}
                pick={() => p.c.show("attn", { path: 1, tab: 0 })}
              />
            </>
          )}
        </>
      )}
      <Matrix
        x={404}
        y={46}
        rows={7}
        cols={6}
        size={7}
        fill={(r, c) => (r === c ? "var(--accent)" : (r + c) % 3 ? "var(--pale)" : "var(--mark)")}
      />
      <text class="caption" x="424" y="110">
        Attn
      </text>
      <MathLabel x={473} y={21} tex="b_{sink}" />
      <Wire d="M471 36Q471 52 448 52" />
      <Wire d="M449 72H465" />
      <MathLabel x={487} y={72} tex={"R^{-1}"} />
      <Wire d="M507 72H520" />
      <GroupProjection x={540} y={72} groups={o.groups} scale={0.8} />
      <MathLabel x={539} y={108} tex="W_{o,a}" />
      <Wire d="M558 72H576" />
      <Matrix
        x={581}
        y={57}
        rows={5}
        cols={4}
        size={6}
        fill={(_, c) => (c % 2 ? "var(--pale)" : "var(--mark)")}
      />
      <MathLabel x={594} y={108} tex="W_{o,b}" />
      <path class="wire" d="M606 72H620" />
    </>
  )
}
