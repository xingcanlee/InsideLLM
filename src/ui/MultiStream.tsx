import type { JSX } from "@solidjs/web"
import { denseName, moeName, residualName, range, type Model } from "../domain/model"
import type { Context, View } from "../controller"
import { Wire, Matrix, Add, Area, MathLabel, Summation } from "./Glyphs"
import { SignalBars } from "./Projections"
import { MemoryPath, SparsePath, ExpertPath, TapPath, CachePath, DraftHead } from "./DeepSeekPaths"
import type { StepId } from "../domain/steps"

function has(c: Context, id: StepId) {
  return c.steps.some((s) => s.id === id)
}
export const hasInput = (ctx: Context) => has(ctx, "memory") || has(ctx, "taps")
const prefill = (ctx: Context) => ctx.l.draft && ctx.phase === "prefill"
// Leave the input slot in place so Attention/MoE stay spatially pinned when stepping L0 -> L1.
const memorySlot = (m: Model) => m.layers.some((l) => l.memory || l.ple)
export const reserveInput = (ctx: Context) => (ctx.l.draft ? hasInput(ctx) : memorySlot(ctx.m))
// DSpark reads the backbone at the first stage and emits logits at the last.
export function extraHeight(m: Model, input: number, output: number) {
  const draft = m.draft.length === 1 ? input + output : m.draft.length ? Math.max(input, output) : 0
  return Math.max(memorySlot(m) ? input : 0, draft)
}
const branchStart = (ctx: Context) => 54 + (reserveInput(ctx) ? 174 : 0)
export const streamHeight = (m: Model) => 54 + 436 + 45 + extraHeight(m, 174, 185)

function Stage(p: View & { id: StepId; title: string; children: JSX.Element }) {
  return (
    <Area {...p} id={p.id} x={277} y={-7} w={665} h={169}>
      <rect class="field" x="286" y="0" width="647" height="155" />
      <rect x="303" y="-11" width={p.title.length * 11 + 23} height="22" fill="var(--color-paper)" />
      <text class="heading" x="313" y="6">
        {p.title}
      </text>
      <g transform="translate(300 3)">{p.children}</g>
    </Area>
  )
}

export function MixingMatrix(p: { stream: number }) {
  return (
    <g>
      <rect width="52" height="52" x="-26" y="-26" fill="var(--color-paper)" />
      <Matrix
        x={-24}
        y={-24}
        rows={4}
        cols={4}
        size={12}
        fill={(i, j) => (p.stream === j ? "var(--accent)" : i === j ? "var(--mark)" : "var(--pale)")}
      />
    </g>
  )
}

function Writeback(p: View & { ffn: boolean }) {
  const id = p.ffn ? "write" : "inject"
  const { m } = p.ctx
  return (
    <g class="writeback mhc">
      <Area {...p} id={id} x={943} y={10} w={143} h={148}>
        <Wire d="M920 77H963" />
        <Add x={980} y={77} times />
        <MathLabel x={980} y={35} tex="q_j" />
      </Area>
      <g data-return={id} class="cursor-pointer text-accent" aria-hidden="true" onClick={() => p.c.show(id)}>
        <rect
          class="returnHit"
          x="77"
          y="169"
          width="982"
          height="36"
          fill="transparent"
          pointer-events="all"
        />
        <rect x="28" y="90" width="70" height="115" fill="transparent" pointer-events="all" />
        {range(m.streams).map((i) => (
          <g>
            <path
              class="stream"
              d={`M995 77Q1009 ${50 + 18 * i} 1020 ${50 + 18 * i}H${1070 - 7 * i}V${196 - 6 * i}H77`}
            />
            <rect
              x="1019"
              y={44 + i * 18}
              width="12"
              height="12"
              fill={i === p.c.route.stream ? "var(--accent)" : "var(--mark)"}
            />
            <path d={`M${655 + i * 7} ${193 - 6 * i}l-6 3 6 3Z`} fill="var(--accent)" />
          </g>
        ))}
        {!m.gated && !m.hy4 && (
          <>
            <g transform="translate(63 119)">
              <MixingMatrix stream={p.c.route.stream} />
            </g>
            <MathLabel x={23} y={119} tex="C" />
          </>
        )}
        <Add x={63} y={187} />
      </g>
    </g>
  )
}

function ResidualStage(p: View & { ffn: boolean }) {
  const { m, l } = p.ctx
  const f = p.ffn
  return (
    <>
      <Area {...p} id={f ? "mix" : "read"} x={99} y={10} w={174} h={148}>
        {range(m.streams).map((i) => (
          <g>
            <path
              class="stream"
              d={`M${54 + 6 * i} 1 Q${54 + 6 * i} ${49 + i * 18} 111 ${49 + i * 18}H123 Q138 ${49 + i * 18} 154 77`}
            />
            <rect
              x="108"
              y={43 + i * 18}
              width="13"
              height="12"
              fill={i === p.c.route.stream ? "var(--accent)" : "var(--mark)"}
            />
          </g>
        ))}
        <Summation x={161} y={77} />
        <Wire d="M177 77H195" />
        <SignalBars x={202} y={77} normalized scale={0.85} />
        <text class="caption" x="223" y="124">
          {m.gated ? "Mix" : "RMSNorm"}
        </text>
        <text class="symbol" x="99" y="30">
          {m.gated ? "Gated" : residualName(m)}
        </text>
        <MathLabel x={119} y={128} tex={m.gated ? "g_i" : "p_i"} />
        <Wire d="M255 77H298" />
      </Area>
      <Stage {...p} id={f ? "ffn" : "attn"} title={f ? (l.experts ? moeName(m) : denseName(m)) : l.attention}>
        {f ? <ExpertPath {...p} /> : <SparsePath {...p} />}
      </Stage>
      <Writeback {...p} ffn={f} />
    </>
  )
}

export function MultiStream(p: View) {
  const { l, m } = p.ctx,
    s = m.spark
  const start = branchStart(p.ctx),
    end = start + 436

  const top = 31
  return (
    <>
      {!prefill(p.ctx) && (
        <>
          <MathLabel x={117} y={15} tex={`X\\in\\mathbb R^{${m.streams}\\times ${m.dim}}`} />
          {range(m.streams).map((i) => (
            <path class="stream" d={`M${54 + 6 * i} ${top}V${end}`} />
          ))}
          {!has(p.ctx, "head") && (
            <>
              <Wire d={`M63 ${end}v23`} />
              <MathLabel x={171} y={end + 24} tex={`Y\\in\\mathbb R^{${m.streams}\\times ${m.dim}}`} />
            </>
          )}
        </>
      )}
      {!hasInput(p.ctx) && reserveInput(p.ctx) && !prefill(p.ctx) && (
        <g transform="translate(0 47)" aria-hidden="true">
          <rect
            x="286"
            y="42"
            width="647"
            height="64"
            rx="6"
            fill="none"
            stroke="var(--color-line)"
            stroke-dasharray="4 4"
            stroke-width="1"
          />
          <text class="note" x="609" y="79" text-anchor="middle">
            本层未配置 {p.ctx.m.layers.some((x) => x.ple) ? "PLE" : "Engram"} 条件记忆 · {p.ctx.m.streams}{" "}
            路残差直通下方注意力
          </text>
        </g>
      )}
      {hasInput(p.ctx) && (
        <g transform="translate(0 47)">
          <Stage
            {...p}
            id={l.draft ? "taps" : "memory"}
            title={l.draft ? "DSpark" : l.ple ? "PLE" : "Engram"}
          >
            {l.draft ? <TapPath {...p} /> : <MemoryPath {...p} />}
          </Stage>
          {l.draft ? (
            <>
              <text class="note" x="127" y="77">
                主干输入
              </text>
              <Wire d="M208 72H286" />
              {prefill(p.ctx) ? (
                <Wire d="M907 77H992V166H65" />
              ) : (
                <>
                  <Wire dashed d="M907 77H963" />
                  <text x="976" y="72" class="note">
                    Context KV
                  </text>
                  <text x="976" y="96" class="note">
                    DS0 / DS1 / DS2
                  </text>
                </>
              )}
            </>
          ) : (
            <>
              <path class="wire" d={l.ple ? "M73 12H621V41" : "M73 12H780V42H788"} stroke-dasharray="4 4" />
              <text x="145" y="72" class="note">
                Token IDs
              </text>
              <Wire d="M222 68H286" />
              <Wire d={l.ple ? "M918 74H995V166H81" : "M918 113H995V166H81"} />
              <g class="engram" style={{ color: "var(--accent)" }}>
                <Add x={63} y={166} />
              </g>
            </>
          )}
        </g>
      )}
      {prefill(p.ctx) ? (
        <g transform={`translate(0 ${start})`}>
          <Stage {...p} id="attn" title="SWA">
            <CachePath {...p} />
          </Stage>
          <Wire d={hasInput(p.ctx) ? "M65 -9V77H292" : "M65 77H292"} />
          <text class="note" x="84" y="66">
            Stage {l.index}
          </text>
        </g>
      ) : (
        [false, true].map((ffn, i) => (
          <g transform={`translate(0 ${start + 218 * i})`}>
            <ResidualStage {...p} ffn={ffn} />
          </g>
        ))
      )}
      {has(p.ctx, "head") && (
        <g transform={`translate(0 ${end + 14})`}>
          <Stage {...p} id="head" title="DSpark">
            <DraftHead {...p} />
          </Stage>
          <Wire d="M63 -14V39H310" />
          <Wire d="M894 39H975" />
          <TokenTableOutput count={s!.block} selected={p.c.route.slot} />
        </g>
      )}
    </>
  )
}

function TokenTableOutput(p: { count: number; selected: number }) {
  return (
    <g>
      {range(p.count).map((i) => (
        <rect
          x={980 + i * 20}
          y="27"
          width="17"
          height="25"
          fill={i === p.selected ? "var(--color-mech-draft)" : "var(--color-mech-draft-pale)"}
        />
      ))}
    </g>
  )
}
