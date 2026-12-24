import { attentionPlan } from "../domain/mechanisms/attention"
import { DepthResidual, SparseBanks } from "./MixingFigures"
import { moeName, denseName, residualPlan, inLoop } from "../domain/model"
import { cn, panel, toggle } from "./styles"
import { ArrowTip } from "./Glyphs"
import { DensePath, denseViewBox } from "./Projections"
import { Formula, Value } from "./Formula"
import { Show, For } from "solid-js"
import type { JSX } from "@solidjs/web"
import { type View } from "../controller"
import { pressed, range } from "../domain/model"
import { isFFN, isRead, type Part, type Rows } from "../domain/steps"
import { MemoryPath, SparsePath, ExpertPath, TapPath, DraftHead } from "./DeepSeekPaths"
import { ResidualPath, PathPreview } from "./PathPreview"
import { Icon, MiniFlow, AttentionGrid, ExpertGrid, Projections } from "../visuals"

const draftButton = cn(
  toggle,
  "m-px bg-wash px-1.5 py-2 font-mono aria-pressed:border-accent aria-pressed:bg-accent aria-pressed:text-primary-fg @max-[410px]:px-1 @max-[410px]:py-1.5 @max-[410px]:text-[10px]",
)
export function Facts(p: { rows: Rows }) {
  return (
    <dl class="font-sans text-ui font-normal">
      <For each={p.rows}>
        {(pair) => (
          <div class="flex items-baseline justify-between gap-2 border-b border-line-subtle py-2 last:border-b-0">
            <dt class="text-soft">{pair[0]}</dt>
            <dd class="min-w-0 text-right font-medium wrap-anywhere text-ink">
              <Value text={pair[1]} />
            </dd>
          </div>
        )}
      </For>
    </dl>
  )
}

function Block(p: { part: Part; name: string; meta: string; preview?: JSX.Element; children?: JSX.Element }) {
  return (
    <section
      class={cn(panel, "moduleCard group/card @container/card flex flex-col p-5 @max-[420px]:p-3", p.part)}
    >
      <div class="blockHead flex flex-wrap items-center gap-2.5 max-sm:gap-1.5">
        <span class="size-2.5 shrink-0 rounded-full bg-mark ring-4 ring-wash" />
        <b class="text-heading font-semibold tracking-tight text-ink max-sm:text-subhead">{p.name}</b>
        {p.meta && (
          <span class="meta ml-auto rounded-md border border-line-subtle bg-surface-subtle px-2 py-0.5 font-mono text-caption font-medium text-soft max-sm:px-1.5 max-sm:text-[11px]">
            <Value text={p.meta} />
          </span>
        )}
      </div>
      <Show when={p.preview}>{(path) => <PathPreview>{path()}</PathPreview>}</Show>
      <div
        class={cn(
          "picture @container flex min-w-0 items-center justify-between gap-2.5 font-mono text-ui leading-tight font-medium text-accent empty:hidden max-sm:text-[11px] [&_small]:text-caption [&_small]:text-soft max-sm:[&_small]:text-[10px]",
          p.preview ? "border-t border-line-subtle pt-4" : "min-h-[205px] py-5 max-sm:min-h-32 max-sm:py-3",
          p.part === "mhc" && "flex-wrap",
          p.part === "csa" &&
            "has-[.gqaFigure]:pb-1 @max-[410px]/card:flex-col @max-[410px]/card:[&>.attMaps]:w-full",
          p.part === "moe" && !p.preview && "min-h-0 pt-2 pb-0 max-sm:min-h-0",
        )}
      >
        {p.children}
      </div>
    </section>
  )
}

function Memory(p: View) {
  if (p.ctx.l.ple)
    return (
      <Block part="engram" name="PLE" preview={<MemoryPath {...p} interactive />} meta="2-gram / 3-gram" />
    )
  const mem = p.ctx.m.memory!
  return (
    <Block
      part="engram"
      name="Engram"
      preview={<MemoryPath {...p} interactive />}
      meta={`${mem.heads * (mem.max - 1)} \\times ${mem.width}`}
    ></Block>
  )
}

function Residual(p: View) {
  const { m, l } = p.ctx,
    c = p.c,
    r = c.route,
    plan = residualPlan(m),
    multi = m.streams > 1
  return (
    <Block
      part="mhc"
      name={multi ? plan.kind : c.step().name}
      preview={
        plan.kind === "AttnRes" ? (
          <Show keyed when={c.step()}>
            {(s) => <DepthResidual m={m} l={l} ffn={isFFN(s)} write={!isRead(s)} />}
          </Show>
        ) : multi ? (
          <ResidualPath {...p} />
        ) : undefined
      }
      meta={
        plan.kind === "Gated residual"
          ? `${m.streams} streams · rank ${plan.rank}`
          : multi
            ? plan.kind === "iHC"
              ? `${m.streams} streams`
              : `${m.streams} streams · ${m.iterations} iters`
            : ""
      }
    >
      {multi || plan.kind === "AttnRes" ? (
        <div class="choices m-auto flex flex-wrap items-center justify-center gap-1.5">
          {p.ctx.steps
            .filter((s) => s.part === "mhc")
            .map((s) => (
              <button
                class={cn(toggle, "px-3 py-1.5 font-sans text-ui max-xs:px-2 max-xs:text-[11px]")}
                aria-pressed={pressed(s.id === r.step)}
                onClick={() => c.show(s.id)}
              >
                {isFFN(s) ? "FFN" : l.attention} {s.id === "read" || s.id === "mix" ? "pre" : "post"}
              </button>
            ))}
        </div>
      ) : (
        <MiniFlow step={r.step} stream={r.stream} m={m} l={l} go={(s) => c.show(s)} />
      )}
      {multi && (
        <div class="touchStreams hidden w-full flex-wrap justify-center gap-1 max-xs:flex">
          {range(m.streams).map((j) => (
            <button
              class={cn(toggle, "px-3 text-subhead")}
              aria-label={`选择输出流 ${j}`}
              aria-pressed={pressed(r.stream === j)}
              onClick={() => c.show(isFFN(c.step()) ? "write" : "inject", { stream: j, tab: 0 })}
            >
              <Formula tex={`y_{${j}}`} />
            </button>
          ))}
        </div>
      )}
    </Block>
  )
}

function HeadGroups(p: View) {
  const { m } = p.ctx,
    c = p.c
  const n = m.heads / m.kvHeads
  return (
    <div class="gqaFigure w-full min-w-0 py-1">
      <div
        class="headGroups grid grid-cols-[repeat(var(--cols),minmax(0,1fr))] gap-1.5 max-xs:grid-cols-[repeat(min(var(--cols),4),minmax(0,1fr))] max-xs:gap-1"
        style={{ "--cols": m.kvHeads }}
        role="group"
        aria-label="KV 分组"
      >
        {range(m.kvHeads).map((g) => (
          <button
            class="group min-w-0 rounded-lg border border-transparent px-0.5 pt-2 pb-1.5 text-mark/80 hover:border-pale aria-pressed:border-mark aria-pressed:bg-wash aria-pressed:text-accent"
            aria-pressed={pressed(c.route.group === g)}
            aria-label={"KV " + g}
            onClick={() => c.update({ group: g })}
          >
            <div class="flex gap-0.5 [&>i]:h-7 [&>i]:flex-1 [&>i]:rounded-xs [&>i]:bg-current max-xs:[&>i]:h-4">
              {range(n).map((i) => (
                <i title={"Q " + (g * n + i)} />
              ))}
            </div>
            <svg
              class="block h-[62px] w-full fill-none stroke-current stroke-[1.35] max-xs:h-[30px]"
              viewBox="0 0 80 63"
              aria-hidden="true"
              preserveAspectRatio="none"
            >
              {range(n).map((i) => (
                <path d={`M${((i + 0.5) * 80) / n} 0 C${((i + 0.5) * 80) / n} 24 40 22 40 39`} />
              ))}
              <path d="M40 39Q40 47 20 62M40 39Q40 47 60 62" />
            </svg>
            <div class="kvCells flex gap-0.5 text-caption leading-6 text-accent [&>span]:flex-1 [&>span]:rounded-xs [&>span]:bg-wash group-aria-pressed:[&>span]:bg-accent group-aria-pressed:[&>span]:text-primary-fg">
              <span>K{g}</span>
              <span>V{g}</span>
            </div>
          </button>
        ))}
      </div>
      <div
        class="groupNote mt-3.5 flex items-center justify-center gap-4 text-subhead text-ink"
        aria-live="polite"
      >
        <Formula tex={`Q_{${c.route.group * n}} \\ldots Q_{${(c.route.group + 1) * n - 1}}`} />
        <Icon name="arrow" />
        <Formula tex={`K_{${c.route.group}},\\ V_{${c.route.group}}`} />
      </div>
    </div>
  )
}

function Attention(p: View) {
  const { m, l, phase } = p.ctx,
    c = p.c,
    r = c.route,
    a = l.attention
  const layout = attentionPlan(m, l)
  const kvReaders = m.layers.filter((other) => other.kv === l.index && other.index > l.index)
  const axis =
    a === "GDN" || a === "KDA"
      ? `${m.linear!.keys} K / ${m.linear!.values} V`
      : layout.gatedMLA || a === "DSA" || a === "MLA"
        ? `${layout.heads} Q / MLA`
        : `${m.heads} Q / ${m.kvHeads} KV / ${m.width} dim`
  if (a === "GQA")
    return (
      <Block part="csa" name={a} meta="">
        <HeadGroups {...p} />
      </Block>
    )
  if (inLoop(m, l))
    return (
      <Block part="csa" name={a} meta={axis} preview={<SparseBanks m={m} l={l} second={r.path === 1} />}>
        <div class="m-auto flex gap-2">
          {["第一轮 · DSA", "第二轮 · 双缓存"].map((name, i) => (
            <button
              class={toggle}
              aria-pressed={pressed(r.path === i)}
              onClick={() => c.show("attn", { path: i, tab: 0 })}
            >
              {name}
            </button>
          ))}
        </div>
      </Block>
    )
  function summary(): Rows {
    if (a === "GDN" || a === "KDA")
      return [
        ["卷积核", String(m.linear!.kernel)],
        ["状态 / 头", `${m.linear!.kWidth} \\times ${m.linear!.vWidth}`],
        ["状态更新", a === "KDA" ? "逐通道衰减" : "Delta"],
      ]

    if (a === "MSA" || a === "QSA")
      return [
        ["块大小", String(m.blockSize)],
        ["块预算", String(layout.blocks)],
        ["索引头", String(m.indexHeads)],
      ]
    if (a === "MLA")
      return [
        ["Q latent", String(m.qRank)],
        ["KV latent", String(m.kvRank)],
        [layout.noPE ? "共享键（NoPE）" : "RoPE", String(layout.keyWidth)],
      ]
    if (a === "DSA")
      return [
        ["KV latent", String(m.kvRank)],
        [layout.noPE ? "共享键（NoPE）" : "RoPE", String(layout.keyWidth)],
        l.selection !== null && l.selection !== l.index
          ? ["Top-K", "复用 L" + l.selection]
          : ["Indexer", `${m.indexHeads} \\times ${m.indexWidth}`],
      ]
    if (a === "SWA")
      return [
        ["窗口", String(m.window)],
        ["RoPE", String(m.rope)],
        ["路径", l.draft ? (phase === "prefill" ? "上下文写入" : "窗口 + 草稿") : "本层"],
      ]
    const rows: Rows = [["压缩比", l.ratio + " : 1"]]
    if (l.kv !== l.index)
      return [
        ...rows,
        ["长程 KV", "复用 L" + l.kv],
        ["Top-K", l.selection === l.index ? "本层重算" : "复用 L" + l.selection],
      ]
    rows.push(["Indexer", a === "HCA" ? "无" : `${m.indexHeads} \\times ${m.indexWidth}`])
    if (kvReaders.length) rows.push(["KV 复用", `L${kvReaders[0].index} 至 ${kvReaders.at(-1)!.index}`])
    else rows.push(["窗口", String(m.window)])
    return rows
  }
  return (
    <Block
      part="csa"
      name={a}
      meta={axis}
      preview={m.streams > 1 || a === "MSA" ? <SparsePath {...p} interactive /> : undefined}
    >
      {m.streams === 1 && a !== "MSA" && (
        <AttentionGrid
          m={m}
          l={l}
          sample={r.token % 4}
          kind={r.path}
          choose={(i) => c.show("attn", { tab: 0, path: i })}
        />
      )}
      <div
        class={cn(
          "spec text-ink [&_dl>div]:py-1.5",
          m.streams > 1 || a === "MSA"
            ? "w-full [&_dl>div]:border-0 [&>dl]:flex [&>dl]:flex-wrap [&>dl]:justify-around [&>dl]:gap-2"
            : "w-2/5 @max-[410px]/card:w-full",
        )}
      >
        <Facts rows={summary()} />
      </div>
    </Block>
  )
}

function FFN(p: View) {
  const { m, l } = p.ctx,
    c = p.c,
    r = c.route
  const select = (i: number) => c.show("ffn", { tab: 0, expert: i })
  if (!l.experts)
    return (
      <Block part="moe" name={denseName(m)} meta={`${m.dim} \\to ${l.intermediate} \\to ${m.dim}`}>
        <svg
          class="paper inlineWeights h-auto w-full"
          viewBox={denseViewBox(p.ctx)}
          aria-label={denseName(m)}
        >
          <ArrowTip />
          <DensePath {...p} />
        </svg>
      </Block>
    )
  const meta = `${l.experts} experts · ${l.hash ? "Hash" : "Top"}-${l.top}${l.shared ? " + " + l.shared : ""}`
  return (
    <Block part="moe" name={moeName(m)} meta={meta} preview={<ExpertPath {...p} />}>
      <div class="pool flex w-[63%] items-center gap-3.5 max-sm:gap-2">
        <ExpertGrid count={l.experts} ids={c.selected()} value={r.expert} pick={select} />
        {l.shared > 0 && (
          <div class="relative grid justify-items-center gap-1.5">
            <span class="absolute top-0.5 -left-2">+</span>
            {range(l.shared).map((i) => (
              <button
                class="size-5 rounded-sm bg-hit outline outline-offset-2 outline-accent hover:opacity-90 aria-pressed:bg-accent aria-pressed:text-primary-fg aria-pressed:outline-3"
                title={`共享专家 ${i}`}
                aria-label={l.shared === 1 ? "共享专家" : `共享专家 ${i}`}
                aria-pressed={pressed(r.expert === l.experts + i)}
                onClick={() => select(l.experts + i)}
              />
            ))}
            <small>shared</small>
          </div>
        )}
      </div>
      <div class="w-1/3 min-w-24 text-center">
        <Projections />
        <small>
          {denseName(m)} · {l.intermediate}
        </small>
      </div>
    </Block>
  )
}

function Draft(p: View) {
  const { m, l, phase } = p.ctx,
    c = p.c,
    s = m.spark!
  const last = l.index === m.draft.length - 1 && phase === "decode"
  return (
    <Block
      part="draft"
      name={last ? "Markov" : "DSpark"}
      preview={last ? <DraftHead {...p} /> : <TapPath {...p} />}
      meta={`${m.draft.length} stages · ${s.block} slots`}
    >
      <div class="draftChain flex w-full items-center justify-evenly gap-1.5 text-center @max-[410px]:gap-0.5 [&_small]:mt-2 [&_small]:block @max-[410px]:[&>svg]:w-3">
        <div>
          {s.targets.map((i) => (
            <button class={draftButton} onClick={() => c.jump(m.layers[i], "read")}>
              L{i}
            </button>
          ))}
          <small>Mean / Concat</small>
        </div>
        <Icon name="arrow" />
        <div>
          {m.draft.map((d) => (
            <button class={draftButton} aria-pressed={pressed(d === l)} onClick={() => c.jump(d)}>
              S{d.index}
            </button>
          ))}
          <small>{phase === "prefill" ? "写入 KV" : "草稿阶段"}</small>
        </div>
        {phase === "decode" && (
          <>
            <Icon name="arrow" />
            <div>
              {range(s.block).map((i) => (
                <button
                  class={draftButton}
                  aria-pressed={pressed(i === c.route.slot)}
                  onClick={() => c.show(last ? "head" : "attn", { slot: i, tab: 0 })}
                >
                  {i + 1}
                </button>
              ))}
              <small>草稿位置</small>
            </div>
          </>
        )}
      </div>
    </Block>
  )
}

export function Cards(p: View) {
  return (
    <Show keyed when={p.c.step().part}>
      {(part) => {
        switch (part) {
          case "engram":
            return <Memory {...p} />
          case "mhc":
            return <Residual {...p} />
          case "moe":
            return <FFN {...p} />
          case "draft":
            return <Draft {...p} />
          default:
            return <Attention {...p} />
        }
      }}
    </Show>
  )
}
