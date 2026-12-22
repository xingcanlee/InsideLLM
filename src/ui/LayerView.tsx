import { For } from "solid-js"
import type { JSX } from "@solidjs/web"
import { type View } from "../controller"
import { dimension, label, pressed, range } from "../domain/model"
import { descriptions, isFFN, type Part, type Rows, type StepId } from "../domain/steps"
import { Icon, HashBank, Bundle, Column, MiniFlow, AttentionGrid, ExpertGrid, Projections } from "../visuals"

export function Facts(p: { rows: Rows }) {
  return (
    <dl>
      <For each={p.rows}>
        {(pair) => (
          <div>
            <dt>{pair[0]}</dt>
            <dd>{pair[1]}</dd>
          </div>
        )}
      </For>
    </dl>
  )
}

export function Spine(p: View) {
  const { m, l, steps } = p.ctx
  const c = p.c,
    multi = m.streams > 1,
    count = (l.draft ? m.draft : m.layers).length
  const adjacent = (n: number) => label({ ...l, index: l.index + n })
  return (
    <section class="spine pane" aria-label="计算顺序">
      <div class="cap">
        {l.index === 0 ? (l.draft ? "Main" : "Embed") : adjacent(-1)} · {dimension(m)}
      </div>
      <div
        class="sequence"
        style={{
          "--steps": steps.length,
          "--rows": steps.map((s) => (s.part === "mhc" ? ".85fr" : "1.2fr")).join(" "),
        }}
      >
        <For each={steps}>
          {(s) => (
            <div class={`row ${s.part} ${s.id}`}>
              {(s.id === "read" || s.id === "mix") && (
                <div class="bypass">
                  {range(m.streams).map((t) => (
                    <i
                      style={{
                        inset: `${t * 3}px 0 ${t * 3}px ${t * 3}px`,
                        opacity: !multi || t === c.route.stream ? 1 : 0.4,
                      }}
                    />
                  ))}
                </div>
              )}
              <button
                class="node"
                data-step={s.id}
                aria-pressed={pressed(s.id === c.route.step)}
                onClick={() => c.show(s.id, true)}
              >
                <strong>{s.name}</strong>
                {s.part !== "mhc" && <span>{s.sub}</span>}
                <small>
                  {s.part === "mhc"
                    ? s.id === "read" || s.id === "mix"
                      ? multi
                        ? "mix"
                        : "norm"
                      : multi
                        ? "inject"
                        : "add"
                    : s.name}
                </small>
              </button>
            </div>
          )}
        </For>
      </div>
      <div class="cap">
        {l.index === count - 1 ? "Head" : adjacent(1)} · {dimension(m)}
      </div>
    </section>
  )
}

function Block(p: {
  view: View
  part: Part
  at: StepId
  name: string
  sub: string
  meta: string
  children: JSX.Element
}) {
  const c = p.view.c
  const active = () => c.step().part === p.part
  const inspect = () => c.show(p.at, true)
  return (
    <section
      class={`block pane ${p.part} ${active() ? "active" : ""}`}
      onClick={(e) => {
        if (!(e.target as Element).closest("button")) inspect()
      }}
    >
      <button class="blockHead" aria-pressed={pressed(active())} onClick={inspect}>
        <span class="dot" />
        <b>{p.name}</b>
        <span class="subtitle">{p.sub}</span>
        <span class="meta">{p.meta}</span>
        <Icon name="next" />
      </button>
      <div class="picture">{p.children}</div>
    </section>
  )
}

function Memory(p: View) {
  const { c } = p,
    r = c.route,
    mem = p.ctx.m.memory!
  const n = mem.heads * (mem.max - 1)
  return (
    <Block
      view={p}
      part="engram"
      at="memory"
      name="Engram"
      sub="条件记忆"
      meta={`${mem.max - 1} × ${mem.heads} heads · ${mem.width} dim`}
    >
      <HashBank
        value={r.gram}
        sample={r.token % 4}
        pick={(i) => c.show("memory", true, { gram: i, tab: 0 })}
      />
      <Icon name="arrow" />
      <div class="projection">
        <div class="lookup">
          {range(4).map((i) => (
            <i class={i === r.stream ? "hot" : ""} />
          ))}
        </div>
        <span>Lookup</span>
        <small>
          {n} × {mem.width}
        </small>
      </div>
      <Icon name="arrow" />
      <div class="projection">
        <div class="wkv">
          {range(5).map(() => (
            <i />
          ))}
        </div>
        <span>Wkv</span>
        <small>4K + 1V</small>
      </div>
      <Bundle stream={r.stream} off={!r.mask} />
    </Block>
  )
}

function Residual(p: View) {
  const { m, l } = p.ctx,
    c = p.c,
    r = c.route,
    multi = m.streams > 1
  return (
    <Block
      view={p}
      part="mhc"
      at={c.step().part === "mhc" ? r.step : "read"}
      name={multi ? "mHC" : "Residual"}
      sub={multi ? "多流残差" : "残差连接"}
      meta={multi ? `${m.streams} streams · ${m.iterations} iters` : "Pre-Norm · RMSNorm"}
    >
      <MiniFlow step={r.step} stream={r.stream} m={m} l={l} go={(s) => c.show(s, true)} />
      {multi ? (
        <div class="projection">
          <Column
            value={r.stream}
            pick={(i) => c.show(isFFN(c.step()) ? "write" : "inject", true, { tab: 0, stream: i })}
          />
          <small>comb</small>
        </div>
      ) : (
        <span class="singleSymbol">⊕</span>
      )}
    </Block>
  )
}

function Attention(p: View) {
  const { m, l, phase } = p.ctx,
    c = p.c,
    r = c.route,
    a = l.attention
  const kvReaders = m.layers.filter((other) => other.kv === l.index && other.index > l.index)
  const axis =
    a === "GDN"
      ? `${m.linear!.keys} K · ${m.linear!.values} V`
      : a === "DSA"
        ? `${m.heads} Q · MLA`
        : `${m.heads} Q · ${m.kvHeads} KV · ${m.width} dim`
  function summary(): Rows {
    if (a === "GDN")
      return [
        ["卷积核", String(m.linear!.kernel)],
        ["状态 / 头", `${m.linear!.kWidth}²`],
        ["状态更新", "Delta"],
      ]
    if (a === "GQA")
      return [
        ["分组数", String(m.kvHeads)],
        ["Q / KV", String(m.heads / m.kvHeads)],
        ["输出门", m.linear ? "有" : "无"],
      ]
    if (a === "DSA")
      return [
        ["KV latent", String(m.kvRank)],
        ["RoPE", String(m.rope)],
        ["Indexer", `${m.indexHeads} × ${m.indexWidth}`],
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
        ["KV 来源", "L" + l.kv],
        ["索引来源", l.selection === l.index ? "本层重选" : "L" + l.selection],
      ]
    rows.push(["Indexer", a === "HCA" ? "无" : `${m.indexHeads} × ${m.indexWidth}`])
    if (kvReaders.length) rows.push(["KV 复用", `L${kvReaders[0].index}–${kvReaders.at(-1)!.index}`])
    else rows.push(["窗口", String(m.window)])
    return rows
  }
  return (
    <Block view={p} part="csa" at="attn" name={a} sub={descriptions[a]} meta={axis}>
      {l.draft && phase === "prefill" ? (
        <div class="prefillPath">
          main_x <Icon name="arrow" /> KV <Icon name="arrow" /> Cache
        </div>
      ) : (
        <AttentionGrid
          m={m}
          l={l}
          sample={r.token % 4}
          kind={r.path}
          choose={(i) => c.show("attn", true, { tab: 0, path: i })}
        />
      )}
      <div class="spec">
        <Facts rows={summary()} />
      </div>
    </Block>
  )
}

function FFN(p: View) {
  const { m, l } = p.ctx,
    c = p.c,
    r = c.route
  const select = (i: number) => c.show("ffn", true, { tab: 0, expert: i })
  const meta = l.experts
    ? `${l.experts} experts · ${l.hash ? "Hash" : "Top"}-${l.top}${l.shared ? " + 1" : ""}`
    : `${m.dim} → ${l.intermediate} → ${m.dim}`
  return (
    <Block
      view={p}
      part="moe"
      at="ffn"
      name={l.experts ? "MoE" : "SwiGLU"}
      sub={l.experts ? (l.hash ? "哈希路由" : "混合专家") : "稠密前馈"}
      meta={meta}
    >
      {l.experts ? (
        <div class="pool">
          <ExpertGrid count={l.experts} ids={c.selected()} value={r.expert} pick={select} />
          {l.shared > 0 && (
            <div>
              <span>+</span>
              <button
                title="共享专家"
                aria-label="共享专家"
                aria-pressed={pressed(r.expert === l.experts)}
                onClick={() => select(l.experts)}
              />
              <small>shared</small>
            </div>
          )}
        </div>
      ) : (
        <div class="dense">
          <span>SiLU(gate)</span> × <span>up</span>
          <Icon name="arrow" />
          <span>down</span>
        </div>
      )}
      <div class="expertWeights">
        <Projections />
        <small>SwiGLU · {l.intermediate}</small>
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
      view={p}
      part="draft"
      at={last ? "head" : l.index === 0 ? "taps" : "attn"}
      name="DSpark"
      sub={phase === "prefill" ? "上下文准备" : "推测解码"}
      meta={`${m.draft.length} stages · ${s.block} slots`}
    >
      <div class="draftChain">
        <div>
          {s.targets.map((i) => (
            <button onClick={() => c.jump(m.layers[i], "read")}>L{i}</button>
          ))}
          <small>Mean · Concat</small>
        </div>
        <Icon name="arrow" />
        <div>
          {m.draft.map((d) => (
            <button aria-pressed={pressed(d === l)} onClick={() => c.jump(d)}>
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
                  aria-pressed={pressed(i === c.route.slot)}
                  onClick={() => c.show(last ? "head" : "attn", true, { slot: i, tab: 0 })}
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
  const l = p.ctx.l
  const full = !l.draft || p.ctx.phase !== "prefill"
  return (
    <div class={`cards ${full ? (l.memory || l.draft ? "four" : "three") : "two"}`}>
      {l.memory !== null && <Memory {...p} />}
      {l.draft && <Draft {...p} />}
      {full && <Residual {...p} />}
      <Attention {...p} />
      {full && <FFN {...p} />}
    </div>
  )
}
