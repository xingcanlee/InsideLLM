import { memoryExamples, positionExamples } from "../domain/positionExamples"
import { poolBudget } from "../domain/mechanisms/hunyuan"
import { Disclosure } from "./Disclosure"
import { StableTabs } from "./StableTabs"
import { implementations } from "../domain/mechanisms/sources"
import { graphFor } from "../domain/graph"
import { cn, panel, button, toggle, paragraph, segmented, segmentedItem } from "./styles"
import { ImplementationPanel } from "./ImplementationPanel"
import { TensorPanel } from "./TensorPanel"
import { ffnPlan } from "../domain/mechanisms/ffn"
import { Formula } from "./Formula"
import { For, Show, createEffect, createMemo, createUniqueId } from "solid-js"
import type { View } from "../controller"
import { inLoop, label, hf, pressed, range, slots, windowStart } from "../domain/model"
import { tabs } from "../domain/navigation"
import { isFFN, type Step } from "../domain/steps"
import { Icon } from "../visuals"
import { PositionStrip } from "./PositionStrip"
import { attentionPlan, groupQueries } from "../domain/mechanisms/attention"
import { Facts } from "./Facts"
import { sharing } from "../domain/mechanisms/flash"
import { metrics } from "../domain/metrics"
import { sourceUrl, sourceLabel } from "./SourceCard"

function TokenPosition(p: View) {
  const { c } = p
  const examples = createMemo(() => positionExamples(p.ctx.m, p.ctx.l, c.step().id, c.route.gram))
  return (
    <div class="tokenPosition samples my-3 grid gap-1">
      <div role="group" aria-label="关键场景" class="flex flex-wrap items-center gap-x-3.5 gap-y-0.5">
        <For each={examples()}>
          {(example) => (
            <button
              type="button"
              class="min-h-8 text-caption font-medium text-primary underline-offset-4 hover:underline aria-pressed:font-semibold aria-pressed:underline"
              aria-pressed={pressed(
                c.route.token === example.position &&
                  (example.path === undefined || c.route.path === example.path),
              )}
              title={`Token 位置 ${example.position}`}
              data-position={example.position}
              onClick={() => c.token(example.position, example.path)}
            >
              {example.label}
            </button>
          )}
        </For>
      </div>
      <div class="flex flex-wrap items-baseline gap-x-5 gap-y-1 text-caption text-soft tabular-nums">
        <span>
          当前位置{" "}
          <output aria-label="当前位置" class="font-medium text-ink">
            {c.route.token}
          </output>
          <span class="ml-1">（从 0 起）</span>
        </span>
        <span>
          上下文长度{" "}
          <output aria-label="上下文长度" class="font-medium text-ink">
            {c.route.token + 1}
          </output>
        </span>
      </div>
    </div>
  )
}

function AttentionInfo(p: View) {
  const { m, l, phase } = p.ctx,
    c = p.c,
    r = c.route,
    a = l.attention
  if (a === "GQA") {
    const perToken = 2 * m.kvHeads * m.width
    return (
      <>
        <TokenPosition {...p} />
        <Facts
          rows={[
            ["当前 KV 组", String(r.group)],
            ["对应 Q 头", groupQueries(m, r.group)],
            ["每 Token 缓存元素", `2 × ${m.kvHeads} × ${m.width} = ${perToken}`],
            ["本层 KV 缓存元素", ((r.token + 1) * perToken).toLocaleString("en-US")],
          ]}
        />
      </>
    )
  }
  if (l.draft && phase === "prefill") return <Facts rows={p.ctx.steps.find((s) => s.id === "attn")!.rows} />
  const pool = m.hy4?.flash?.pool
  if (pool && a === "DSA") {
    const budget = () => poolBudget(pool, r.token)
    return (
      <>
        <TokenPosition {...p} />
        <Facts
          rows={
            r.path === 1
              ? [
                  ["每组位置", String(pool.size)],
                  ["历史组上限", String(budget().history)],
                  ["当前组可见位置", String(budget().tail)],
                  ["可读位置上限", String(budget().visible)],
                ]
              : [
                  ["可见位置", String(r.token + 1)],
                  ["每个位置的 KV Latent", String(m.kvRank)],
                  ["每个位置的 RoPE 维度", String(m.rope)],
                  ["可读位置上限", String(budget().visible)],
                ]
          }
        />
        <small>稀疏模式为示意，未运行 Indexer。</small>
      </>
    )
  }
  const plan = sharing(m, l)
  const count = () => slots(r.token, l.ratio)
  const history = () => !!l.ratio && r.path === 1
  const consumers = m.layers.filter((t) => t.index > l.index && (t.kv === l.index || t.selection === l.index))
  const go = (i: number) => c.jump(m.layers[i], "attn")
  return (
    <>
      {a !== "GDN" && a !== "KDA" && <TokenPosition {...p} />}
      {plan.indexOnly && !plan.localIndex && (
        <button class={button} onClick={() => go(l.selection!)}>
          Top-K · L{l.selection}
        </button>
      )}
      {inLoop(m, l) && r.path === 1 ? (
        <Facts
          rows={[
            ["首轮稀疏 KV", `L${l.index}`],
            ["Top-K 上限", String(Math.min(r.token + 1, m.budget))],
            [
              "本轮滑窗",
              `位置 ${windowStart(r.token, m.loop!.window)}–${r.token}（${Math.min(m.loop!.window, r.token + 1)} 个）`,
            ],
          ]}
        />
      ) : a === "MSA" || a === "QSA" ? (
        <Facts
          rows={[
            [
              a === "QSA" ? "完整块" : "当前块之前的历史块",
              String(Math.floor((a === "QSA" ? r.token + 1 : r.token) / m.blockSize!)),
            ],
            ["Top-K 块数", String(attentionPlan(m, l).blocks)],
            [
              a === "QSA" ? "未完成块可见位置" : "当前块内可见位置",
              String(a === "QSA" ? (r.token + 1) % m.blockSize! : (r.token % m.blockSize!) + 1),
            ],
          ]}
        />
      ) : a === "GDN" || a === "KDA" ? (
        <>
          <Facts
            rows={[
              ["卷积缓存位置", String(m.linear!.kernel - 1)],
              ["循环状态数", String(m.linear!.values)],
              [
                "循环状态元素总数",
                (m.linear!.values * m.linear!.kWidth * m.linear!.vWidth).toLocaleString("en-US"),
              ],
            ]}
          />
          <small>{r.path ? "状态矩阵尺寸固定，色块为示意。" : "卷积读取当前输入和之前缓存的位置。"}</small>
        </>
      ) : (a === "DSA" || a === "MLA") && r.path === 0 ? (
        <p class={paragraph}>
          当前可见 {r.token + 1} 个位置
          {a === "DSA" && r.token >= m.budget && `，Top-K 最多保留 ${m.budget} 个`}。KV 低秩维度 {m.kvRank}
          ，另有 {m.kimi?.extraKey ?? m.rope} 个{m.kimi ? "共享 Key（NoPE）" : " RoPE 维度"}。
        </p>
      ) : (
        <PositionStrip m={m} l={l} token={r.token} path={r.path} />
      )}
      {l.ratio > 0 && (
        <button
          type="button"
          class="inline-flex min-h-8 items-center gap-1 text-left text-caption font-medium text-primary hover:underline"
          onClick={() => c.update({ path: history() ? 0 : 1 })}
        >
          {history()
            ? `查看局部滑窗 · ${Math.min(m.window, r.token + 1)} 个位置`
            : `查看${l.ratio === 1 ? "全局" : "压缩"}分支 · 已完成 ${count()} 条`}
          <Icon name="next" />
        </button>
      )}
      {["DSA", "MSA", "QSA", "CSA", "CSA2"].includes(a) && (
        <small class="block text-caption text-soft">上图中的稀疏选中位置为示意，未运行推理。</small>
      )}
      {l.draft && phase === "decode" && (
        <p class={paragraph}>
          另读全部 {m.spark!.block} 个 Draft 位置，选中第 {r.slot + 1} 个 Draft 位置。
        </p>
      )}
      {a === "CSA2" && (plan.reuseKV || plan.reuseTopK || l.candidates !== null) && (
        <div class={refs}>
          {plan.reuseKV && (
            <button class={button} onClick={() => go(l.kv!)}>
              KV · L{l.kv} <Icon name="link" />
            </button>
          )}
          {plan.reuseTopK && (
            <button class={button} onClick={() => go(l.selection!)}>
              Top-K · L{l.selection} <Icon name="link" />
            </button>
          )}
          {l.candidates !== null && (
            <button class={button} onClick={() => go(l.candidates!)}>
              {plan.localIndex ? "直接候选池" : "间接候选池"} · {"L" + l.candidates} <Icon name="link" />
            </button>
          )}
        </div>
      )}
      {(l.candidates !== null || plan.publishes) && (
        <small>
          候选池上限 {m.candidate!.blocks} 块，每块 {m.candidate!.size} 个位置。
        </small>
      )}
      {!l.draft && consumers.length > 0 && (
        <Disclosure class="mt-2" label="复用本层数据" meta={`${consumers.length} 层`}>
          <div class={cn(refs, "my-0")}>
            {consumers.map((t) => (
              <button class={button} onClick={() => go(t.index)}>
                {label(t)} · {t.kv === l.index ? "KV" : ""}
                {t.selection === l.index ? " Top-K" : ""}
              </button>
            ))}
          </div>
        </Disclosure>
      )}
    </>
  )
}

function PartInfo(p: View & { step: Step }) {
  const c = p.c,
    r = c.route,
    { m, l } = p.ctx,
    s = p.step
  switch (s.part) {
    case "engram": {
      if (l.ple) {
        const g = m.gated!
        const taps = () =>
          range(g.kernel)
            .map((i) => r.token - i * g.max)
            .filter((i) => i >= 0)
        return (
          <>
            <TokenPosition {...p} />
            <Facts
              rows={[
                ...range(g.max - 1).map((i): [string, string] => [
                  `${i + 2}-gram 可见位置`,
                  `${Math.max(0, r.token - i - 1)} 至 ${r.token}`,
                ]),
                ["卷积可见位置", taps().join("、")],
              ]}
            />
            <small>
              卷积核有 {g.kernel} 个采样点，间隔 {g.max} 个位置。图中哈希命中为示意。
            </small>
          </>
        )
      }
      const mem = m.memory!
      const examples = memoryExamples(m)
      return (
        <>
          <TokenPosition {...p} />
          {r.token < r.gram + 1 && <small>上下文不足，左侧补齐 {r.gram + 1 - r.token} 个位置。</small>}
          <Facts
            rows={[
              ["Token 区间", `${Math.max(0, r.token - r.gram - 1)} 至 ${r.token}`],
              ["哈希列", `${mem.heads * r.gram} 至 ${mem.heads * (r.gram + 1) - 1}`],
              ["哈希表行数", l.memory!.toLocaleString("en-US")],
              ["拼接维度", String((mem.max - 1) * mem.heads * mem.width)],
              ["Wkv 输出", String((m.streams + 1) * m.dim)],
            ]}
          />
          <div class="mask my-3 flex flex-wrap items-center justify-between gap-2">
            <span class="text-ui text-body">注入示例</span>
            <div class={segmented} role="group" aria-label="注入示例">
              <For each={examples}>
                {(label, i) => (
                  <button
                    type="button"
                    class={segmentedItem}
                    data-injection={i() === 0 ? "on" : "off"}
                    aria-pressed={pressed(r.mask === (i() === 0))}
                    onClick={() => c.update({ mask: i() === 0 })}
                  >
                    {label}
                  </button>
                )}
              </For>
            </div>
          </div>
          <small>
            {r.mask
              ? "经门控加权后写入残差。"
              : m.hy4
                ? "无有效哈希，保留原输入。"
                : `图像 Token（ID ${m.checkpoint!.imageId}）屏蔽注入，保留原输入。`}
            哈希命中为示例。
          </small>
        </>
      )
    }
    case "mhc":
      return m.hy4 || m.gated || m.streams === 1 ? (
        <Facts rows={s.rows} />
      ) : (
        <>
          <Facts
            rows={[
              ["子层", isFFN(s) ? "FFN" : "Attention"],
              ["pre 权重来源", s.pre!],
              ...(s.next ? [["下游 pre 目标", s.next.replace(/ pre$/, "")] as [string, string]] : []),
              ["混合矩阵 C 列", String(r.stream)],
              ["Sinkhorn", m.iterations + " 次"],
            ]}
          />
          <p class={paragraph}>
            p 为读出权重，q 为写回权重，C 为混合矩阵，z 为子层输出。 写回系数为 Sigmoid 输出的两倍。
          </p>
        </>
      )
    case "csa":
      return <AttentionInfo {...p} />
    case "moe":
      return !l.experts ? (
        <Facts rows={s.rows} />
      ) : (
        <>
          <TokenPosition {...p} />
          <div
            role="group"
            aria-label="示例命中的路由专家"
            class="options route my-3 grid grid-cols-[repeat(auto-fit,minmax(36px,1fr))] gap-1.5"
          >
            <For each={c.selected()}>
              {(i) => (
                <button
                  class={cn(toggle, "min-w-0 px-1 font-mono")}
                  aria-label={`查看命中专家 ${i}`}
                  aria-pressed={pressed(i === r.expert)}
                  onClick={() => c.update({ expert: i })}
                >
                  {i}
                </button>
              )}
            </For>
          </div>
          <Facts
            rows={[
              [
                "路由状态",
                r.expert >= l.experts
                  ? "共享分支 #" + (r.expert - l.experts)
                  : `专家 #${r.expert} · ${c.selected().includes(r.expert) ? "示例选中" : "示例未选"}`,
              ],
              ["激活函数", ffnPlan(m, l).activation],
              ["路由缩放系数", String(m.scale)],
            ]}
          />
          <small class="mt-2 block">
            在网格中点击或用方向键查看专家。选中结果按当前位置生成，未运行推理。
            {l.shared ? "共享分支不计入 Top-K 路由数。" : ""}
          </small>
        </>
      )
    case "draft":
      return (
        <>
          <Facts rows={s.rows} />
          <div class={refs}>
            {m.spark!.targets.map((i) => (
              <button class={button} onClick={() => c.jump(m.layers[i], "read")}>
                L{i} 输入 <Icon name="link" />
              </button>
            ))}
          </div>
          {r.phase === "decode" && s.id === "taps" && (
            <p class={paragraph}>Draft 输入由 1 个种子 Token 和 {m.spark!.block - 1} 个噪声位置组成。</p>
          )}
          {s.id === "head" && (
            <p class={paragraph}>
              位置 {r.slot + 1} 使用{!r.slot ? "种子 Token " : "前一位置的输出"}生成偏置。
            </p>
          )}
        </>
      )
  }
}

function Weights(p: View & { step: Step }) {
  const data = metrics(p.ctx.m, p.ctx.l, p.step)
  if (!data) return null
  return (
    <Disclosure class="measure mt-2" label={data.title} meta={`${data.total.toLocaleString("en-US")} 个参数`}>
      <div class="scroll-surface flex flex-wrap items-baseline gap-x-1 overflow-x-auto pb-2 text-ui">
        {/* Allow the outer LatentMoE projection term to wrap without breaking the grouped sum. */}
        {data.formula.split(/(?<=\))(?=\+)/).map((term) => (
          <Formula tex={term} />
        ))}
      </div>
      {data.active !== null && (
        <p class={paragraph}>每个 Token 激活 {data.active.toLocaleString("en-US")} 个投影参数。</p>
      )}
      <small>{data.note} 未估算显存占用。</small>
    </Disclosure>
  )
}

export function Inspector(p: View) {
  const c = p.c,
    r = c.route,
    { m } = p.ctx
  const hub = hf(m)
  const panelId = createUniqueId()
  const related = createMemo(() => {
    const id = r.sourceOp
    if (r.tab === 2 && id) return graphFor(m, p.ctx.l, c.step(), p.ctx.phase).find((op) => op.id === id)
  })
  const sources = createMemo(() => implementations(m, p.ctx.l, c.step(), p.ctx.phase, r.path, related()?.id))
  const hasCommon = createMemo(() => sources().some((s) => s.scope === "common"))
  const showSources = () => hasCommon() || sources().length > 1
  let inspector!: HTMLElement
  function revealImplementations() {
    requestAnimationFrame(() => {
      if (!inspector.isConnected || r.tab !== 2) return
      inspector
        .querySelector<HTMLButtonElement>("nav button[aria-pressed=true]")
        ?.focus({ preventScroll: true })
      inspector.scrollIntoView({ block: "start" })
    })
  }
  createEffect(
    () => r.sourceOp,
    (id) => {
      if (id) revealImplementations()
    },
  )
  const ref = () => {
    if ((m.flash || m.modelType === "deepseek_v4" || m.modelType === "deepseek_v32") && hub && c.step().line)
      return { url: hub + "inference/model.py#L" + c.step().line, label: "model.py" }
    const source = sources()[0]
    if (!source || r.tab === 2 || showSources()) return null
    return {
      url: sourceUrl(source),
      label: sourceLabel(source, true),
    }
  }
  return (
    <aside
      ref={inspector}
      class={cn(
        panel,
        "inspector flex scroll-mt-3 flex-col overflow-hidden max-sm:scroll-mt-14 [&_small]:text-caption [&_small]:text-soft",
        c.step().part,
      )}
      aria-label="机制详情"
    >
      <StableTabs
        panelId={panelId}
        labels={tabs}
        label="详情视图"
        active={r.tab}
        select={(tab) => c.update({ tab })}
      />
      <Show keyed when={c.step()}>
        {(step) => (
          <div
            id={panelId}
            role="region"
            aria-label={tabs[r.tab]}
            class="reading min-w-0 flex-1 p-5 [overflow-wrap:anywhere] max-xl:p-3.5"
            aria-live="polite"
          >
            {r.tab === 2 ? (
              <ImplementationPanel {...p} sources={sources()} related={related()} />
            ) : r.tab === 1 ? (
              <>
                {step.id === "attn" &&
                  p.ctx.phase !== "prefill" &&
                  !["GDN", "KDA"].includes(p.ctx.l.attention) && <TokenPosition {...p} />}
                <TensorPanel {...p} step={step} />
                <Weights {...p} step={step} />
              </>
            ) : (
              <>
                <p class={paragraph}>{step.body}</p>
                <PartInfo {...p} step={step} />
              </>
            )}
          </div>
        )}
      </Show>
      <div class="source flex flex-wrap items-center justify-between gap-2 border-t border-line-subtle bg-surface-subtle/50 px-5 py-1.5 font-mono text-caption text-soft max-xl:px-3.5 max-[360px]:gap-1 max-[360px]:px-2 [&_a]:inline-flex [&_a]:min-h-8 [&_a]:items-center [&_a]:gap-1 [&_a:hover]:text-primary [&_svg]:size-3">
        {hub ? (
          <a target="_blank" rel="noreferrer" href={hub + "config.json"}>
            config.json <Icon name="link" />
          </a>
        ) : (
          <span>本地归档</span>
        )}
        <Show when={r.tab !== 2 && showSources()}>
          <button
            type="button"
            aria-controls={panelId}
            class="inline-flex min-h-8 items-center gap-1 font-sans font-medium text-primary hover:underline"
            onClick={() => {
              c.update({ tab: 2 })
              revealImplementations()
            }}
          >
            {hasCommon() ? "源码与通用算子" : "查看框架源码"} <Icon name="next" />
          </button>
        </Show>
        <Show when={ref()}>
          {(source) => (
            <a target="_blank" rel="noreferrer" href={source().url}>
              {source().label} <Icon name="link" />
            </a>
          )}
        </Show>
      </div>
    </aside>
  )
}

const refs = "refs my-2.5 flex flex-wrap items-center gap-1.5"
