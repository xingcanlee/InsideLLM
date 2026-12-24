import { poolBudget } from "../domain/mechanisms/hunyuan"
import { StableTabs } from "./StableTabs"
import { sourcePath } from "../domain/mechanisms/sources"
import { cn, panel, button, toggle, paragraph } from "./styles"
import { ChoiceMenu } from "./ChoiceMenu"
import { Formula } from "./Formula"
import { For, Show, createMemo } from "solid-js"
import type { View } from "../controller"
import { denseName, inLoop, label, hf, pressed, slots, windowStart } from "../domain/model"
import { tabs } from "../domain/navigation"
import { isFFN, type Step } from "../domain/steps"
import { boundaries, defaults, gate } from "../domain/fusion"
import { Icon, Positions } from "../visuals"
import { Facts } from "./LayerView"
import { sharing } from "../domain/mechanisms/flash"
import { metrics } from "../domain/metrics"
import catalog from "../generated/catalog.json"

const vllm = `https://github.com/vllm-project/vllm/blob/${catalog.vllm}/vllm/`
const ascend = `https://github.com/vllm-project/vllm-ascend/blob/${catalog.ascend}/vllm_ascend/models/`
function codeLink(p: View, s: Step) {
  const { m, l } = p.ctx
  if (m.hy4) {
    if (s.part === "mhc") return vllm + "models/hy_v4/nvidia/hc.py"
    if (s.part === "engram") return vllm + "models/hy_v4_flash/common/engram.py"
    const family = m.hy4.flash ? "hy_v4_flash" : "hy_v4"
    const file =
      s.part === "moe"
        ? "moe"
        : m.hy4.flash && l.attention === "DSA" && p.c.route.path === 1
          ? "compressed_indexer"
          : "attention"
    return vllm + `models/${family}/nvidia/${file}.py`
  }
  if (m.gated && s.part === "mhc") return vllm + "models/qwen4_exp/common/hyperconnection.py#L213-L255"
  if (l.ple && s.part === "engram") return vllm + "models/qwen4_exp/nvidia/ple_layer.py#L421-L473"
  if (m.swigluOai && s.part === "moe") return vllm + "models/minimax_m3/nvidia/model.py#L425-L643"
  if (m.implementation?.startsWith("models/deepseek_v32/") && s.part !== "csa")
    return vllm + "models/deepseek_v32/nvidia/model.py#L50-L171"
  if (m.modelType === "kimi_k2")
    return (
      vllm +
      m.implementation +
      "#L" +
      (s.part === "csa" ? "939-L1188" : s.part === "moe" ? "247-L457" : "1189-L1369")
    )
  if (m.loop) return m.implementation!
  if (m.kimi && s.part === "csa") return vllm + "models/kimi_k3/nvidia/" + l.attention.toLowerCase() + ".py"
  if (m.implementation) return vllm + m.implementation
  const root = vllm + "models/" + (m.flash ? "deepseek_v41" : m.modelType) + "/"
  if (m.flash) return root + sourcePath(s.id, l.draft, p.ctx.phase, "vllm")
  if (s.part === "csa") return root + "attention.py"
  return root + "nvidia/model.py#L" + (m.modelType === "deepseek_v4" ? 597 : 59)
}
function ascendLink(p: View, s: Step) {
  const { m, l } = p.ctx
  if (m.modelType === "deepseek_v4") return ascend + "deepseek_v4/model.py"
  if (!m.flash) return null
  const base = ascend + "deepseek_v41/"
  return base + sourcePath(s.id, l.draft, p.ctx.phase, "ascend")
}

const switches = [
  ["device", "NPU 型号"],
  ["hbm", "Packed + HBM 权重"],
  ["rotated", "旋转权重"],
  ["cube", "32 / 36 Cube 核"],
  ["bf16", "x、残差、Norm 均 BF16"],
  ["gemm", "DeepGEMM 可用"],
  ["masked", "Masked MC2"],
  ["local", "专家直写条件齐备"],
] as const
function Fusion(p: View) {
  const { c } = p,
    { m, l } = p.ctx
  const state = c.scenario
  const rules = createMemo(() => boundaries(m, l, state))
  const statuses: Record<string, string> = {
    unknown: "待判断",
    eligible: "候选",
    blocked: "已阻断",
    unmapped: "未映射",
  }
  const memory = () => c.step().part === "engram"
  const link = () => ascendLink(p, c.step())
  return (
    <div class="fusion text-[13px]">
      <div class="links my-2.5 flex flex-wrap items-center gap-1.5">
        <a class={button} href={codeLink(p, c.step())} target="_blank" rel="noreferrer">
          {m.loop ? "SGLang" : "vLLM"} <Icon name="link" />
        </a>
        {link() && (
          <a class={button} href={link()!} target="_blank" rel="noreferrer">
            Ascend <Icon name="link" />
          </a>
        )}
      </div>
      {m.checkpoint && (
        <div class="mb-3 text-xs leading-5 text-soft">
          <p>
            权重 {m.checkpoint.format} / {m.checkpoint.scale} /{" "}
            <Formula tex={m.checkpoint.block.join(" \\times ")} />
            ，专家 {m.checkpoint.expert}。BF16 条件检查激活、残差和归一化权重。
          </p>
          {memory() && <p>使用 A3 旋转权重时，门控前需还原 QuaRot 旋转。</p>}
          {l.draft && c.step().id === "attn" && (
            <p class="mt-2">
              vLLM 和 Ascend 将三个阶段的上下文投影合并为 context_wkv_proj，再分别写入 SWA 缓存。
            </p>
          )}
        </div>
      )}
      <Show
        when={rules().length > 0}
        fallback={
          <p class={paragraph}>当前路径尚未建立可判定的融合规则。可通过实现链接核对运行时的融合情况。</p>
        }
      >
        <h4 class="mt-4 text-sm font-semibold">Ascend · Mega-mHC</h4>
        {memory() && (
          <code class="mt-2 block rounded-md bg-wash px-3 py-2 text-center text-xs text-accent">
            {gate(state)}
          </code>
        )}
        <For each={rules()}>
          {(b) => (
            <div
              class={cn(
                "boundary my-2 rounded-md bg-slate-50 p-3 [&_p]:mb-0",
                b.status,
                b.status === "blocked" && "bg-orange-50",
                b.status === "eligible" && "bg-teal-50",
              )}
            >
              <strong>{b.title}</strong>
              <p class={paragraph}>
                {statuses[b.status]} · {b.reason}
              </p>
              {b.inside && b.status !== "blocked" && (
                <small>
                  专家直写 ·{" "}
                  {state.local === "no"
                    ? "不满足，仍可通用融合"
                    : state.local === "yes" && b.status === "eligible"
                      ? "候选"
                      : "条件未知"}
                </small>
              )}
            </div>
          )}
        </For>
        <details>
          <summary class="my-3 text-[13px] font-[550] text-primary">设置判断条件</summary>
          {switches.map(
            ([key, text]) =>
              (memory() || (key !== "hbm" && key !== "rotated")) && (
                <div class="conditionRow flex items-center justify-between gap-1.5 py-1 text-xs">
                  {text}
                  <ChoiceMenu
                    label={text}
                    value={state[key]}
                    choices={[
                      { id: "unknown", label: "未知" },
                      ...(key === "device"
                        ? [
                            { id: "A3", label: "A3" },
                            { id: "A5", label: "A5" },
                          ]
                        : [
                            { id: "yes", label: "是" },
                            { id: "no", label: "否" },
                          ]),
                    ]}
                    onSelect={(value) =>
                      c.setScenario((r) => {
                        if (key === "device") r.device = value as typeof state.device
                        else r[key] = value as typeof state.bf16
                      })
                    }
                  />
                </div>
              ),
          )}
          <p class={paragraph}>
            专家直写要求当前实现支持直写，关闭 SP 和 PCP，并将 MLP TP 设为
            1。运行时还会检查输入是否为空、返回值是否有效。跨层融合要求下一层及其状态可用。
          </p>
          <button class={cn(button, "mt-2")} onClick={() => c.setScenario(() => ({ ...defaults }))}>
            清空假设
          </button>
        </details>
        <small>基于所列源码版本进行静态分析，实际调用取决于运行时配置。</small>
      </Show>
    </div>
  )
}

function TokenPosition(p: View) {
  const { c } = p
  return (
    <label class={cn(field, "tokenPosition samples")}>
      示例位置
      <input
        type="number"
        aria-label="Token 位置"
        min="0"
        max={p.ctx.m.context - 1}
        value={c.route.token}
        onChange={(e) => {
          const el = e.currentTarget
          if (el.validity.valid && el.value !== "") c.token(el.valueAsNumber)
          else el.value = String(c.route.token)
        }}
        onKeyDown={(e) => {
          if (e.key === "Enter") e.currentTarget.blur()
        }}
      />
    </label>
  )
}

function AttentionInfo(p: View) {
  const { m, l, phase } = p.ctx,
    c = p.c,
    r = c.route,
    a = l.attention
  if (a === "GQA") {
    return (
      <Facts
        rows={[
          ["查询头", String(m.heads)],
          ["KV 头", String(m.kvHeads)],
          ["每头维度", String(m.width)],

          ["每 Token 缓存元素", String(2 * m.kvHeads * m.width)],
        ]}
      />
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
          rows={[
            ["每组位置", String(pool.size)],
            ["历史组上限", String(budget().history)],
            ["当前组可见位置", String(budget().tail)],
            ["可读位置上限", String(budget().visible)],
          ]}
        />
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
      {plan.indexOnly && (
        <button class={button} disabled={plan.localIndex} onClick={() => go(l.selection!)}>
          Top-K · {plan.localIndex ? "本层" : "L" + l.selection}
        </button>
      )}
      {inLoop(m, l) && r.path === 1 ? (
        <Facts
          rows={[
            ["首轮稀疏 KV", `L${l.index}`],
            ["Top-K 上限", String(Math.min(r.token + 1, m.budget))],
            ["本轮滑窗", String(Math.min(m.loop!.window, r.token + 1))],
          ]}
        />
      ) : a === "MSA" || a === "QSA" ? (
        <Facts
          rows={[
            ["可见位置", String(r.token + 1)],
            ["完整块", String(Math.floor((r.token + 1) / m.blockSize!))],
            [
              a === "QSA" ? "未完成块可见位置" : "当前块内可见位置",
              String(a === "QSA" ? (r.token + 1) % m.blockSize! : (r.token % m.blockSize!) + 1),
            ],
          ]}
        />
      ) : a === "GDN" || a === "KDA" ? (
        <p class={paragraph}>
          {r.path
            ? "递归状态随序列更新，存储量取决于头数和状态宽度。"
            : "因果卷积沿位置轴处理最近 " + m.linear!.kernel + " 个位置。"}
        </p>
      ) : (a === "DSA" || a === "MLA") && r.path === 0 ? (
        <p class={paragraph}>
          KV 秩 {m.kvRank}，另有 {m.kimi?.extraKey ?? m.rope} 个{m.kimi ? "共享键分量（NoPE）" : " RoPE 分量"}
          。
        </p>
      ) : history() && !count() ? (
        <p class={paragraph}>还没有完整的压缩槽。</p>
      ) : (
        <>
          <Positions
            sample={r.token % 4}
            history={(history() && a !== "HCA") || a === "DSA"}
            start={history() ? 0 : windowStart(r.token, m.window || m.context)}
            end={history() ? count() - 1 : r.token}
          />
          {history() && (
            <p class={paragraph}>
              已完成 {count()} 个槽，{a === "HCA" ? "全部参与" : `最多选取 ${Math.min(count(), m.budget)} 个`}
              。图中位置按比例缩略。
            </p>
          )}
        </>
      )}
      {history() && a !== "HCA" && <small>稀疏命中位置为示例，未运行推理。</small>}
      {!l.draft && m.window > 0 && <small>环形写入槽 {r.token % m.window}</small>}
      {l.draft && phase === "decode" && (
        <p class={paragraph}>
          另读全部 {m.spark!.block} 个草稿位置，当前示例位置 {r.slot + 1}。
        </p>
      )}
      {a === "CSA2" && (
        <div class="refs my-2.5 flex flex-wrap items-center gap-1.5 [&>button]:disabled:border-pale [&>button]:disabled:bg-wash [&>button]:disabled:text-accent [&>button]:disabled:opacity-100">
          <button class={button} disabled={plan.producer} onClick={() => go(l.kv!)}>
            KV · {plan.producer ? "本层" : "L" + l.kv}
          </button>
          <button class={button} disabled={plan.localIndex} onClick={() => go(l.selection!)}>
            Top-K · {plan.localIndex ? "本层" : "L" + l.selection}
          </button>
          {l.candidates !== null && (
            <button class={button} onClick={() => go(l.candidates!)}>
              {plan.localIndex ? "直接" : "间接"}候选 · {"L" + l.candidates} <Icon name="link" />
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
        <details>
          <summary class="my-3 text-[13px] font-[550] text-primary">
            复用本层数据
            <span class="ml-2 rounded bg-slate-100 px-1.5 py-0.5 text-xs font-normal text-soft">
              {consumers.length} 层
            </span>
          </summary>
          <div class="refs my-2.5 flex flex-wrap items-center gap-1.5 [&>button]:disabled:border-pale [&>button]:disabled:bg-wash [&>button]:disabled:text-accent [&>button]:disabled:opacity-100">
            {consumers.map((t) => (
              <button class={button} onClick={() => go(t.index)}>
                {label(t)} · {t.kv === l.index ? "KV" : ""}
                {t.selection === l.index ? " Top-K" : ""}
              </button>
            ))}
          </div>
        </details>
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
      if (l.ple) return <Facts rows={s.rows} />
      const mem = m.memory!
      return (
        <>
          <TokenPosition {...p} />
          {r.token < r.gram + 1 && <small>上下文不足，左侧补齐 {r.gram + 1 - r.token} 个位置。</small>}
          <Facts
            rows={[
              ["Token 区间", `${Math.max(0, r.token - r.gram - 1)} 至 ${r.token}`],
              ["哈希列", `${mem.heads * r.gram} 至 ${mem.heads * (r.gram + 1) - 1}`],
              ["表行数", l.memory!.toLocaleString("en-US")],
              ["拼接维度", String((mem.max - 1) * mem.heads * mem.width)],
              ["Wkv 输出", String(5 * m.dim)],
            ]}
          />
          <label class="mask mt-4 flex cursor-pointer items-center gap-2 text-[13px] accent-accent">
            <input
              type="checkbox"
              checked={r.mask}
              onChange={(e) => c.update({ mask: e.currentTarget.checked })}
            />{" "}
            启用当前 Token 的门控注入
          </label>
          <small>
            {m.hy4 ? "无有效哈希时跳过注入。" : `图像 Token（ID ${m.checkpoint?.imageId}）等位置关闭注入。`}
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
              ["读出 pre 来源", s.pre!],
              ...(s.next ? [["生成 pre 交给", s.next.replace(/ pre$/, "")] as [string, string]] : []),
              ["comb 矩阵列", String(r.stream)],
              ["Sinkhorn", m.iterations + " 次"],
            ]}
          />
          <p class={paragraph}>
            p 为读出权重，q 为写回权重，C 为混合矩阵，z 为子层输出。
            {m.flash && "写回系数为 Sigmoid 输出的两倍。"}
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
          <div class="options route my-3 grid grid-cols-[repeat(auto-fit,minmax(36px,1fr))] gap-1.5">
            <For each={c.selected()}>
              {(i) => (
                <button
                  class={cn(toggle, "min-w-0 px-1 font-mono")}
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
                  ? "共享分支"
                  : c.selected().includes(r.expert)
                    ? "示例选中"
                    : "示例未选",
              ],
              ["激活函数", denseName(m)],
              ["路由缩放", String(m.scale)],
            ]}
          />
          <label class={cn(field, "expertPick")}>
            专家编号
            <input
              aria-label="专家编号"
              type="number"
              min={0}
              max={l.experts - 1}
              value={r.expert >= l.experts ? "" : r.expert}
              placeholder="Shared"
              onChange={(e) => {
                const input = e.currentTarget
                if (input.validity.valid && Number.isInteger(input.valueAsNumber))
                  c.update({ expert: input.valueAsNumber })
                else input.value = r.expert >= l.experts ? "" : String(r.expert)
              }}
              onKeyDown={(e) => {
                if (e.key === "Enter") e.currentTarget.blur()
              }}
            />
          </label>
          <p class={paragraph}>橙色格为示例选中的专家。{l.shared ? "共享分支不占路由名额。" : ""}</p>
        </>
      )
    case "draft":
      return (
        <>
          <Facts rows={s.rows} />
          <div class="refs my-2.5 flex flex-wrap items-center gap-1.5 [&>button]:disabled:border-pale [&>button]:disabled:bg-wash [&>button]:disabled:text-accent [&>button]:disabled:opacity-100">
            {m.spark!.targets.map((i) => (
              <button class={button} onClick={() => c.jump(m.layers[i], "read")}>
                L{i} 输入 <Icon name="link" />
              </button>
            ))}
          </div>
          {r.phase === "decode" && s.id === "taps" && (
            <p class={paragraph}>草稿输入由 1 个种子 Token 和 {m.spark!.block - 1} 个噪声位置组成。</p>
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
    <details class="measure scroll-surface overflow-auto [&>.formula]:my-3 [&>.formula]:block">
      <summary class="my-3 text-[13px] font-[550] text-primary">
        {data.title}
        <span class="ml-2 font-normal text-soft">{data.total.toLocaleString("en-US")} 个参数</span>
      </summary>
      <Formula tex={data.formula} />
      {data.active !== null && (
        <p class={paragraph}>每个 Token 激活 {data.active.toLocaleString("en-US")} 个投影参数。</p>
      )}
      <small>{data.note} 未估算显存占用。</small>
    </details>
  )
}

export function Inspector(p: View) {
  const c = p.c,
    r = c.route,
    { m } = p.ctx
  const hub = hf(m)
  const ref = () =>
    m.implementation ? codeLink(p, c.step()) : hub && hub + "inference/model.py#L" + c.step().line
  return (
    <aside
      class={cn(
        panel,
        "inspector flex flex-col overflow-hidden [&_small]:text-xs [&_small]:text-soft",
        c.step().part,
      )}
      aria-label="机制详情"
    >
      <StableTabs labels={tabs} label="详情视图" active={r.tab} select={(tab) => c.update({ tab })} />
      <Show keyed when={c.step()}>
        {(step) => (
          <div class="reading min-w-0 flex-1 p-5 [overflow-wrap:anywhere] max-xl:p-3.5" aria-live="polite">
            {r.tab === 2 ? (
              <Fusion {...p} />
            ) : (
              <>
                {r.tab === 1 ? (
                  <>
                    <p class={paragraph}>单个 Token 的逻辑维度，省略批次和序列轴。</p>
                    <Facts rows={step.rows} />
                  </>
                ) : (
                  <>
                    <p class={paragraph}>{step.body}</p>
                    <PartInfo c={c} ctx={p.ctx} step={step} />
                  </>
                )}
                <Weights c={c} ctx={p.ctx} step={step} />
              </>
            )}
          </div>
        )}
      </Show>
      <div class="source mx-3 flex items-center justify-between gap-1 border-t border-line py-3 font-mono text-xs text-soft [&_a:hover]:text-primary [&_svg]:inline [&_svg]:size-3">
        {hub ? (
          <a target="_blank" rel="noreferrer" href={hub + "config.json"}>
            config.json <Icon name="link" />
          </a>
        ) : (
          <span>本地归档</span>
        )}
        <Show when={ref()}>
          {(url) => (
            <a target="_blank" rel="noreferrer" href={url()}>
              {m.loop ? "SGLang" : m.implementation ? "vLLM" : "model.py"} <Icon name="link" />
            </a>
          )}
        </Show>
      </div>
    </aside>
  )
}

const field =
  "my-3 flex items-center justify-between gap-2 text-[13px] text-body [&_input]:w-25 [&_input]:rounded-md [&_input]:border [&_input]:border-line [&_input]:px-2 [&_input]:py-1 [&_input]:font-mono"
