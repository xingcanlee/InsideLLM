import { For, Show, createMemo } from "solid-js"
import type { View } from "../controller"
import { hf, pressed, range, slots, tracks, windowStart } from "../domain/model"
import { tabs } from "../domain/navigation"
import { isFFN, paths, type Step } from "../domain/steps"
import { boundaries, defaults, gate } from "../domain/fusion"
import { Icon, Positions } from "../visuals"
import { Facts } from "./LayerView"
import { metrics } from "../domain/metrics"
import catalog from "../generated/catalog.json"

const categories = {
  engram: "MEMORY",
  mhc: "RESIDUAL",
  moe: "FEED-FORWARD",
  csa: "ATTENTION",
  draft: "DSPARK",
}
const vllm = `https://github.com/vllm-project/vllm/blob/${catalog.vllm}/vllm/`
const ascend = `https://github.com/vllm-project/vllm-ascend/blob/${catalog.ascend}/vllm_ascend/models/`
function codeLink(p: View, s: Step) {
  const { m, l } = p.ctx
  if (m.id === "qwen35-moe") return vllm + "model_executor/models/qwen3_5.py#L126-L200"
  if (m.id === "qwen3-moe") return vllm + "model_executor/models/qwen3_moe.py#L251-L435"
  if (m.id === "qwen3-8b") return vllm + "model_executor/models/qwen3.py#L133-L315"
  const root =
    vllm + "models/" + { dsv41: "deepseek_v41", dsv4: "deepseek_v4", dsv32: "deepseek_v32" }[m.id] + "/"
  if (l.draft) return root + "nvidia/dspark.py#L211-L236"
  if (s.part === "engram") return root + "common/engram.py#L374-L444"
  if (s.part === "csa") return root + "attention.py" + (m.id === "dsv41" ? "#L411-L456" : "")
  return root + "nvidia/model.py#L" + (m.id === "dsv41" ? 370 : m.id === "dsv4" ? 597 : 59)
}
function ascendLink(p: View, s: Step) {
  const { m, l } = p.ctx
  if (m.id === "dsv4") return ascend + "deepseek_v4/model.py"
  if (m.id !== "dsv41") return null
  const base = ascend + "deepseek_v41/"
  if (l.draft) return base + "dspark.py#L344-L358"
  if (s.part === "engram") return base + "engram/layer.py#L72-L106"
  if (s.part === "csa") return base + "model.py#L702-L757"
  return base + "model.py#L1317-L1375"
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
    <div class="fusion">
      <div class="links">
        <a href={codeLink(p, c.step())} target="_blank" rel="noreferrer">
          vLLM ↗
        </a>
        {link() && (
          <a href={link()!} target="_blank" rel="noreferrer">
            Ascend ↗
          </a>
        )}
      </div>
      <Show
        when={rules().length > 0}
        fallback={<p>当前路径尚未建立可判定的融合规则。可从上方实现入口核对，不代表运行时没有融合。</p>}
      >
        <h4>Ascend · Mega-mHC</h4>
        {memory() && <code>{gate(state)}</code>}
        <For each={rules()}>
          {(b) => (
            <div class={`boundary ${b.status}`}>
              <strong>{b.title}</strong>
              <p>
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
          <summary>设置判断条件</summary>
          {switches.map(
            ([key, text]) =>
              (memory() || (key !== "hbm" && key !== "rotated")) && (
                <label>
                  {text}
                  <select
                    value={state[key]}
                    onChange={(e) => {
                      const value = e.currentTarget.value
                      c.setScenario((r) => {
                        if (key === "device") r.device = value as typeof state.device
                        else r[key] = value as typeof state.bf16
                      })
                    }}
                  >
                    <option value="unknown">未知</option>
                    {key === "device" ? (
                      <>
                        <option>A3</option>
                        <option>A5</option>
                      </>
                    ) : (
                      <>
                        <option value="yes">是</option>
                        <option value="no">否</option>
                      </>
                    )}
                  </select>
                </label>
              ),
          )}
          <p>
            专家直写另需方法可用、无 SP / PCP、MLP
            TP=1、非空输入并返回有效结果。跨层候选假定下一层和状态可用。
          </p>
          <button onClick={() => c.setScenario(() => ({ ...defaults }))}>清空假设</button>
        </details>
        <small>按固定源码静态分析，实际调用取决于运行时。</small>
      </Show>
    </div>
  )
}

function AttentionInfo(p: View) {
  const { m, l, phase } = p.ctx,
    c = p.c,
    r = c.route,
    a = l.attention
  const count = () => slots(r.token, l.ratio)
  const history = () => !!l.ratio && r.path === 1
  const consumers = m.layers.filter((t) => t.index > l.index && (t.kv === l.index || t.selection === l.index))
  const go = (i: number) => c.jump(m.layers[i], "attn")
  return (
    <>
      <h4>{l.draft && phase === "prefill" ? "上下文写入" : "Query " + r.token + " · " + a}</h4>
      {paths(m, l).length > 1 && (
        <div class="options">
          {paths(m, l).map((text, i) => (
            <button aria-pressed={pressed(i === r.path)} onClick={() => c.update({ path: i })}>
              {text}
            </button>
          ))}
        </div>
      )}
      {a === "GDN" ? (
        <p>
          {r.path
            ? "递归状态随序列更新，存储量取决于头数和状态宽度。"
            : "因果卷积沿位置轴处理最近 " + m.linear!.kernel + " 个位置。"}
        </p>
      ) : a === "GQA" && r.path === 1 ? (
        <p>每组共享一个 K 和 V，共 {m.kvHeads} 组。</p>
      ) : a === "DSA" && r.path === 0 ? (
        <p>
          KV 秩 {m.kvRank}，另有 {m.rope} 个 RoPE 分量。
        </p>
      ) : history() && !count() ? (
        <p>还没有完整的压缩槽。</p>
      ) : (
        <>
          <Positions
            sample={r.token % 4}
            history={(history() && a !== "HCA") || a === "DSA"}
            start={history() ? 0 : windowStart(r.token, m.window || m.context)}
            end={history() ? count() - 1 : r.token}
          />
          {history() && (
            <p>
              已完成 {count()} 个槽，{a === "HCA" ? "全部参与" : `最多选取 ${Math.min(count(), m.budget)} 个`}
              。图中位置按比例缩略。
            </p>
          )}
        </>
      )}
      {!l.draft && (
        <small>
          {phase === "prefill"
            ? "Prefill · 截至此位置有 " + (r.token + 1) + " 个因果查询。"
            : a === "GDN"
              ? "Decode · 增量更新递归状态。"
              : m.window
                ? "Decode · 环形写入槽 " + (r.token % m.window) + "。"
                : "Decode · 新增一个查询，追加 KV。"}
        </small>
      )}
      {l.draft && phase === "decode" && (
        <p>
          另读全部 {m.spark!.block} 个草稿位置，当前示例位置 {r.slot + 1}。
        </p>
      )}
      {a === "CSA2" && (
        <div class="refs">
          <button disabled={l.kv === l.index} onClick={() => go(l.kv!)}>
            KV · {l.kv === l.index ? "本层" : "L" + l.kv + " ↗"}
          </button>
          <button disabled={l.selection === l.index} onClick={() => go(l.selection!)}>
            Top-K · {l.selection === l.index ? "本层" : "L" + l.selection + " ↗"}
          </button>
          {l.candidates !== null && (
            <button onClick={() => go(l.candidates!)}>
              {l.selection === l.index ? "直接" : "间接"}候选 · L{l.candidates} ↗
            </button>
          )}
        </div>
      )}
      {(l.candidates !== null || m.candidate?.source === l.index) && (
        <small>
          候选池上限 {m.candidate!.blocks} 块，每块 {m.candidate!.size} 个位置。
        </small>
      )}
      {!l.draft && consumers.length > 0 && (
        <details>
          <summary>复用本层数据 · {consumers.length} 层</summary>
          <div class="refs">
            {consumers.map((t) => (
              <button onClick={() => go(t.index)}>
                L{t.index} · {t.kv === l.index ? "KV" : ""}
                {t.selection === l.index ? " 索引" : ""}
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
      const mem = m.memory!
      return (
        <>
          <h4>N-gram 查表</h4>
          {r.token < r.gram + 1 && <small>上下文不足，左侧补齐 {r.gram + 1 - r.token} 个位置。</small>}
          <div class="options">
            {range(mem.max - 1).map((i) => (
              <button aria-pressed={pressed(i === r.gram)} onClick={() => c.update({ gram: i })}>
                {i + 2}-gram
              </button>
            ))}
          </div>
          <Facts
            rows={[
              ["Token 区间", `${Math.max(0, r.token - r.gram - 1)}–${r.token}`],
              ["哈希列", `${mem.heads * r.gram}–${mem.heads * (r.gram + 1) - 1}`],
              ["表行数", l.memory!.toLocaleString("en-US")],
              ["拼接维度", String((mem.max - 1) * mem.heads * mem.width)],
              ["Wkv 输出", String(5 * m.dim)],
            ]}
          />
          <label class="mask">
            <input
              type="checkbox"
              checked={r.mask}
              onChange={(e) => c.update({ mask: e.currentTarget.checked })}
            />{" "}
            启用当前 Token 的门控注入
          </label>
        </>
      )
    }
    case "mhc":
      return m.streams === 1 ? (
        <Facts rows={s.rows} />
      ) : (
        <>
          <h4>输出流</h4>
          <div class="options">
            {tracks.map((i) => (
              <button aria-pressed={pressed(i === r.stream)} onClick={() => c.update({ stream: i })}>
                y{i}
              </button>
            ))}
          </div>
          <Facts
            rows={[
              ["子层", isFFN(s) ? "FFN" : "Attention"],
              ["读出 pre 来源", s.sub],
              ["comb 矩阵列", String(r.stream)],
              ["Sinkhorn", m.iterations + " 次"],
            ]}
          />
          <p>C 表示混合矩阵，z 为子层输出。高亮列对应写回的输出流。</p>
        </>
      )
    case "csa":
      return <AttentionInfo {...p} />
    case "moe":
      return !l.experts ? (
        <Facts rows={s.rows} />
      ) : (
        <>
          <h4>
            Token {r.token} · {l.hash ? "哈希" : "路由"}示意
          </h4>
          <div class="options route">
            <For each={c.selected()}>
              {(i) => (
                <button aria-pressed={pressed(i === r.expert)} onClick={() => c.update({ expert: i })}>
                  {i}
                </button>
              )}
            </For>
          </div>
          <Facts
            rows={[
              [
                "路由状态",
                r.expert === l.experts
                  ? "共享分支"
                  : c.selected().includes(r.expert)
                    ? "示例选中"
                    : "示例未选",
              ],
              ["激活函数", "SwiGLU"],
              ["路由缩放", String(m.scale)],
            ]}
          />
          <label class="expertPick">
            专家编号
            <input
              aria-label="专家编号"
              type="number"
              min={0}
              max={l.experts - 1}
              value={r.expert === l.experts ? "" : r.expert}
              placeholder="Shared"
              onChange={(e) => {
                const input = e.currentTarget
                if (input.validity.valid && Number.isInteger(input.valueAsNumber))
                  c.update({ expert: input.valueAsNumber })
                else input.value = r.expert === l.experts ? "" : String(r.expert)
              }}
              onKeyDown={(e) => {
                if (e.key === "Enter") e.currentTarget.blur()
              }}
            />
          </label>
          <p>橙色格为示例选中的专家。{l.shared ? "共享分支不占路由名额。" : ""}</p>
        </>
      )
    case "draft":
      return (
        <>
          <Facts rows={s.rows} />
          <div class="refs">
            {m.spark!.targets.map((i) => (
              <button onClick={() => c.jump(m.layers[i], "read")}>L{i} 输入 ↗</button>
            ))}
          </div>
          {r.phase === "decode" && s.id === "taps" && (
            <p>草稿输入由 1 个种子 Token 和 {m.spark!.block - 1} 个噪声位置组成。</p>
          )}
          {s.id === "head" && (
            <p>
              位置 {r.slot + 1} 使用{!r.slot ? "种子 Token" : "前一位置的输出"}生成偏置。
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
    <details class="measure">
      <summary>
        {data.title} · {data.total.toLocaleString("en-US")} 参数
      </summary>
      <code>{data.formula}</code>
      {data.active !== null && <p>每 Token 涉及 {data.active.toLocaleString("en-US")} 个投影参数。</p>}
      <small>{data.note} 按逻辑参数计数，不推算显存。</small>
    </details>
  )
}

export function Inspector(p: View) {
  const c = p.c,
    r = c.route,
    { m } = p.ctx
  const ref = () =>
    m.name.startsWith("Qwen") ? codeLink(p, c.step()) : hf(m) + "inference/model.py#L" + c.step().line
  return (
    <aside class={`inspector pane ${c.step().part} ${c.sheet() ? "sheet" : ""}`} aria-label="机制详情">
      <nav>
        {tabs.map((tab, i) => (
          <button aria-pressed={pressed(r.tab === i)} onClick={() => c.update({ tab: i })}>
            {tab}
          </button>
        ))}
        <button class="closeSheet" aria-label="关闭详情" onClick={c.close}>
          <Icon name="close" />
        </button>
      </nav>
      <Show keyed when={c.step()}>
        {(step) => (
          <div class="reading" aria-live="polite">
            <div class="eyeline">
              {categories[step.part]}{" "}
              <span>
                {c.index() + 1} / {p.ctx.steps.length}
              </span>
            </div>
            <h2>{step.name}</h2>
            {r.tab === 2 ? (
              <Fusion {...p} />
            ) : (
              <>
                {r.tab === 1 ? (
                  <>
                    <p>单个 Token 的逻辑维度，省略批次和序列轴。</p>
                    <Facts rows={step.rows} />
                  </>
                ) : (
                  <>
                    <p>{step.body}</p>
                    <PartInfo c={c} ctx={p.ctx} step={step} />
                  </>
                )}
                <Weights c={c} ctx={p.ctx} step={step} />
                <code>{step.id === "memory" && !r.mask ? "gate = 0 → x′ = x" : step.formula}</code>
              </>
            )}
          </div>
        )}
      </Show>
      <div class="source">
        <button
          class="openGraph"
          onClick={() => {
            c.close()
            c.update({ op: "root" })
          }}
        >
          <Icon name="expand" />
          算子图
        </button>
        <a target="_blank" rel="noreferrer" href={hf(m) + "config.json"}>
          config.json ↗
        </a>
        <a target="_blank" rel="noreferrer" href={ref()}>
          {m.name.startsWith("Qwen") ? "vLLM" : "model.py"} ↗
        </a>
      </div>
    </aside>
  )
}
