import { createMemo, For, Show } from "solid-js"
import type { View } from "../controller"
import { boundaries, gateDescription, megaDescription } from "../domain/fusion"
import { fusionSources, implementations, type Implementation } from "../domain/mechanisms/sources"
import { label } from "../domain/model"
import type { Op } from "../domain/graph"
import { Icon } from "../visuals"
import { Formula } from "./Formula"
import { SourceGroups, sourceUrl } from "./SourceCard"
import { cn, sectionHeading } from "./styles"

// A graph link may narrow the list, reorder the same anchors, or lead to the unchanged module.
function sourceAction(sources: Implementation[], all: Implementation[]) {
  const same = (a: Implementation, b: Implementation) =>
    a.backend === b.backend &&
    a.kind === b.kind &&
    a.pr === b.pr &&
    a.path === b.path &&
    a.scope === b.scope &&
    a.note === b.note &&
    a.role === b.role &&
    a.title === b.title
  if (sources.length > all.length || !sources.every((s) => all.some((entry) => same(s, entry))))
    return "查看模块源码"
  if (sources.length < all.length) return "查看全部"
  if (sources.some((s, i) => !same(s, all[i]))) return "恢复默认排序"
  return ""
}

export function ImplementationPanel(p: View & { sources: Implementation[]; related?: Op }) {
  const { c } = p,
    { m, l } = p.ctx
  const rules = createMemo(() => boundaries(m, l, c.step().id))
  const enabled = createMemo(() => rules().filter((b) => !b.blocker))
  const direct = () => c.step().id === "ffn" && enabled().some((b) => b.inside)
  const memory = () => !!m.flash && !l.draft && !!l.memory && c.step().id === "memory"
  const action = createMemo(
    () => p.related && sourceAction(p.sources, implementations(m, l, c.step(), p.ctx.phase, c.route.path)),
  )
  return (
    <div class="text-ui">
      <h4 class={sectionHeading}>
        {label(l)} · {c.step().name}
        {l.draft && (p.ctx.phase === "prefill" ? " · Prefill" : " · Decode")}
      </h4>
      <Show when={p.related}>
        {(op) => (
          <div class="mb-3 flex flex-wrap items-baseline gap-x-3 text-caption text-soft">
            <span>
              <code class="font-mono text-caption text-ink">{op().name}</code>
              {action() ? " · 相关源码" : " · 以下为模块源码"}
            </span>
            <Show when={action()}>
              <button
                type="button"
                class="py-1 font-medium text-primary hover:underline"
                onClick={() => c.update({ sourceOp: "" })}
              >
                {action()}
              </button>
            </Show>
          </div>
        )}
      </Show>
      <div class="mb-3">
        <SourceGroups sources={p.sources} />
        <Show when={m.loop || (m.hy4 && !m.hy4.flash)}>
          <p class="mt-3 text-caption leading-relaxed text-soft">
            {m.loop
              ? "当前仅核对了 SGLang 的循环层实现。"
              : "当前未核实该版本的 vLLM Ascend 接入路径，Flash 版本的实现不适用于此处。"}
          </p>
        </Show>
      </div>
      <Show when={!m.loop && p.sources.some((source) => source.kind === "code")}>
        <p class="mb-3 text-caption leading-relaxed text-soft">
          源码链接锁定至所示 commit。实际执行路径取决于后端和运行配置。
        </p>
      </Show>
      {m.spec.quantization && !m.checkpoint && (
        <div class="mb-3 text-caption leading-relaxed text-soft">
          <span title={m.spec.sources.quantization}>Checkpoint 量化 · {m.spec.quantization}</span>
          {m.spec.expertQuantization && <span>，专家 {m.spec.expertQuantization}</span>}
          {m.spec.scale && <span>，缩放格式 {m.spec.scale}</span>}
          <p>具体权重是否量化取决于配置的适用范围与排除项。</p>
        </div>
      )}
      {m.checkpoint && (
        <div class="mb-3 text-caption leading-relaxed text-soft">
          <p>
            权重 {m.checkpoint.format} / {m.checkpoint.scale} /{" "}
            <Formula tex={m.checkpoint.block.join(" \\times ")} />
            ，专家 {m.checkpoint.expert}。
          </p>
          {l.draft && c.step().id === "attn" && (
            <p class="mt-2">
              vLLM 和 vLLM Ascend 将三个阶段的上下文投影合并为 context_wkv_proj，再分别写入 SWA 缓存。
            </p>
          )}
        </div>
      )}
      <Show when={memory() || rules().length > 0}>
        <section class="fusion mt-6 text-caption leading-relaxed text-body">
          <h4 class={sectionHeading}>算子融合 · vLLM Ascend</h4>
          <Show when={memory()}>
            <p class="mb-2">
              <strong class="text-ink">Engram Gate</strong>　{gateDescription}
              否则，NPU 按权重是否旋转及设备能力选择对应的融合门控。条件不符时回退到通用门控。
            </p>
          </Show>
          <For each={rules()}>
            {(b) => (
              <div class="boundary py-1">
                <div class="flex flex-wrap items-baseline justify-between gap-x-3">
                  <strong class="text-ui font-medium text-ink">{b.title}</strong>
                  <span class={cn("font-medium", b.blocker ? "text-status-warn-fg" : "text-status-ok-fg")}>
                    {b.blocker ? "不可融合" : "有条件支持"}
                  </span>
                </div>
                <Show when={b.blocker}>{(reason) => <p>{reason()}</p>}</Show>
              </div>
            )}
          </For>
          <Show when={enabled().length > 0}>
            <p class="mt-2">
              <strong class="text-ink">Mega-mHC</strong>　{megaDescription}
            </p>
            <p class="mt-1.5">
              本层为 {m.streams} 路残差，隐藏维度 {m.dim} 可被 1024 整除，Sinkhorn 迭代 {m.iterations}{" "}
              次，符合结构要求。
            </p>
            <p class="mt-1.5">
              <strong class="text-ink">运行限制</strong>　设备须支持 Mega-mHC，具备 32 或 36 个 Cube 核，且
              DeepGEMM 可用。激活、残差与归一化权重均须为 BF16，不能使用 Masked MC2 图。
              {enabled().some((b) => !b.inside) && "跨层还需传递 mHC 状态和下一层实例。"}
            </p>
            <Show when={direct()}>
              <p class="mt-1.5">
                <strong class="text-ink">专家直写</strong>
                　层内融合可直接写入专家缓冲区。主要条件包括非空输入、MLP TP = 1、内部路由、启用 DeepGEMM
                MegaMoE 并关闭 SP、PCP 和 SuperKernel。直写不可用时回退到普通 Mega-mHC。
              </p>
            </Show>
          </Show>
          <div class="mt-2 flex flex-wrap gap-x-4 font-medium text-primary">
            <For
              each={[
                ...(memory() ? [fusionSources.gate] : []),
                ...(enabled().length ? [fusionSources.requirements] : []),
                fusionSources.boundary,
                ...(direct() ? [fusionSources.direct] : []),
              ]}
            >
              {(source) => (
                <a
                  class="inline-flex min-h-8 items-center gap-1 hover:underline [&_svg]:size-3"
                  href={sourceUrl(source)}
                  target="_blank"
                  rel="noreferrer"
                >
                  {source.title} <Icon name="link" />
                </a>
              )}
            </For>
          </div>
        </section>
      </Show>
    </div>
  )
}
