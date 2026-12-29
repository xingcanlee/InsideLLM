import { createMemo, For, Show } from "solid-js"
import { sourceRoles, type Implementation } from "../domain/mechanisms/sources"
import catalog from "../generated/catalog.json"
import { Icon } from "../visuals"
import { Disclosure } from "./Disclosure"

const repositories = {
  vLLM: { url: "https://github.com/vllm-project/vllm", revision: catalog.vllm, root: "vllm" },
  Ascend: {
    url: "https://github.com/vllm-project/vllm-ascend",
    revision: catalog.ascend,
    root: "vllm_ascend",
  },
  SGLang: { ...catalog.sglang, root: "python/sglang/srt" },
}
export function sourceUrl(source: Implementation): string {
  if (source.kind === "article") return source.path
  const { url, revision, root } = repositories[source.backend]
  return `${url}/blob/${revision}/${root}/${source.path}`
}

export function sourceLabel(source: Implementation, compact = false) {
  const name = source.backend === "Ascend" ? "vLLM Ascend" : source.backend
  if (source.kind === "article") return name + " · 技术说明"
  if (source.backend === "SGLang" && source.pr)
    return "SGLang · PR 源码" + (compact ? "" : ` #${catalog.sglang.pull}`)
  return name + (compact ? "" : " · 源码")
}

function SourceCard(p: { source: Implementation }) {
  const code = () => p.source.kind === "code"
  const file = createMemo(() => p.source.path.split("/").at(-1)!.split("#"))
  // Prefer breaks at Python name boundaries. Keep the arrow with the final word.
  const name = createMemo(() => {
    const parts = p.source.title.split(/(?<=[._ ])|(?<=[a-z])(?=[A-Z])/)
    return { prefix: parts.slice(0, -1), last: parts.at(-1) }
  })
  return (
    <div data-source-role={p.source.role} class="min-w-0 text-caption [overflow-wrap:anywhere]">
      <a
        href={sourceUrl(p.source)}
        target="_blank"
        rel="noreferrer"
        title={p.source.path}
        class="group block w-fit max-w-full py-1 text-primary hover:text-primary-hover"
      >
        <Show when={!code()}>
          <span class="block font-semibold">{sourceLabel(p.source)}</span>
        </Show>
        <span class="font-mono font-medium underline-offset-2 group-hover:underline group-focus-visible:underline">
          <For each={name().prefix}>
            {(piece) => (
              <>
                {piece}
                <wbr />
              </>
            )}
          </For>
          <span class="whitespace-nowrap [&_svg]:ml-1 [&_svg]:inline-block [&_svg]:size-3.5 [&_svg]:align-[-0.12em]">
            {name().last}
            <Icon name="link" />
          </span>
        </span>
        <Show when={code()}>
          <span class="mt-0.5 flex flex-wrap items-baseline gap-x-2 text-soft">
            <Show when={p.source.role}>{(role) => <span class="text-body">{sourceRoles[role()]}</span>}</Show>
            <code class="min-w-0 font-mono text-caption">
              {file()[0]}
              <Show when={file()[1]}>
                {(line) => (
                  <>
                    <wbr />
                    <span class="whitespace-nowrap">#{line()}</span>
                  </>
                )}
              </Show>
            </code>
          </span>
        </Show>
      </a>
      <Show when={p.source.note}>
        <p class="max-w-[62ch] leading-relaxed text-body">{p.source.note}</p>
      </Show>
    </div>
  )
}

function RelatedSources(p: { sources: Implementation[] }) {
  return (
    <div class="relative grid min-w-0 gap-3 before:absolute before:inset-y-0 before:-left-3.5 before:border-l before:border-line">
      <For each={p.sources}>{(source) => <SourceCard source={source} />}</For>
    </div>
  )
}

// Keep the branch-specific order supplied by the domain. Articles never count as code.
export function SourceGroups(p: { sources: Implementation[] }) {
  const common = createMemo(() => p.sources.filter((s) => s.kind === "code" && s.scope === "common"))
  const groups = createMemo(() => {
    const byBackend = new Map<Implementation["backend"], Implementation[]>()
    for (const item of p.sources) {
      if (item.kind !== "code" || item.scope === "common") continue
      const group = byBackend.get(item.backend)
      if (group) group.push(item)
      else byBackend.set(item.backend, [item])
    }
    return [...byBackend.values()]
  })
  return (
    <div class="links grid min-w-0 gap-5">
      <Show when={!groups().length && !common().length}>
        <p class="text-caption text-soft">当前模块暂无已核对的框架源码。</p>
      </Show>
      <For each={groups()}>
        {([main, ...rest]) => {
          const revision = repositories[main.backend].revision
          return (
            <section data-backend={main.backend} class="min-w-0">
              <h5 class="mb-0.5 flex flex-wrap items-baseline justify-between gap-x-2 text-ui font-semibold text-ink">
                {sourceLabel(main)}
                <code class="font-mono text-caption font-normal text-soft" title={revision}>
                  {revision.slice(0, 8)}
                </code>
              </h5>
              <SourceCard source={main} />
              <Show when={rest.length > 0}>
                <Disclosure
                  class="mt-0.5"
                  label="相关源码"
                  meta={`${rest.length} 处`}
                  ariaLabel={`相关源码 ${rest.length} 处（${sourceLabel(main, true)}）`}
                >
                  <RelatedSources sources={rest} />
                </Disclosure>
              </Show>
              <Show when={main.pr}>
                <p class="mt-1 text-caption text-soft">收录时此 PR 尚未合并，链接锁定至核对过的 commit。</p>
              </Show>
            </section>
          )
        }}
      </For>
      <Show when={common()[0]} keyed>
        {(first) => (
          <Disclosure
            data={{ "data-source-scope": "common", "data-backend": first.backend }}
            class="border-t border-line-subtle pt-2"
            label={`${sourceLabel(first, true)} · 通用算子参考`}
            meta={`${common().length} 处`}
          >
            <p class="mb-1 text-caption leading-relaxed text-soft">
              仅说明算子路径，完整模型适配需另行验证。
              <code class="font-mono">{repositories[first.backend].revision.slice(0, 8)}</code>
            </p>
            <RelatedSources sources={common()} />
          </Disclosure>
        )}
      </Show>
      <For each={p.sources.filter((source) => source.kind === "article")}>
        {(source) => <SourceCard source={source} />}
      </For>
    </div>
  )
}
