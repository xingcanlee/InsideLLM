import type { JSX } from "@solidjs/web"
import { Match, Show, Switch } from "solid-js"
import type { Phase } from "../../../domain/model"
import { DiagramCanvas, type CanvasControls } from "../../DiagramCanvas"
import { CacheStack, FlowDefs, FlowWire, ModuleBox, Reveal, SvgMath } from "./FlowPrimitives"
import { fmtComma, type ArchSpec, type DrillId, type NodeInspectInfo } from "./spec"
import type { Dimensions } from "./dimensions"
import { InputTokenNode, RightAttentionColumn } from "./AttentionColumn"
import { LatentProjections } from "./LatentProjections"
import { DenseFlow } from "./DenseFlow"
import { ExtendedFlowContent } from "./ExtendedFlows"

const CONTEXT_TOKENS = ["<BOS>", "深度", "求索", "模型", "支持", "百万", "长文", "推理"]

export const flowOriginY = 48

export function MainFlowDiagram(p: {
  controls: (c: CanvasControls) => void
  onViewport: (width: number) => void
  spec: ArchSpec
  phase: Phase
  stage: number
  fullscreen?: boolean
  onFullscreen: () => void
  toolbar: JSX.Element
  dims: Dimensions
  onDrill: (id: DrillId) => void
  onInspect: (info: NodeInspectInfo | null, pin?: boolean) => void
}) {
  const s = () => p.spec
  const st = () => p.stage
  const maxStage = () => Math.max(0, s().steps.length - 1)
  // Step-focused spotlighting: when walking step-by-step (stage < maxStage), dim completed earlier steps.
  const isDim = (stepIdx: number) => st() < maxStage() && st() !== stepIdx
  const isPrefill = () => p.phase === "prefill"

  return (
    <DiagramCanvas
      fitContent
      width={1220}
      originY={flowOriginY}
      controls={p.controls}
      onViewport={p.onViewport}
      height={
        s().arch === "csa" || s().arch === "csa2" ? 576 : isPrefill() && s().arch !== "rope" ? 510 : 550
      }
      label={`${s().title} 架构数据流图`}
      viewKey={`flow-${s().arch}-${p.phase}-${st()}`}
      padding={14}
      maxFit={p.fullscreen ? 2.4 : 1.65}
      docked
      toolbar={p.toolbar}
      onFullscreen={p.onFullscreen}
      fullscreen={p.fullscreen}
    >
      <FlowDefs />

      <Switch>
        <Match when={s().arch === "mha" || s().arch === "gqa"}>
          <DenseFlow
            spec={s()}
            phase={p.phase}
            stage={st()}
            dims={p.dims}
            onDrill={p.onDrill}
            onInspect={p.onInspect}
          />
        </Match>

        {/* 3. MLA */}
        <Match when={s().arch === "mla"}>
          <InputTokenNode dims={p.dims} phase={p.phase} onInspect={p.onInspect} />

          <Reveal show={st() >= 0} dim={isDim(0)}>
            <LatentProjections spec={s()} dims={p.dims} phase={p.phase} onInspect={p.onInspect} />
          </Reveal>

          <Reveal show={st() >= 1} dim={isDim(1)}>
            <FlowWire d="M 386 382 L 444 382 L 444 322 L 474 322" tone="teal" />

            <CacheStack
              x={478}
              y={204}
              w={230}
              h={226}
              title="共享低秩 KV 缓存"
              tone="teal"
              tailSegments={1}
              tailTone="orange"
              badgeText="合并 K 与 V"
              rows={CONTEXT_TOKENS.slice(0, Math.min(p.dims.n, 6)).map((tok, i) => ({
                label: tok,
                highlighted: !isPrefill() && i === Math.min(6, p.dims.n) - 1,
              }))}
              footerTex={p.dims.latentCache.tex}
              footerNote="单条低秩潜变量替代全部头 K / V"
              inspect={{
                id: "mla-cache",
                title: "MLA 共享低秩潜变量缓存",
                shapeTex: p.dims.latentCache.shapeTex,
                detail: s().noPE
                  ? `尾部 ${s().keyWidth} 维为共享键（NoPE），Q 和 K 均不做旋转。`
                  : `彻底合并 Key/Value 缓存，${s().kvSavingText}。尾部 ${s().keyWidth} 维为解耦 RoPE 位置键。`,
              }}
              onInspect={p.onInspect}
            />
          </Reveal>

          {/* Clean non-overlapping lane for Weight Absorption / Expand (wire enters LEFT side, zero cross over label!) */}
          <Reveal show={st() >= 2} dim={isDim(2)}>
            <FlowWire d="M 710 264 L 718 264 L 718 150 L 728 150" tone="orange" />
            <ModuleBox
              x={728}
              y={114}
              w={120}
              h={74}
              title={isPrefill() ? "并行上投影展开" : "解码矩阵吸收"}
              subtitleTex={isPrefill() ? "K^C = C U^K" : "q_{\\mathrm{abs}} = q^C (U^K)^\\top"}
              tone="orange"
              drillLabel="展开吸收等价性"
              onClick={() => p.onDrill("absorb")}
              inspect={{
                id: "mla-absorb",
                title: isPrefill() ? "Prefill 显式展开路径" : "Decode 矩阵吸收路径",
                shape: "矩阵乘法结合律",
                detail: isPrefill()
                  ? "Prefill 计算密集时显式展开 K/V 以利用高矩阵算力；切至 Decode 可看矩阵吸收。"
                  : "Decode 时将上投影矩阵吸收到查询侧，全程直读紧凑缓存 C 而无需展开多头 K。",
              }}
              onInspect={p.onInspect}
            />
            <FlowWire d="M 710 352 L 880 352" tone="teal" arrow={false} />
            <SvgMath
              x={800}
              y={338}
              w={150}
              tex={isPrefill() ? "V=C U^V" : "\\text{潜空间直读 }C\\text{，后乘 }U^V"}
              color="var(--color-soft)"
              size={10.5}
            />
          </Reveal>

          <RightAttentionColumn
            spec={s()}
            phase={p.phase}
            showScores={st() >= 3}
            dimScores={isDim(3)}
            showOutput={st() >= 4}
            dimOutput={isDim(4)}
            dims={p.dims}
            scoreFormulaTex={
              isPrefill()
                ? String.raw`\frac{Q^C(K^C)^\top + S^{${s().noPE ? "S" : "R"}}}{\sqrt{d_k}}`
                : String.raw`\frac{q_{\mathrm{abs}} C^\top + S^{${s().noPE ? "S" : "R"}}}{\sqrt{d_k}}`
            }
            qWireStartX={502}
            qWireY={146}
            kWireX={848}
            kWireY={150}
            vWireX={878}
            vWireY={352}
            onInspect={p.onInspect}
          />
        </Match>

        {/* 4. CSA */}
        <Match when={s().arch === "csa"}>
          <InputTokenNode dims={p.dims} phase={p.phase} onInspect={p.onInspect} />

          <Reveal show={st() >= 0} dim={isDim(0)}>
            <LatentProjections spec={s()} dims={p.dims} phase={p.phase} onInspect={p.onInspect} />
          </Reveal>

          <Show when={st() === 0}>
            <FlowWire d="M 342 382 L 420 382 L 420 264 L 494 264" tone="teal" />
            <CacheStack
              x={498}
              y={190}
              w={230}
              h={174}
              title="未压缩共享 KV 缓存"
              tone="teal"
              rows={CONTEXT_TOKENS.slice(0, Math.min(p.dims.n, 6)).map((tok) => ({ label: tok }))}
              footerTex={p.dims.kvFull.tex}
            />
          </Show>

          <Reveal show={st() >= 1} dim={isDim(1)}>
            <FlowWire d="M 342 382 L 364 382 L 364 242 L 380 242" tone="teal" />

            {/* Generous width w=128 so Chinese title fits with wide padding! */}
            <ModuleBox
              x={384}
              y={206}
              w={128}
              h={72}
              title={s().hca ? "分层压缩器" : "序列重叠压缩器"}
              subtitle={`${s().ratio} 倍步长门控压缩`}
              tone="teal"
              drillLabel="展开重叠压缩"
              onClick={s().hca ? undefined : () => p.onDrill("compressor")}
              inspect={{
                id: "csa-compressor",
                title: s().hca ? "分层压缩器" : "序列重叠压缩器",
                shape: `每 ${s().ratio} 词压为 1 条长程槽`,
                detail: s().hca
                  ? "完整分组形成长程槽，全部已完成槽参与注意力。"
                  : "点击展开查看 8 词重叠窗口（步长 4）与逐通道门控 Softmax 池化原理。",
              }}
              onInspect={p.onInspect}
            />

            <FlowWire d="M 514 242 L 534 242" tone="teal" />

            <CacheStack
              x={538}
              y={190}
              w={204}
              h={128}
              title="压缩长程 KV 缓存"
              tone="teal"
              tailSegments={2}
              tailTone="orange"
              rows={[
                { labelTex: "c_1^{\\mathrm{Comp}}", dim: !s().hca && st() >= 2 },
                { labelTex: "c_2^{\\mathrm{Comp}}", highlighted: !s().hca && st() >= 2 },
                { labelTex: "c_3^{\\mathrm{Comp}}", dim: !s().hca && st() >= 2 },
              ].slice(0, p.dims.longEntries)}
              footerTex={p.dims.longCache.tex}
              inspect={{
                id: "csa-comp-cache",
                title: "压缩长程 KV 缓存",
                shapeTex: p.dims.longCache.shapeTex,
                detail: `每条长程槽包含 ${s().contentDim} 维内容 + ${s().ropeDim} 维旋转位置分量，K/V 共享同一存储。`,
              }}
              onInspect={p.onInspect}
            />
          </Reveal>

          <Reveal show={st() >= 2} dim={isDim(2)}>
            <FlowWire d="M 744 238 L 762 238" tone="orange" />
            <ModuleBox
              x={764}
              y={200}
              w={108}
              h={78}
              title={s().hca ? "全部已完成槽" : `稀疏 Top-${s().topK}`}
              subtitle={s().hca ? "无需索引器" : "轻量索引器筛选"}
              tone="orange"
              drillLabel="展开索引打分"
              onClick={s().hca ? undefined : () => p.onDrill("indexer")}
              inspect={
                s().hca
                  ? {
                      id: "hca-completed",
                      title: "全部已完成槽",
                      shapeTex: String.raw`N_c=\lfloor N/${s().ratio} \rfloor`,
                      detail: "每个完成压缩的长程槽都参与本层注意力，无需执行 Top-K 筛选。",
                    }
                  : {
                      id: "csa-indexer",
                      title: "Lightning Indexer 稀疏选择",
                      shape: `${s().indexHeads} 索引头 · 选 Top-${s().topK}`,
                      detail: "独立低维 ReLU 索引器快速打分，主注意力只读取最相关的 Top-K 长程槽。",
                    }
              }
              onInspect={p.onInspect}
            />
          </Reveal>

          <Reveal show={st() >= 3} dim={isDim(3)}>
            <FlowWire d="M 342 382 L 376 382 L 376 426 L 398 426" tone="blue" />
            <ModuleBox
              x={402}
              y={402}
              w={106}
              h={46}
              title="近距滑窗"
              subtitle={`最近至多 ${s().window} 词`}
              tone="blue"
            />
            <FlowWire d="M 510 426 L 534 426" tone="blue" />

            <CacheStack
              x={538}
              y={352}
              w={204}
              h={150}
              title="近距滑窗 KV 缓存"
              tone="blue"
              tailSegments={2}
              tailTone="orange"
              rows={[
                { labelTex: "c_{t-2}^{\\mathrm{Win}}" },
                { labelTex: "c_{t-1}^{\\mathrm{Win}}" },
                { labelTex: "c_{t}^{\\mathrm{Win}}" },
              ].slice(-p.dims.windowEntries)}
              footerTex={p.dims.localCache.tex}
              inspect={{
                id: "csa-win-cache",
                title: "定长近距滑窗缓存",
                shapeTex: p.dims.localCache.shapeTex,
                detail: "保障局部语法与最近上下文完全无损，采用定长环形槽位循环覆写。",
              }}
              onInspect={p.onInspect}
            />

            <FlowWire d="M 818 280 L 818 320" tone="orange" />
            <FlowWire d="M 744 426 L 818 426 L 818 372" tone="blue" />

            <ModuleBox
              x={766}
              y={322}
              w={104}
              h={46}
              title="每次查询的 KV"
              subtitleTex={p.dims.gathered.tex}
              tone="slate"
            />

            <FlowWire d="M 870 336 L 884 336 L 884 150 L 896 150" tone="orange" arrow={false} />
          </Reveal>

          <RightAttentionColumn
            spec={s()}
            phase={p.phase}
            showScores={st() >= 4}
            dimScores={isDim(4)}
            showOutput={st() >= 5}
            dimOutput={isDim(5)}
            dims={p.dims}
            scoreFormulaTex={String.raw`\frac{Q_t (K^{\mathrm{${s().hca ? "HCA" : "CSA"}}})^\top}{\sqrt{d_k}}`}
            qWireStartX={502}
            qWireY={146}
            kWireX={884}
            kWireY={150}
            vWireX={872}
            vWireY={352}
            lowRankWo
            inverseRope
            onInspect={p.onInspect}
          />

          <Reveal show={st() >= 5}>
            <SvgMath
              x={610}
              y={606}
              w={980}
              tex={`W^O:\\; ${s().woDenseM.toFixed(1)}\\mathrm{M} \\;\\longrightarrow\\; W^O_a \\cdot W^O_b:\\; ${s().woFactorizedM.toFixed(1)}\\mathrm{M}\\quad (-${s().woSavingPct}\\%\\text{ 参数})`}
              color="var(--color-body)"
              size={12.5}
            />
          </Reveal>
        </Match>

        {/* 5. CSA2 */}
        <Match when={s().arch === "csa2"}>
          <InputTokenNode dims={p.dims} phase={p.phase} onInspect={p.onInspect} />

          <Reveal show={st() >= 0} dim={isDim(0)}>
            <LatentProjections spec={s()} dims={p.dims} phase={p.phase} onInspect={p.onInspect} />

            <ModuleBox
              x={185}
              y={218}
              w={152}
              h={48}
              title={s().cedDecoder ? "CED · 编码器输出" : "长程 KV 源层输入"}
              subtitle={s().cedDecoder ? `L${s().ownerLayer - 1} 输出` : `L${s().ownerLayer} 输入`}
              tone="teal"
              inspect={{
                id: "csa2-source",
                title: "长程 KV 来源",
                detail: s().steps[0].caption,
              }}
              onInspect={p.onInspect}
            />
            <FlowWire
              d="M 339 242 H 494"
              tone="teal"
              dashed
              label={`L${s().ownerLayer} · ${s().ratio}:1 ${s().ratio === 1 ? "投影" : "压缩"}`}
              labelX={416}
              labelY={228}
            />

            <CacheStack
              x={498}
              y={190}
              w={230}
              h={128}
              title={`跨层共享长程池 (L${s().ownerLayer})`}
              tone="teal"
              tailSegments={2}
              tailTone="orange"
              badgeText="槽位示意"
              rows={[
                { labelTex: "c_1", dim: st() >= 1 },
                { labelTex: "c_2", highlighted: st() >= 1 },
                { labelTex: "c_3", highlighted: st() >= 1 },
              ].slice(0, p.dims.longEntries)}
              footerTex={p.dims.longCache.tex}
              inspect={{
                id: "csa2-shared-kv",
                title: `L${s().ownerLayer} 全局共享长程 KV 池`,
                shapeTex: p.dims.longCache.shapeTex,
                detail: `每 ${s().ratio} 个位置形成一个长程槽，同组下游层从源层读取。`,
              }}
              onInspect={p.onInspect}
            />
          </Reveal>

          <Reveal show={st() >= 1} dim={isDim(1) && isDim(2)}>
            <FlowWire d="M 730 238 L 752 238" tone="orange" />
            <ModuleBox
              x={756}
              y={192}
              w={120}
              h={84}
              title={
                s().reindexLayer === null
                  ? `共享 Top-${s().topK}`
                  : st() >= 2
                    ? `重筛 Top-${s().topK}`
                    : "块级候选池"
              }
              subtitle={
                st() >= 2 || s().reindexLayer === null
                  ? s().badges[0].text
                  : `块最大分 (${fmtComma(s().candidatePoolSize)})`
              }
              tone="orange"
              drillLabel="展开跨层共享"
              onClick={() => p.onDrill("crosslayer")}
              inspect={{
                id: "csa2-hierarchy",
                title: "CSA2 跨层共享",
                shape: s().badges[1].text,
                detail: s().subtitle,
              }}
              onInspect={p.onInspect}
            />
          </Reveal>

          <Reveal show={st() >= 3} dim={isDim(3)}>
            <FlowWire d="M 342 382 L 378 382 L 378 426 L 398 426" tone="blue" />
            <ModuleBox
              x={402}
              y={402}
              w={86}
              h={46}
              title="本层滑窗"
              subtitle={`W = ${s().window}`}
              tone="blue"
            />
            <FlowWire d="M 490 426 L 494 426" tone="blue" />

            <CacheStack
              x={498}
              y={352}
              w={230}
              h={150}
              title="每层私有近距滑窗"
              tone="blue"
              tailSegments={2}
              tailTone="orange"
              rows={[
                { labelTex: "c_{t-2}^{\\mathrm{Win}}" },
                { labelTex: "c_{t-1}^{\\mathrm{Win}}" },
                { labelTex: "c_{t}^{\\mathrm{Win}}" },
              ].slice(-p.dims.windowEntries)}
              footerTex={p.dims.localCache.tex}
              inspect={{
                id: "csa2-win",
                title: "每层私有滑窗与 Sink",
                shapeTex: p.dims.localCache.shapeTex,
                detail: s().cedDecoder
                  ? `CED 解码器逐层计算滑窗 KV。论文的 Prefill 策略仅重放提示末尾至多 ${s().window} 个位置，近似恢复各层窗口。`
                  : `每层用自己的隐藏状态生成滑窗 KV，最多保留 ${s().window} 个位置。`,
              }}
              onInspect={p.onInspect}
            />

            <FlowWire d="M 816 278 L 816 320" tone="orange" />
            <FlowWire d="M 730 426 L 816 426 L 816 372" tone="blue" />

            <ModuleBox
              x={764}
              y={322}
              w={104}
              h={46}
              title="每次查询的 KV"
              subtitleTex={p.dims.gathered.tex}
              tone="slate"
            />
            <FlowWire d="M 868 336 L 884 336 L 884 150 L 896 150" tone="orange" arrow={false} />
          </Reveal>

          <RightAttentionColumn
            spec={s()}
            phase={p.phase}
            showScores={st() >= 4}
            dimScores={isDim(4)}
            showOutput={st() >= 5}
            dimOutput={isDim(5)}
            dims={p.dims}
            scoreFormulaTex="\frac{Q_t^{(l)} (K^{\mathrm{CSA2}})^\top}{\sqrt{d_k}}"
            qWireStartX={502}
            qWireY={146}
            kWireX={884}
            kWireY={150}
            vWireX={870}
            vWireY={352}
            lowRankWo
            inverseRope
            onInspect={p.onInspect}
          />

          <Reveal show={st() >= 5}>
            <SvgMath
              x={610}
              y={606}
              w={1040}
              tex={`\\text{全局 KV：} L_{${s().ownerLayer}}\\text{ 写入，同组复用 } \\quad\\cdot\\quad W^O_a \\cdot W^O_b:\\; ${s().woDenseM.toFixed(1)}\\mathrm{M} \\to ${s().woFactorizedM.toFixed(1)}\\mathrm{M}\\;(-${s().woSavingPct}\\%)`}
              color="var(--color-body)"
              size={12}
            />
          </Reveal>
        </Match>

        {/* 6..10: RoPE, SWA, DSA, MSA/QSA, GDN/KDA */}
        <Match when={true}>
          <ExtendedFlowContent
            dims={p.dims}
            spec={s()}
            phase={p.phase}
            stage={st()}
            onDrill={p.onDrill}
            onInspect={p.onInspect}
          />
        </Match>
      </Switch>
    </DiagramCanvas>
  )
}
