import { Show } from "solid-js"
import type { Phase } from "../../../domain/model"
import type { Dimensions } from "./dimensions"
import type { ArchSpec, NodeInspectInfo } from "./spec"
import { FlowWire, WeightBox, VectorBar } from "./FlowPrimitives"

export function LatentProjections(p: {
  spec: ArchSpec
  dims: Dimensions
  phase: Phase
  onInspect: (info: NodeInspectInfo | null, pin?: boolean) => void
}) {
  const s = () => p.spec
  const splitKey = () => s().arch === "mla" || s().arch === "dsa"
  const shared = () => s().arch === "csa2"
  return (
    <>
      <FlowWire d="M 130 298 L 146 298 L 146 146 L 164 146" tone="blue" />
      <WeightBox
        x={168}
        y={130}
        w={48}
        h={32}
        tex="W^{DQ}"
        stackLabel={p.dims.wDown.tex}
        tone="orange"
        inspect={{
          id: "q-down",
          title: "Q 降维投影",
          shapeTex: p.dims.wDown.shapeTex,
          detail: "先将隐藏状态映射到低秩 Q 空间，供各 Q 头共用。",
        }}
        onInspect={p.onInspect}
      />
      <FlowWire d="M 218 146 L 236 146" tone="orange" />
      <VectorBar
        x={240}
        y={135}
        w={58}
        segments={3}
        tone="orange"
        topTex={p.phase === "prefill" ? "C^Q" : "c_t^Q"}
        bottomTex={p.dims.qLatent.tex}
        inspect={{
          id: "q-latent",
          title: "Q Latent",
          shapeTex: p.dims.qLatent.shapeTex,
          detail: "每个 Token 生成一个低秩向量，再投影到各 Q 头。",
        }}
        onInspect={p.onInspect}
      />
      <FlowWire d="M 300 146 L 318 146" tone="blue" />
      <WeightBox
        x={322}
        y={130}
        w={48}
        h={32}
        tex="W^{UQ}"
        stackLabel={p.dims.wUp.tex}
        tone="blue"
        inspect={{
          id: "q-up",
          title: "Q 头投影",
          shapeTex: p.dims.wUp.shapeTex,
          detail: "各头从同一 Latent 中投影出独立的 Q 向量。",
        }}
        onInspect={p.onInspect}
      />
      <FlowWire d="M 372 146 L 398 146" tone="blue" />
      <VectorBar
        x={402}
        y={135}
        w={92}
        segments={4}
        tailSegments={1}
        tailTone="orange"
        tone="blue"
        stacked={2}
        topTex={p.phase === "prefill" ? "Q" : shared() ? "q_t^{(l)}\\text{ (本层独立)}" : "q_t"}
        bottomTex={p.dims.q.tex}
        inspect={{
          id: "main-q",
          title: "本层 Q",
          shapeTex: p.dims.q.shapeTex,
          detail: s().noPE
            ? "Q 头包含内容分量和共享 Key 对应的分量，不做 RoPE。"
            : `各头的 Q 包含 ${s().ropeDim} 维 RoPE 分量，用于与可见 Key 打分。`,
        }}
        onInspect={p.onInspect}
      />
      <Show
        when={splitKey()}
        fallback={
          <>
            <FlowWire d="M 130 298 L 146 298 L 146 382 L 164 382" tone="teal" />
            <WeightBox
              x={168}
              y={360}
              w={48}
              h={44}
              tex="W^{KV}"
              stackLabel={p.dims.wLatent.tex}
              tone="teal"
              inspect={{
                id: "kv-weight",
                title: shared() ? "本层滑窗 KV 投影" : "共享 KV 投影",
                shapeTex: p.dims.wLatent.shapeTex,
                detail: "每个位置投影出一条由多个 Q 头共享的 KV 向量。",
              }}
              onInspect={p.onInspect}
            />
            <FlowWire d="M 218 382 L 240 382" tone="teal" />
            <VectorBar
              x={244}
              y={371}
              w={94}
              segments={5}
              tone="teal"
              topTex={p.phase === "prefill" ? "C=H W^{KV}" : "c_t = h_t W^{KV}"}
              bottomTex={p.dims.kv.tex}
              inspect={{
                id: "window-kv",
                title: shared() ? "本层滑窗 KV 向量" : "当前 KV 向量",
                shapeTex: p.dims.kv.shapeTex,
                detail: shared()
                  ? `本层保留独立滑窗，全局 KV 缓存由 L${s().ownerLayer} 写入。`
                  : "局部滑窗按位置保留 KV，压缩分支按步长生成压缩条目。",
              }}
              onInspect={p.onInspect}
            />
          </>
        }
      >
        <FlowWire d="M 130 298 H 146 V 382 H 162" tone="teal" />
        <WeightBox
          x={166}
          y={360}
          w={98}
          h={44}
          tex={s().noPE ? "W^{DKV}, W^{KS}" : "W^{DKV}, W^{KR}"}
          stackLabel={p.dims.wCombined.tex}
          tone="teal"
          inspect={{
            id: "kv-weight",
            title: "Latent 与共享 Key 投影",
            shapeTex: p.dims.wCombined.shapeTex,
            detail:
              "按输出通道合并展示两组权重。Latent 维度为 " +
              s().kvRank +
              "，共享 Key 维度为 " +
              s().keyWidth +
              "。",
          }}
          onInspect={p.onInspect}
        />
        <FlowWire d="M 266 382 H 286" tone="teal" />
        <VectorBar
          x={290}
          y={371}
          w={92}
          segments={5}
          tailSegments={1}
          tailTone="orange"
          tone="teal"
          topTex={
            p.phase === "prefill"
              ? s().noPE
                ? "C^{KV}, K^S"
                : "C^{KV}, K^R"
              : s().noPE
                ? "c_t^{KV}, k_t^S"
                : "c_t^{KV}, k_t^R"
          }
          bottomTex={p.dims.kvCombined.tex}
          inspect={{
            id: "latent-kv",
            title: "Latent 与共享 Key",
            shapeTex: p.dims.kvCombined.shapeTex,
            detail: "每个位置只保存一条 Latent 和一条共享 Key，各头共用。",
          }}
          onInspect={p.onInspect}
        />
      </Show>
    </>
  )
}
