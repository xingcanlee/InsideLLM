import { createSignal } from "solid-js"

const tabs = ["数据流", "混合系数", "算子融合"]
const blue = "#265bdf"
const ink = "#172644"
const paths = [0, 1, 2, 3]
const sub = ["₀", "₁", "₂", "₃"]
const row = (i: number) => 195 + i * 34

function Mark() {
  return (
    <svg viewBox="0 0 32 32" width="29" height="29" aria-hidden="true">
      {paths.map((i) => (
        <path
          d={`M1 ${14 + i * 5} C15 ${14 + i * 5} 14 ${3 + i * 5} 31 ${3 + i * 5}`}
          fill="none"
          stroke={blue}
          stroke-width="3.1"
        />
      ))}
    </svg>
  )
}

type FlowProps = { stream: number; mode: number; pick: (n: number) => void }

function CombMatrix(props: FlowProps) {
  return (
    <g>
      <rect x="425" y="176" width="130" height="140" rx="12" stroke="#d3dcf0" fill="white" />
      {paths.map((i) =>
        paths.map((j) => (
          <rect
            x={438 + 27 * j}
            y={row(i) - 11}
            width="23"
            height="22"
            rx="4"
            fill={props.stream === j ? blue : "#e1e8f6"}
            onClick={() => props.pick(j)}
            cursor="pointer"
          />
        )),
      )}
      <text x="490" y="346" text-anchor="middle" class="term">
        comb · 4 × 4
      </text>
    </g>
  )
}

function Flow(props: FlowProps) {
  const selected = (i: number) => i === props.stream
  return (
    <svg
      viewBox="0 0 980 374"
      role="img"
      aria-label="四条输入经 pre 读出进入 Attention，post 写回与 comb 残差混合相加。可用下方按钮切换输出流。"
    >
      <defs>
        <pattern id="dots" width="16" height="16" patternUnits="userSpaceOnUse">
          <circle cx="2" cy="2" r="0.85" fill="#dce2ef" />
        </pattern>
        <linearGradient id="block" x1="0" y1="0" x2="1" y2="1">
          <stop offset="0" stop-color="#223965" />
          <stop offset="1" stop-color="#101d37" />
        </linearGradient>
      </defs>
      <rect width="980" height="374" rx="16" fill="url(#dots)" />
      <g text-anchor="middle" class="term">
        <text x="59" y="157">
          INPUT
        </text>
        <text x="921" y="157">
          OUTPUT
        </text>
        <text x="252" y="44">
          {props.mode === 1 ? "pre · L13 FFN" : "pre"}
        </text>
        <text x="728" y="44">
          {props.mode === 1 ? "post · L14 ATTENTION" : "post"}
        </text>
      </g>
      <g fill="none" stroke-width="2.2" stroke={blue}>
        <path d="M292 83H380M600 83H688" />
        {paths.map((i) => (
          <g>
            <path
              d={`M84 ${row(i)} C${174 + i * 18} ${row(i)} ${108 + i * 15} ${68 + i * 10} 212 ${68 + i * 10}`}
              stroke="#7297ed"
            />
            <path
              d={`M768 ${68 + i * 10} C${872 - i * 15} ${68 + i * 10} ${806 - i * 18} ${row(i)} 873 ${row(i)}`}
              stroke={selected(i) ? blue : "#bbc9e7"}
              stroke-width={selected(i) ? 3 : 1.7}
            />
          </g>
        ))}
      </g>
      <g fill={blue}>
        <path d="M370 78l10 5-10 5Z" />
        <path d="M678 78l10 5-10 5Z" />
      </g>
      {[212, 688].map((x, i) => (
        <g>
          <rect x={x} y="59" width="80" height="48" rx="10" fill="#eef4ff" stroke="#82a6ed" />
          <text x={x + 40} y="89" text-anchor="middle" class="verb">
            {i ? "写回" : "读出"}
          </text>
        </g>
      ))}
      <rect x="380" y="49" width="220" height="68" rx="13" fill="url(#block)" />
      {Array.from({ length: 5 }, (_, i) =>
        Array.from({ length: 5 }, (_, j) => (
          <rect
            x={403 + j * 7}
            y={66 + i * 7}
            width="5"
            height="5"
            rx="1"
            fill={j <= i ? "#a8c5ff" : "#405581"}
          />
        )),
      )}
      <text x="452" y="90" fill="#fff" font-size="19" font-weight="550">
        Norm + Attn
      </text>
      {paths.map((i) => (
        <g>
          <path d={`M83 ${row(i)}H425`} stroke="#86a7ef" stroke-width="2.1" />
          <path
            d={`M555 ${row(i)}H899`}
            stroke={selected(i) ? blue : "#bbc9e7"}
            stroke-width={selected(i) ? 3 : 1.7}
          />
          <path d={`M412 ${row(i) - 4}l9 4-9 4Z`} fill="#86a7ef" />
          <circle cx="873" cy={row(i)} r="10" fill="white" stroke={selected(i) ? blue : "#a5b7d7"} />
          <path d={`M868 ${row(i)}h10m-5 -5v10`} stroke={selected(i) ? blue : "#7c8ead"} stroke-width="1.7" />
          <text x="59" y={row(i) + 6} class="math" fill={ink} text-anchor="middle">
            x{sub[i]}
          </text>
          <g onClick={() => props.pick(i)} cursor="pointer">
            <rect
              x="899"
              y={row(i) - 14}
              rx="7"
              width="44"
              height="28"
              fill={selected(i) ? blue : "#eff3fa"}
            />
            <text x="921" y={row(i) + 6} class="math" fill={selected(i) ? "white" : ink} text-anchor="middle">
              y{sub[i]}
            </text>
          </g>
        </g>
      ))}
      <CombMatrix {...props} />
      {props.mode === 1 && (
        <text x="255" y="346" class="term" text-anchor="middle">
          pre(next) → L14 FFN
        </text>
      )}
    </svg>
  )
}

export function Study() {
  const [mode, setMode] = createSignal(0)
  const [stream, setStream] = createSignal(2)
  return (
    <main class="legacy mx-auto max-w-[1096px] px-5 md:px-12">
      <header class="flex items-center justify-between">
        <div class="flex items-center gap-2">
          <Mark />
          <b class="brand">LLMInside</b>
        </div>
        <div class="model">
          DeepSeek-V4.1-Flash <span>/</span> L14
        </div>
      </header>
      <section class="heading flex flex-wrap items-end justify-between gap-5">
        <div>
          <div class="eyebrow">RESIDUAL CONNECTIONS</div>
          <h1>
            mHC <span>多流残差连接</span>
          </h1>
        </div>
        <nav class="flex gap-6" aria-label="查看方式">
          {tabs.map((name, i) => (
            <button aria-pressed={mode() === i ? "true" : "false"} onClick={() => setMode(i)}>
              {name}
            </button>
          ))}
        </nav>
      </section>
      <div class="diagram">
        <Flow mode={mode()} stream={stream()} pick={setStream} />
      </div>
      <div class="detail flex flex-wrap items-start justify-between gap-5" aria-live="polite">
        {mode() === 2 ? (
          <>
            <div>
              <h2>
                <i class="stop" /> L13 FFN → L14 Attention
              </h2>
              <p>Engram 先更新残差，跨层 Mega-mHC 在这里被阻断。</p>
            </div>
            <div>
              <h2>
                <i /> L14 Attention → L14 FFN
              </h2>
              <p>仍需检查硬件、DeepGEMM、BF16 和并行配置。</p>
            </div>
          </>
        ) : (
          <>
            <div>
              <h2>{mode() === 0 ? `输出流 y${sub[stream()]}` : `混合矩阵 · 第 ${stream() + 1} 列`}</h2>
              <p>
                {mode() === 0
                  ? "四条输入流加权混合，再加上当前子层写回的结果。"
                  : "上一子层提供 pre，当前子层生成 post、comb 和下一子层的 pre。"}
              </p>
              <div class="equation">
                y{sub[stream()]} = Σᵢ xᵢ · comb[i, {stream()}] + post[{stream()}] · z
              </div>
            </div>
            <div class="switch flex items-center gap-2" role="group" aria-label="选择输出流">
              {paths.map((i) => (
                <button aria-pressed={stream() === i ? "true" : "false"} onClick={() => setStream(i)}>
                  y{sub[i]}
                </button>
              ))}
            </div>
          </>
        )}
      </div>
      <footer class="flex flex-wrap items-center justify-between gap-2">
        <span>
          {mode() === 2
            ? "vLLM Ascend · 静态条件分析"
            : "z = Norm 后的 Attention 输出　·　高亮表示选择，非实测权重"}
        </span>
        <a
          target="_blank"
          rel="noreferrer"
          href={
            mode() === 2
              ? "https://github.com/vllm-project/vllm-ascend/blob/24b8321c5c08f495538513a1e410ffbbaa7f6cf2/vllm_ascend/models/deepseek_v41/model.py#L1317-L1375"
              : "https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash/blob/314113f8a7dadb388215396ba5fbee2c610a04d6/inference/model.py#L949-L996"
          }
        >
          查看源码 ↗
        </a>
      </footer>
    </main>
  )
}
