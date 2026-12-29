# 02 · 技术设计

## 可折叠全景

[分区计算](../src/domain/regions.ts) 按模型的循环区间或残差块大小生成左闭右开的物理层范围。`executionSlots` 给出每层从零计数的执行位置，`residualSources` 与算子图共同使用 `attnRes` 的子层边界规则。换行与缩放只影响排版。

[分区画布](../src/ui/RegionFigure.tsx) 复用全景的层卡片和键盘热区，同一时刻展开一个区间。[机制图](../src/ui/MixingFigures.tsx) 在分区对照、层图和模块详情之间复用。没有相应机制的模型保持原全景。全景路由中的 `focus` 可为层号、`closed` 或 `all`，分别表示展开该层所在分区、收起全部分区或显示完整主干。层图和模块链接单独编码物理层号，循环注意力用 `path=1` 表示第二轮。

## 决策与依据

| 研究对象 | 复用思路 | 本项目的独立实现 |
| --- | --- | --- |
| [llm.arch · 识别](https://github.com/nthuat/llm.arch/blob/862b36240ae70bfd2f7b56d1482ad5d943ca70d9/docs/arch.js)与[机制小图](https://github.com/nthuat/llm.arch/blob/862b36240ae70bfd2f7b56d1482ad5d943ca70d9/docs/mechanisms.js) | 浏览器中解释结构，让人从一层直接点到一个权重 | 模型适配器显式声明机制、位置与张量来源。仅按命名猜测容易把 Engram 漏掉，也不能从全局 fp8 推断每个专家权重的逻辑形状。 |
| [HuggingArch · 加载](https://github.com/shenh10/HuggingArch/blob/66e78066292e3baf9cd4b1626f1602a8848f772b/backend/arch/loader.py)与[计算图](https://github.com/shenh10/HuggingArch/blob/66e78066292e3baf9cd4b1626f1602a8848f772b/backend/rendering/_compute_graph.py) | 显式表达嵌套计算、张量维度与设备实现 | 用 TypeScript 生成有端口的分层图。构建时解引用和校验，同名局部算子独立。设备相关重排、转换和融合放在覆盖层。 |
| [vLLM 与 Ascend](03-deepseek-v41.md) | 实际模块边界、缓存生产者、执行路径选择 | 固定提交，提取可验证的输入条件、逻辑节点映射及源码位置。Dispatch 与运行时命中分开记录。 |

比较只用于确定需求。项目不读取上述两款可视化工具的任何文件或接口，也不依赖 vLLM 安装。模型源码只作事实核对和链接，不在构建时下载执行。发布前核对开源声明、模型资料使用范围和第三方库许可证。

## 技术边界

| 技术 | 选择与边界 |
| --- | --- |
| [Solid 2](https://docs.solidjs.com/getting-started/manual-setup/) + Vite + TypeScript | 细粒度更新，`@solidjs/web` 提供 render 和 JSX 类型，`@solidjs/vite-plugin` 编译。无 SSR 和全栈路由需求。 |
| [Tailwind CSS 4](https://tailwindcss.com/docs/installation/framework-guides/solidjs) + [Kobalte](https://kobalte.dev/docs/core/overview/introduction/) | Tailwind 负责布局和样式，原生控件优先。模型选择使用 Kobalte Popover，对比模块使用 Kobalte Select。[Base UI](https://base-ui.com/react/overview/quick-start) 面向 React，首版不引入第二套运行时。 |
| [ELK.js](https://github.com/kieler/elkjs) + [D3 Zoom](https://d3js.org/d3-zoom) | 构建时复用机制布局，新增拓扑可用 ELK 分层绘制。浏览器使用 D3 Zoom 平移、缩放与定位。Solid 持有 SVG 节点。固定构图的小图直接计算坐标。 |
| Node + Zod | 复核配置、编译模型、校验静态文件。首版数据量由结构和机制数决定，没有通用 Python 后端、WASM 解析器或数据库依赖。 |

### 版本与层表

每个版本保留独立的上游配置、提交号、摘要与路由。构建时，[生成器](../scripts/generate.ts)将层号以外的全部层字段作为去重依据，把主干和 Draft 阶段编码为有序的层类型编号。[目录读取](../src/domain/catalog.ts)按数组下标恢复层号，为每一层创建单独的对象。测试将全部还原结果与直接编译的模型逐项比较，包括共享来源和稠密前缀。

配置缺少 `indexer_types` 且没有跨层共享频率的 GLM-5、5.1 每层独立计算索引。5.2、5.3 使用配置中明确给出的共享表。GLM-4.7-Flash 使用全因果 MLA，算子图没有稀疏索引分支。MiniMax-M3 的 `sparse_attention_freq` 前三项为零，前三层显示 GQA。Qwen3-Next 没有显式层表时按 `full_attention_interval` 展开。

### 统一规格与跨模型对照

[规格适配](../scripts/spec.ts)保留配置字段的原始路径，兼容顶层配置与文本子配置、不同视觉编码器深度字段、压缩分组和专家格式。数值零、布尔值 false 和字段缺失分别处理。跨版本使用[同一组对比字段](../src/domain/comparison.ts)，不对版本号、配置摘要或下载地址做差异高亮。新增规格时需同时验证字段来源、缺失值和同构模型的差异。

[参数分项](../src/domain/parameters.ts)与模块详情共用[前馈投影定义](../src/domain/mechanisms/ffn.ts)，将专家、外层 Latent 投影和共享分支分别计数。主干按物理层计数，执行位置由 [executionSlots](../src/domain/regions.ts) 推导。详见[规格测试](../tests/spec.test.ts)。

[对比路由](../src/domain/compareRoute.ts)逐项校验模型与物理层，保持选取顺序并剔除重复项。首列为基准，`layers` 与 `models` 按位置对应。选择层和算子时，[依赖比较](../src/domain/operatorColumn.ts)直接使用详情页的图生成器，按节点标识对齐，比较类型、名称、端口形状、上游连接、来源层和重复次数。跳转使用同一套路由，保留浏览器历史。

[注意力](../src/domain/mechanisms/attention.ts)、[残差](../src/domain/mechanisms/residual.ts)、[前馈](../src/domain/mechanisms/ffn.ts)的计算步骤和相应的算子图分文件维护，生成器只依赖纯领域定义。渲染组件复用投影标识、激活函数及维度。实现映射由[来源表](../src/domain/mechanisms/sources.ts)统一维护，技术说明与具体源码区分展示。

### 通用全景布局

[布局计算](../src/domain/overview.ts)只读取有序层、共享关系和 Draft 分支。连续相同的层按可用列数换行。前馈结构变化时另起一组，跨层共享的 KV 或索引来源变化时另起一行。分组由注意力类型、压缩比例与前馈结构决定。V4.1 全景在这些组之上标明 [CED 分段](03-deepseek-v41.md)和解码器全局 KV 的来源。[主干拓扑](../src/domain/panorama.ts)先生成从嵌入到输出的顺序边及独立的 KV、索引、候选依赖，再根据容器宽度安排等宽节点与回折线。DSpark 从层输入处取样。组件层复用[微缩图形](../src/ui/LayerGlyphs.tsx)、[主干图](../src/ui/Overview.tsx)和[层预览](../src/ui/BackbonePreview.tsx)，模型标识仅用于选择数据。

[分组注意力适配器](../scripts/adapters/grouped.ts)将上游不同字段转为统一的归一化范围、投影偏置、专家数和稠密前缀。对照 [MiniMax-M2](https://github.com/vllm-project/vllm/blob/9991f6d7a9b0428ed5cb12333b34d72ce546b07f/vllm/model_executor/models/minimax_m2.py#L70-L320) 和 [GLM-4.5-Air](https://github.com/vllm-project/vllm/blob/9991f6d7a9b0428ed5cb12333b34d72ce546b07f/vllm/model_executor/models/glm4_moe.py#L81-L405)，同一种 GQA 可以有不同的 Q/K 归一化路径。新增已有机制的模型时，先接入配置和语义校验，再用同一组布局测试检查层序与边界。新机制需要补充其计算定义与局部绘图。

### 稀疏注意力与跨层共享

- [GLM-5.3](https://huggingface.co/zai-org/GLM-5.3/blob/ba32f8c19c8738e2c57c71798c601d477a7bf844/config.json) 按 `indexer_types` 确定来源。`shared` 继承最近的 `full` 层所选位置，每层都生成自己的 MLA Latent。全景将只有索引共享的连续组排在同一行，算子图可从引用节点跳回来源。
- [MiniMax-M3.1-Flash](https://huggingface.co/MiniMaxAI/MiniMax-M3.1-Flash/blob/ce7f4df87d2e05262f5775f373dac4772f134041/config.json) 通过 `sparse_attention_freq` 和 `moe_layer_freq` 分别指定注意力与前馈。MSA 的预算单位是块，专家使用带限幅的 SwiGLU-OAI。
- [Qwen4-35B-A3B](https://huggingface.co/Qwen/Qwen4-35B-A3B/blob/c93e56b88723044caa5fb44d752795e41f7a0cc8/config.json) 以位置为单位指定 QSA 预算。按 [vLLM 的层编号转换](https://github.com/vllm-project/vllm/blob/9991f6d7a9b0428ed5cb12333b34d72ce546b07f/vllm/models/qwen4_exp/nvidia/model.py#L219-L228)，`ple_layer_ids` 中的 2 对应 L1。[门控残差](https://github.com/vllm-project/vllm/blob/9991f6d7a9b0428ed5cb12333b34d72ce546b07f/vllm/models/qwen4_exp/common/hyperconnection.py#L213-L255) 单独计算读出与注入，旁路保留原始残差。

### 样式维护

在 [Vite](../vite.config.ts) 中启用 `@tailwindcss/vite`。[主题入口](../src/styles/theme.css) 使用 [`@theme`](https://tailwindcss.com/docs/theme) 定义字体、颜色与机制变量，显式扫描页面和组件源码。布局、响应式和交互状态写在 Solid 组件上，以[完整类名](https://tailwindcss.com/docs/detecting-classes-in-source-files)切换，避免动态拼接类名。重复使用的按钮、面板和弹窗样式由[共享样式](../src/ui/styles.ts)组合。[模型菜单](../src/ui/ModelPicker.tsx)支持按系列、版本和机制检索，对比模块选择沿用 [Kobalte Select](https://kobalte.dev/docs/core/components/select/) 的键盘导航和状态属性。SVG 连线、图元状态和 MathML 的后代选择器集中在[绘图样式](../src/styles/diagram.css)。

## 从模型事实到页面

```mermaid
flowchart LR
  A[固定配置与源码记录] --> B[模型适配器]
  B --> C[层计划和逻辑图]
  C --> D[形状与依赖校验]
  C --> E[实现映射与融合边界]
  D --> F[静态模型索引]
  E --> F
  F --> G[Solid 结构卡片]
  F --> H[局部算子图]
  F --> I[条件与出处面板]
```

生成器把规格、层实例、跨层引用写入 `catalog.json`，按拓扑去重后的坐标单独写入 `layouts.json`，随后者对应的算子弹窗加载。生成时遍历所有层和阶段，验证逻辑图，浏览器仅实例化当前视图需要的子图。交互不会下载 Python、权重或远程定义。小图为可解释的图形示意，不包含模型真实注意力矩阵。

## 当前模块

| 入口 | 职责 |
| --- | --- |
| [模型事实](../models/index.json) · [校验与适配器](../scripts/models.ts) | 固定上游版本，提取文本配置，校验结构、路由、层号与共享关系 |
| [获取配置](../scripts/sources.ts) · [字段约束](../scripts/schema.ts) · [DeepSeek](../scripts/adapters/deepseek.ts) · [分组注意力](../scripts/adapters/grouped.ts) | 兼容顶层配置与 `text_config`，只提取已验证字段。按结构推导主干、草稿和共享关系 |
| [构建器](../scripts/generate.ts) | Node 读取模型，逐阶段生成局部图，通过[算子布局](../scripts/paths.ts)或 ELK 排版后写入 `src/generated/` 中的目录与布局文件 |
| [层数据](../src/domain/model.ts) · [步骤](../src/domain/steps.ts) | 区分稠密、MoE、单流、多流和草稿阶段，生成检查器内容与参数口径 |
| [V4.1 计算语义](../src/domain/mechanisms/flash.ts) · [算子公式](../src/domain/mechanisms/formulas.ts) · [源码定位](../src/domain/mechanisms/sources.ts) | 从配置推导共享计划、分组输出和草稿上下文，算子图按端口表达依赖，源码按模块和阶段定位 |
| [层说明](../src/domain/overview.ts) · [全景](../src/ui/Overview.tsx) · [注意力路径](../src/ui/FlashPath.tsx) | 搜索、图例、悬停说明与层图都使用相同的来源层号。详情页的投影节点可进入对应算子 |
| [算子图](../src/domain/graph.ts) · [融合边界](../src/domain/fusion.ts) | 按场景构造算子，检查上游端口与形状，根据相邻模块与记忆层确定融合边界 |
| [控制器](../src/controller.ts) · [路由](../src/domain/navigation.ts) | Solid 2 的 createStore 草稿写入、createMemo 派生模型、层、阶段和选择，双参数 createEffect 同步 URL 和标题 |
| [页面](../src/explorer.tsx) · [小图](../src/visuals.tsx) · [组件](../src/ui) | Show keyed 按上下文切换，For、Repeat 更新列表与专家网格，细粒度刷新避免整页重绘 |
| [模型全景](../src/ui/Architecture.tsx) · [层图](../src/ui/LayerFigure.tsx) · [投影](../src/ui/Projections.tsx) | 静态配置派生 SVG，D3 Zoom 负责平移和缩放。窄屏重排分支，画布与详情共用模块标识 |
| [公式](../src/ui/Formula.tsx) · [样式](../src/styles/diagram.css) · [主题](../src/styles/theme.css) | Temml 将本地 TeX 表达式渲染为原生 MathML。选层与算子图使用原生 dialog |

当前节点由模型、层、步骤作用域和局部 ID 标识。输入端口记录上游节点、输出口和逻辑形状，图按拓扑序校验。数据源层用独立引用跳转。布局 key 只依赖局部 ID 和边，模型实例的显示名称和维度在运行时填入。因果缓存跨步状态作为图入口呈现。当前类型无法证明任意算子的数学正确性或物理 dtype 一致性。

## 后续契约设计

以下为更细粒度的目标接口，当前版本的真实类型以代码为准。

```ts
type Ref = { node: string, port: string }
type Tensor = {
  axes: { name: string, size: number | string }[]
  dtype: string | null
  storage?: { packing: string, scaleRef?: string }
}
type Node = {
  id: string, parent?: string, kind: string
  inputs: Record<string, Tensor>, outputs: Record<string, Tensor>
  evidence: string[]
}
type Edge = {
  from: Ref, to: Ref
  kind: 'data' | 'cache' | 'indices' | 'coefficient' | 'control'
}
type Mapping = {
  target: string, logicalIds: string[], implementationIds: string[]
  boundary: string, ruleId?: string, evidence: string[]
}
```

- 例如 `dsv41/layer/24/attention/indexer:topk` → `dsv41/layer/26/attention/read:indices`。节点全路径唯一，端口只在所属节点内唯一。`indexer/score` 与 `attention/score` 永远不能用裸名称匹配。K/V 可从同一输出流向不同输入。
- B、S、T 等命名轴由符号表解析，支持受限的整数、乘积和整除，禁止执行字符串表达式。逐边核对轴、dtype 和转换。无法证明的维度保留未知原因。将时间循环表示为缓存读写与前后步，当前步 DAG 不引入回边。
- 层表引用可复用模板和实例绑定。分片 `manifest.json` 记录 schemaVersion、模型 revision、来源版本、文件名和摘要。`layers.json` 保存 40 个实例，`graphs/<template>.<hash>.json` 保存局部图。`targets/ascend.<hash>.json` 等按需取用。共享缓存指向生产者，只在持有处记账。
- 逻辑节点与实现节点允许多对多。实现可新增量化、转置、通信或分块。映射跨越卡片时通过端口保留输入输出，未映射节点仍可选择。通用逻辑图不被融合操作改写。
- 实现页与算子图共用融合边界。只依据静态配置标出结构阻断，依赖设备和运行时的信息随源码展示。多个实现分支按源码优先顺序说明，保留回退路径。
- 逻辑参数按唯一 weight ID 去重。每 token 参与参数、权重占用字节、KV 状态分别计算。打包矩阵保留区间映射。仅具备配置时先展示逻辑维度，不能精确确定的分片、scale、padding 保留未知。

### 数据加载与更新

如后续数据需要分片，初次加载只取目录和层表。按 `import.meta.env.BASE_URL` 解析资源，相对路径不越过站点根。按版本和实例缓存图，取消过时请求，Worker 结果必须匹配当前请求编号。布局失败保留端口列表。切换视图不重新执行模型生成。详情见[组合规范](05-components.md)。

[模型清单](../models/index.json)记录模型 ID、仓库名、文本架构类型、固定提交和原始字节的 SHA-256。[配置加载器](../scripts/sources.ts)默认从 Hugging Face 取数。每次构建先校验 `.cache/models/<id>-<rev>.json`，缺失或损坏时再[下载](../scripts/download.ts)。最多并发 6 个请求，按清单顺序交给适配器。新下载的内容通过摘要和字段校验后原子写入缓存。上游摘要变化会中止构建，不自动跟随 main。

[上游核查](../scripts/check-sources.mjs)绕过缓存，按固定提交核对配置并运行适配器，不改清单和缓存。CI 按清单摘要保存缓存，清单变化时恢复旧缓存并逐项校验。模型权重和上游实现代码均不参与站点构建。

只有允许公开且需要本地保留的配置才使用 `"source": "archive"`。指定 `family` 并将原始字节放到 `models/archive/<family>/<id>.json`，保留 `sha256`，没有上游提交时省略 `rev`。构建与核查都只读该文件。请勿将私有配置或凭据放入公开仓库或 CI 缓存。

实现基线见[来源清单](sources.json)。[版本更新脚本](../scripts/update-model.ts)只更新显式选中的模型，先解析完整提交，再下载该提交的配置并验证适配器。相同提交的摘要变化视为错误。更新参考模型时还会读取所引用的实现文件，计算摘要并同步文档链接，不执行上游代码。请复核变更的实现与行号，`--dry-run` 只预览，不写文件。

新变体复用已有适配器并补层断言。新机制补显式生成函数、来源与反例，通用图可先显示。新增设备只扩展实现规则。禁止仅靠配置键或模型名称自动声称完整支持。

## 图形依据

多流的读出、旁路与写回参考 [mHC 图 1](https://arxiv.org/pdf/2512.24880#page=1)。条件记忆的检索与门控参考 [Engram 图 1](https://arxiv.org/pdf/2601.07372#page=3)。共享与路由专家的并行分支参考 [DeepSeek-V3 图 2](https://arxiv.org/pdf/2412.19437#page=7)。这些论文用于选择图形表达，具体模型的数据和顺序由本项目固定的实现与配置决定。Qwen3 的 Q、K 按头归一化后再做旋转位置编码，V 独立进入值聚合，见 [vLLM Qwen3Attention](https://github.com/vllm-project/vllm/blob/9991f6d7a9b0428ed5cb12333b34d72ce546b07f/vllm/model_executor/models/qwen3.py#L201-L219)。

## 循环层和混合注意力

[GLM-5.4 配置](https://huggingface.co/zai-org/GLM-5.4/blob/e123c583d8cea643b7fec941d9b4b925a4ca4c2b/config.json)按物理层编号。L0 至 L25 执行一次，L26 至 L53 共用权重执行两轮，L54 至 L77 执行一次。全景和链接保留 78 个物理层编号。循环区的注意力算子图同时展示两次调用，第二轮的输入来自再次进入该层的隐状态。两轮共享首轮选取的位置，第二轮用新查询合并首轮稀疏 KV 与本轮局部 KV 的分数。每轮在循环入口计算门值，在出口调节更新量。参见 [SGLang 实现说明](https://www.sglang.io/blog/glm-5.4-day0-support)。

实现页引用 [SGLang PR #60922](https://github.com/sgl-project/sglang/pull/60922) 的固定提交，收录时该 PR 尚未合并。可以从 [循环层入口](https://github.com/sgl-project/sglang/blob/d02244e9373bc948a5e4ae218b7f9c2c0b087240/python/sglang/srt/models/glm_loop.py#L626-L666) 追到 [首轮位置的保存和复用](https://github.com/sgl-project/sglang/blob/d02244e9373bc948a5e4ae218b7f9c2c0b087240/python/sglang/srt/models/glm_loop.py#L253-L287) 和 [两组 KV 的联合归一化](https://github.com/sgl-project/sglang/blob/d02244e9373bc948a5e4ae218b7f9c2c0b087240/python/sglang/srt/layers/attention/dsa/dsa_loop.py#L1988-L2030)。[来源清单](sources.json) 记录了每个引用文件的 SHA-256。

[Kimi-K2.6](https://huggingface.co/moonshotai/Kimi-K2.6/blob/7eb5002f6aadc958aed6a9177b7ed26bb94011bb/config.json) 走标准 MLA 分支。[Kimi-K3](https://huggingface.co/moonshotai/Kimi-K3/blob/0352df43ab9ad7b90c37b473adbcdda2d4a7a66b/config.json) 与 [Kimi-K3.1-Pro](https://huggingface.co/moonshotai/Kimi-K3.1-Pro/blob/c51ef0766d2cef8b78c972f97710245f9866c939/config.json) 的层表从 1 开始，在构建时统一转为从 0 开始。后两者的全注意力位置以配置中的 DSA 子集区分稀疏和全因果读取。两者均保留额外共享 Key，主注意力不做 RoPE。AttnRes 按块积累前缀，子层读取时跨块打分。Latent 路由专家与全维度共享专家分别统计 Gate、Up 和 Down 权重。LatentMoE 的投影参数合计和单 Token 激活数还各计入一次外层降维与升维矩阵 `P_d` 和 `P_u`，不含路由器和归一化权重。Kimi-K3.1-Pro 的 Indexer 使用带偏置的 LayerNorm 归一化 Key，索引 Q 和 K 均不做 RoPE。参见 [Kimi 参考实现](https://huggingface.co/moonshotai/Kimi-K3/blob/0352df43ab9ad7b90c37b473adbcdda2d4a7a66b/modeling_kimi_linear.py) 和 [vLLM DSA](https://github.com/vllm-project/vllm/blob/9991f6d7a9b0428ed5cb12333b34d72ce546b07f/vllm/models/kimi_k3/nvidia/dsa.py)。
