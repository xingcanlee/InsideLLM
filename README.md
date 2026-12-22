# LLMInside

本地交互式模型架构浏览器。用层图查看计算顺序，展开局部算子图追溯输入、输出和跨层共享，再按固定版本对照模型实现。当前有六个文本主干、268 个解码层，以及 DeepSeek-V4.1-Flash 独立的三个 DSpark 阶段。

![多模型联动演示](docs/figures/multi.gif)

[Layer 14](docs/figures/main14.png) · [L26 算子图](docs/figures/ops26.png) · [手机布局](docs/figures/qmobile.png)

## 本地运行

使用 Node 26.13.0 和 pnpm 12.18.0。若本机 WSL 项目下已有 `.tools/bin`，可先在仓库根目录执行 `export PATH="$PWD/.tools/bin:$PATH"`。这个目录仅在当前机器提供，不提交到 Git。

```sh
pnpm install --frozen-lockfile
pnpm dev
```

默认打开 [本地站点](http://127.0.0.1:5173/)。浏览器无需 Python、权重、网络推理服务或加速卡。`pnpm build` 同时生成普通静态站和可双击的 `dist/LLMInside.html`。旧入口 `dist/layer14.html` 也会进入新应用，`dist/mhc.html` 保留独立的四流样例。离线入口不用依赖开发服务器。

## 模型覆盖

| 已接入模型 | 解码层 | 建议先看 |
| --- | ---: | --- |
| [DeepSeek-V4.1-Flash](http://127.0.0.1:5173/#/dsv41/layer/14/memory) | 40 | L1 / L14 的 Engram、延迟 mHC、SWA、CSA2、MoE、DSpark |
| [DeepSeek-V4-Flash](http://127.0.0.1:5173/#/dsv4/layer/2/attn) | 43 | L0–2 的哈希路由，L2 的 CSA 与 L3 的 HCA |
| [DeepSeek-V3.2](http://127.0.0.1:5173/#/dsv32/layer/3/attn) | 61 | DSA 与 MLA，L2 的稠密前馈和 L3 的 MoE |
| [Qwen3-8B](http://127.0.0.1:5173/#/qwen3-8b/layer/0/attn) | 36 | GQA、单流残差、稠密 SwiGLU |
| [Qwen3-30B-A3B](http://127.0.0.1:5173/#/qwen3-moe/layer/0/ffn) | 48 | 128 选 8，不带共享专家 |
| [Qwen3.5-35B-A3B](http://127.0.0.1:5173/#/qwen35-moe/layer/0/attn) | 40 | L0 的 Gated DeltaNet、L3 的门控 GQA 和共享专家 |

层号从 0 开始。点击层标题可按机制过滤。点小图选择 N-gram、混合矩阵列、注意力路径或专家。点「算子图」查看端口和上下游，点跨层输入可跳转，浏览器后退可还原原来的图。右侧可切换机制、张量和融合，手机点节点打开详情抽屉。复制链接保留位置、阶段、选择和融合假设。共享链接需要对方能访问相同的站点或本地文件。

- [L26 的 Top-K 从哪里来](http://127.0.0.1:5173/#/dsv41/layer/26/attn?path=1&op=topk)　直接读取 L24 的索引，L20 提供 KV，候选块通过 L24 间接影响 L26。
- [13 → 14 能否融合](http://127.0.0.1:5173/#/dsv41/layer/14/memory?tab=2&device=A5)　打开判断条件，比较跨层与层内的 Mega-mHC，再从融合页进入算子图。
- [DSpark 草稿头](http://127.0.0.1:5173/#/dsv41/dspark/2/head)　对照 Prefill 写缓存与 Decode 草稿生成，点阶段 0 可追到 37、38、39 的输入。

## 数据边界

结构和维度来自[固定配置摘录](models/facts.json)与[实现基线](docs/sources.json)。逻辑图按机制展开，省略并行通信、内核细节和部分变换。哈希颜色、稀疏命中、路由 ID 都是确定性示例，参数计数只覆盖标注的逻辑矩阵。当前只对 V4.1 主干的 Engram Gate 和 Mega-mHC 提供条件判定，未覆盖路径会明确提示。没有真实推理、Profiling、视觉塔展开或自动发布。

## 开发与校验

```sh
pnpm generate          # 从本地配置生成目录与布局
pnpm check             # 生成、文档、类型、Vitest
pnpm build             # 静态站和离线文件
pnpm exec playwright install chromium firefox webkit
pnpm test:e2e          # Chromium 检查离线文件
ENGINE=firefox APP_URL=http://127.0.0.1:5173/ pnpm test:e2e
ENGINE=webkit APP_URL=http://127.0.0.1:5173/ pnpm test:e2e
pnpm check:sources     # 可选联网检查，只下载固定版本的 config.json
```

需要使用本机 Chrome 可指定 `CHROME_CHANNEL=chrome`。变更模型事实、图拓扑或布局参数后重跑 `pnpm generate`。其他前端修改通过 Vite 热更新。生成目录与工具缓存均不入库。

[产品路径](docs/01-product.md) · [技术设计](docs/02-architecture.md) · [DeepSeek 源码对照](docs/03-deepseek-v41.md) · [阶段计划和验收](docs/04-plan.md) · [组件组合](docs/05-components.md)

本项目独立实现。llm.arch、HuggingArch 仅用于设计比较，不读取它们的代码、YAML、快照或服务。Solid 2 与 Tailwind 负责页面和交互，ELK 在构建期排版。配色和字体见 [theme.css](src/theme.css)。Inter 与 JetBrains Mono 的拉丁字符及字体授权声明随页面打包，中文沿用系统字体。
