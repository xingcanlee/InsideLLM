# InsideLLM

[在线体验](https://xingcanlee.github.io/InsideLLM/) · [CI 与部署记录](https://github.com/xingcanlee/InsideLLM/actions/workflows/ci.yml)

本地交互式模型架构浏览与对比工具。用层图查看计算顺序，展开局部算子图追溯输入、输出和跨层共享，再按固定版本对照模型实现。当前有 47 个文本主干、2947 个主干层，DeepSeek-V4.1-Flash 三个版本各自展示三个 DSpark 阶段。

![DeepSeek-V4.1-Flash-1214 模型全景](docs/figures/linked-map.png)

[模型菜单](docs/figures/menu.png) · [Layer 14](docs/figures/main14.png) · [CSA2](docs/figures/deepseek-linked.png) · [L24 重算 Top-K](docs/figures/reselect.png) · [Draft 缓存](docs/figures/dsswa.png) · [mHC 算子图](docs/figures/ops14.png) · [RMSNorm](docs/figures/opsnorm.png) · [DSpark](docs/figures/dspark.png) · [Qwen3-8B](docs/figures/qwen3.png) · [GQA 分组](docs/figures/gqa.png) · [L26 算子图](docs/figures/ops26.png) · [手机布局](docs/figures/linked-phone.png)

[四个系列的层图与算子图对照](docs/01-product.md) · [Qwen4 路由专家与加权求和](docs/figures/qwen-router.png)

## 本地运行

使用 Node 26.13.0 和 pnpm 12.18.0。若本机 WSL 项目下已有 `.tools/bin`，可先在仓库根目录执行 `export PATH="$PWD/.tools/bin:$PATH"`。这个目录仅在当前机器提供，不提交到 Git。

```sh
pnpm install --frozen-lockfile
pnpm dev
```

默认打开 [本地站点](http://127.0.0.1:5173/)。浏览器无需 Python、权重、网络推理服务或加速卡。`pnpm build` 生成可部署到 GitHub Pages 的 `dist/`。执行 `pnpm preview` 即可在本地查看构建结果。

[GitHub Actions](.github/workflows/ci.yml) 会在拉取请求和推送到 `master` 时运行 `pnpm check` 并构建一次静态站点。Chromium、Firefox 和 WebKit 并行对同一份构建运行全量端到端测试。某个浏览器失败时，其他浏览器会继续测试，失败截图和 trace 按浏览器保留 7 天。`master` 通过全部检查后，工作流会将本次测试过的 `dist/` 发布到 GitHub Pages。也可以在 Actions 页面选择 `master` 手动重新发布。

## 比较模型架构

从顶部打开[模型架构矩阵](https://xingcanlee.github.io/InsideLLM/#/compare)，按系列、机制、格式检索，点击模型名进入全景。勾选 2 至 4 个版本开始对比，第一列是基准。只选一个版本可查看完整规格。全景顶部的「模型规格」也可直接进入。

- [GLM-5.1 至 5.4 仅看差异](https://xingcanlee.github.io/InsideLLM/#/compare?models=glm51,glm52,glm53,glm54&view=specs&diff=1) 可区分索引复用、量化变化与循环执行。[层与算子](https://xingcanlee.github.io/InsideLLM/#/compare?models=glm51,glm52,glm53,glm54&view=layers&layers=26,26,26,26)默认定位 L26 循环起点。「同步定位」可对齐各列的物理层，也可在每列单独选层。
- [四种长上下文架构](https://xingcanlee.github.io/InsideLLM/#/compare?models=dsv41,kimi-k31-pro,glm54,hy41-flash&view=specs) 展示注意力层序、压缩、KV 与索引来源、专家路由和残差。勾选「配置字段」查看固定版本的字段路径。
- [Kimi 和混元的 LatentMoE](https://xingcanlee.github.io/InsideLLM/#/compare?models=kimi-k31-pro,hy41-flash&view=layers&layers=1,1&step=ffn) 可独立选层，按逻辑节点比较维度和上游输入。点击算子进入对应的计算图。右上角复制链接可保留组合、基准、层号、模块和差异筛选。

![GLM 系列规格差异](docs/figures/glm-diff.png)

[全量矩阵](docs/figures/matrix.png) · [跨系列规格对比](docs/figures/compare.png)

参数估算按文本主干主要矩阵统计，含输入输出投影、专家和记忆表。展开「参数分项与计算范围」可查看明细。循环层共享权重只计一次，单 Token 的激活量按各物理层选取一次专家估算。未计视觉编码器、Draft 分支、归一化、偏置与量化缩放因子等辅助参数。结果可能与模型名称中的数字不同。配置未声明的格式保持未知。

## 在画布上展开分区

- [GLM-5.4 的 L27](https://xingcanlee.github.io/InsideLLM/#/glm54?focus=27) 在同一组权重上执行两轮。沿蓝色回边查看循环范围，选择层号，对照首轮稀疏注意力与第二轮双缓存读取。
- [Kimi-K3.1-Pro 的 B2](https://xingcanlee.github.io/InsideLLM/#/kimi-k31-pro?focus=27) 展示 AttnRes 读取的历史块和当前前缀，以及 LatentMoE 中路由专家和共享专家的不同宽度。切到 L24 可查看块边界。
- 点击已展开的分区可收起。单击层卡切换预览，双击或用“进入层图”查看整层。点击下方机制图进入模块。切换“全部层”可沿完整主干逐层浏览。键盘可用 Tab 定位，用 Enter 或空格选择。

## 模型覆盖

打开左上角[模型菜单](docs/figures/menu.png)，选择系列或搜索版本号和机制名。输入 `IndexShare` 可筛选共享索引的 [GLM 版本](docs/figures/glm-menu.png)，输入 `QSA` 可比较 Qwen3.8-Flash-Next 和 Qwen4。输入 `混元` 或 `HY` 可查看腾讯系列，`IndexPool` 可筛选三个 Flash 版本。方向键切换候选，回车打开模型。

从 [Hy4 的 L3](https://xingcanlee.github.io/InsideLLM/#/hy4/layer/3/attn) 可以回到提供 Top-K 位置的 L1，各层分别计算 MLA 的 KV。[Hy4.1-flash 的 L1](https://xingcanlee.github.io/InsideLLM/#/hy41-flash/layer/1) 同时包含 Engram、iHC、IndexPool 和 LatentMoE。切到 L2 可比较滑窗层。HY 系列仅展示文本解码主干，不展开视觉编码器、辅助预测头或设备专属融合。

### 代表模型

| 已接入模型 | 主干层 | 建议先看 |
| --- | ---: | --- |
| [DeepSeek-V4.1-Flash-1214](https://xingcanlee.github.io/InsideLLM/#/dsv41/layer/14/memory) | 40 | CED、L1 / L14 的 Engram、延迟 mHC、SWA、CSA2、MoE、DSpark |
| [DeepSeek-V4-Flash](https://xingcanlee.github.io/InsideLLM/#/dsv4/layer/2/attn) | 43 | L0–2 的哈希路由，L2 的 CSA 与 L3 的 HCA |
| [DeepSeek-V3.2](https://xingcanlee.github.io/InsideLLM/#/dsv32/layer/3/attn) | 61 | DSA 与 MLA，L2 的稠密前馈和 L3 的 MoE |
| [Qwen4-35B-A3B](https://xingcanlee.github.io/InsideLLM/#/qwen4-moe) | 40 | L1 的 PLE，GDN 和 QSA 交替，四路门控残差 |
| [Qwen3-8B](https://xingcanlee.github.io/InsideLLM/#/qwen3-8b/layer/0/attn) | 36 | GQA、单流残差、稠密 SwiGLU |
| [Qwen3-30B-A3B](https://xingcanlee.github.io/InsideLLM/#/qwen3-moe/layer/0/ffn) | 48 | 128 选 8，不带共享专家 |
| [Qwen3.5-35B-A3B](https://xingcanlee.github.io/InsideLLM/#/qwen35-moe/layer/0/attn) | 40 | L0 的 Gated DeltaNet、L3 的门控 GQA 和共享专家 |
| [MiniMax-M3.1-Flash](https://xingcanlee.github.io/InsideLLM/#/minimax-m31-flash) | 60 | MSA 按块检索，L3 起为 128 选 4 加一个共享专家 |
| [MiniMax-M2](https://xingcanlee.github.io/InsideLLM/#/minimax-m2) | 62 | Q、K 分别跨头归一化，256 选 8，无共享专家 |
| [GLM-5.4](https://xingcanlee.github.io/InsideLLM/#/glm54) | 78 | L26 至 L53 共用权重执行两轮，全主干共执行 106 次。第二轮合并首轮稀疏 KV 与本轮 128 个位置的滑窗 |
| [腾讯混元 Hy4.1-flash](https://xingcanlee.github.io/InsideLLM/#/hy41-flash)、Hy4-flash、Hy4-flash-base | 42 | 12 层 IndexPool DSA 与 30 层滑窗 MLA，iHC、Engram 和 LatentMoE |
| [腾讯混元 Hy4](https://xingcanlee.github.io/InsideLLM/#/hy4)、Hy4-preview、Hy4-base | 78 | Gated MLA，跨层复用 Top-K 索引，四路 iHC，256 选 8 |
| [腾讯混元 Hy3](https://xingcanlee.github.io/InsideLLM/#/hy3)、Hy3-preview、Hy3-preview-Base | 80 | GQA，64 个查询头、8 组 KV，首层稠密，其余层 192 选 8 |
| [Kimi-K3.1-Pro](https://xingcanlee.github.io/InsideLLM/#/kimi-k31-pro) | 93 | 69 层 KDA 与 24 层 DSA，Top-2048，AttnRes，LatentMoE 专家 |
| [Kimi-K3](https://xingcanlee.github.io/InsideLLM/#/kimi-k3) | 93 | 69 层 KDA 与 24 层 MLA，896 选 16，另有两个全维度共享专家 |
| [Kimi-K2.6](https://xingcanlee.github.io/InsideLLM/#/kimi-k26) | 61 | MLA，L0 为稠密前馈，L1 起为 384 选 8，另有一个共享专家 |
| [GLM-5.3](https://xingcanlee.github.io/InsideLLM/#/glm53) | 78 | IndexShare，L3 至 L5 使用 L2 的 Top-K 索引，L6 重新计算 |
| [GLM-4.5-Air](https://xingcanlee.github.io/InsideLLM/#/glm45-air) | 46 | L0 为稠密前馈，L1 起为 128 选 8，另有一个共享专家 |

### 其他版本

| 系列 | 版本 | 对照重点 |
| --- | --- | --- |
| GLM | [GLM-4.5](https://xingcanlee.github.io/InsideLLM/#/glm45)、[GLM-4.6](https://xingcanlee.github.io/InsideLLM/#/glm46)、[GLM-4.7](https://xingcanlee.github.io/InsideLLM/#/glm47)、[GLM-4.7-Flash](https://xingcanlee.github.io/InsideLLM/#/glm47-flash) | 4.7-Flash 使用全因果 MLA，其他三版使用 GQA |
| GLM | [GLM-5](https://xingcanlee.github.io/InsideLLM/#/glm5)、[GLM-5.1](https://xingcanlee.github.io/InsideLLM/#/glm51)、[GLM-5.2](https://xingcanlee.github.io/InsideLLM/#/glm52) | 5、5.1 逐层计算索引，5.2 开始使用 IndexShare |
| MiniMax | [MiniMax-M2.1](https://xingcanlee.github.io/InsideLLM/#/minimax-m21)、[MiniMax-M2.5](https://xingcanlee.github.io/InsideLLM/#/minimax-m25)、[MiniMax-M2.7](https://xingcanlee.github.io/InsideLLM/#/minimax-m27)、[MiniMax-M3](https://xingcanlee.github.io/InsideLLM/#/minimax-m3) | M3 前三层为 GQA，L3 起使用 MSA |
| Qwen | [Qwen3-Next-80B-A3B-Instruct](https://xingcanlee.github.io/InsideLLM/#/qwen3-next)、[Qwen3.5-27B](https://xingcanlee.github.io/InsideLLM/#/qwen35-27b)、[Qwen3.6-27B](https://xingcanlee.github.io/InsideLLM/#/qwen36-27b)、[Qwen3.6-35B-A3B](https://xingcanlee.github.io/InsideLLM/#/qwen36-moe) | 对照稠密与 MoE 前馈，查看 GDN 和 GQA 的混合排布 |
| Qwen | [Qwen3.8-27B](https://xingcanlee.github.io/InsideLLM/#/qwen38-27b)、[Qwen3.8-2.4T-A95B](https://xingcanlee.github.io/InsideLLM/#/qwen38-moe)、[Qwen3.8-Flash-Next](https://xingcanlee.github.io/InsideLLM/#/qwen38-next) | Flash-Next 包含 QSA、PLE 和门控残差 |
| DeepSeek | [DeepSeek-V4-Pro](https://xingcanlee.github.io/InsideLLM/#/dsv4-pro)、[DeepSeek-V4-Flash-0731](https://xingcanlee.github.io/InsideLLM/#/dsv4-0731)、[DeepSeek-V4-Pro-0813](https://xingcanlee.github.io/InsideLLM/#/dsv4-pro-0813) | 对照 V4 主干的压缩计划与专家规模 |
| DeepSeek | [DeepSeek-V4.1-Flash](https://xingcanlee.github.io/InsideLLM/#/dsv41-base)、[DeepSeek-V4.1-Flash-1017](https://xingcanlee.github.io/InsideLLM/#/dsv41-1017) | 保留 V4.1 初版与 1017 的固定配置和 DSpark 分支 |

### 浏览示例

[GLM-5.3 全景](docs/figures/glm53.png)中的索引来源可从 [L5 算子图](https://xingcanlee.github.io/InsideLLM/#/glm53/layer/5/attn?op=topk)回溯。[MiniMax-M3.1-Flash](docs/figures/minimax-m31-flash.png) 的 [MSA](https://xingcanlee.github.io/InsideLLM/#/minimax-m31-flash/layer/3/attn) 按 128 个位置分块。[Qwen4](docs/figures/qwen4-moe.png) 的 [PLE](https://xingcanlee.github.io/InsideLLM/#/qwen4-moe/layer/1/memory) 使用 2-gram / 3-gram 哈希和空洞卷积。[QSA](https://xingcanlee.github.io/InsideLLM/#/qwen4-moe/layer/3/attn) 的 2048 位置上限对应 512 个完整块。

[MiniMax-M2](docs/figures/minimax-m2.png)、[GLM-4.5-Air](docs/figures/glm45-air.png) 和 [Qwen3.5](docs/figures/qwen35-moe.png) 保留作结构对照。各模型均展示文本主干，仅 DeepSeek-V4.1-Flash 系列另含 DSpark Draft 分支。

层号从 0 开始。拖动画布平移，内容超出画布高度时，滚轮上下滚动，按住 Ctrl 或 Cmd 再滚动可缩放。单屏画布可直接用滚轮缩放。点击一层查看残差旁路和各子层的计算路径，点击对应图形打开单个模块的计算公式、张量、实现入口与算子图。层图和详情同步选中同一模块，拖动分隔条调整宽度。用左右方向键或方括号键切换模块。详情顶栏的选层菜单和翻页按钮可跨层查看同一模块，保留展开状态。悬停或用键盘聚焦层卡片可查看来源，触屏轻点可固定预览。点击图例或在「查找层」中按机制筛选，可高亮对应的层。点击面包屑或使用浏览器后退即可返回。

在 [DeepSeek-V4.1-Flash 全景](https://xingcanlee.github.io/InsideLLM/#/dsv41)点击「因果编码器」或「解码器」可高亮对应的 20 层。分界处标出 L20 如何从 L19 输出投影共享全局 KV。各层局部滑窗 KV 独立计算，详见 [CED 与解码器滑窗重放](docs/03-deepseek-v41.md)。

[DeepSeek 第 14 层](https://xingcanlee.github.io/InsideLLM/#/dsv41/layer/14)可点开 Engram、mHC、CSA2 和 MoE。对照 [L24 重算 Top-K](https://xingcanlee.github.io/InsideLLM/#/dsv41/layer/24/attn?op=index-score) 和 [L26 复用 KV+Top-K](https://xingcanlee.github.io/InsideLLM/#/dsv41/layer/26/attn?op=topk) 可追踪 L20 提供的 KV、索引 Key 和候选块。在 [mHC 读出算子图](https://xingcanlee.github.io/InsideLLM/#/dsv41/layer/14/read?op=root)中，选中 Weighted sum，通过右侧上游输入追溯 L13 FFN 的系数，或沿下游进入 [RMSNorm](https://xingcanlee.github.io/InsideLLM/#/dsv41/layer/14/read?op=norm) 查看 RMSNorm 缩放与增益。[DSpark 第二阶段](https://xingcanlee.github.io/InsideLLM/#/dsv41/dspark/2)可切换查看缓存构建与 Draft 生成路径。

[Qwen3-8B 第 0 层](https://xingcanlee.github.io/InsideLLM/#/qwen3-8b/layer/0)展示 Q、K、V 投影和 SwiGLU 分支。点击 [GQA 的 KV 组 3](https://xingcanlee.github.io/InsideLLM/#/qwen3-8b/layer/0/attn?group=3)可查到 Q12 至 Q15 共用 K3 和 V3。层图中的 Prefill 和 Decode 切换仅用于 DSpark 分支。在 Engram、位置相关的注意力和 MoE 中，可以切换关键场景。当前位置从 0 开始，上下文长度包含当前 Token，两者只读。以 [L16 的 CSA2](https://xingcanlee.github.io/InsideLLM/#/dsv41/layer/16/attn?token=1025&path=1) 为例，点「首次滑动」可看位置 0 移出窗口，点「超出 Top-K」可看 513 条压缩条目中最多选取 512 条。切到张量页可核对当前打分形状上限。在专家网格用方向键查看相邻专家。复制链接会记录选择，接收方须能打开同一站点或文件。

- [L26 的 Top-K 从哪里来](https://xingcanlee.github.io/InsideLLM/#/dsv41/layer/26/attn?path=1&op=topk)　直接读取 L24 的索引，L20 提供 KV，候选块通过 L24 间接影响 L26。
- [13 → 14 能否融合](https://xingcanlee.github.io/InsideLLM/#/dsv41/layer/14/memory?tab=2)　查看 Engram 为什么阻断跨层融合，再查看[同层 FFN](https://xingcanlee.github.io/InsideLLM/#/dsv41/layer/14/ffn?tab=2) 的专家直写与 Fallback 路径。
- [DSpark Draft 头](https://xingcanlee.github.io/InsideLLM/#/dsv41/dspark/2/head)　对照 Prefill 写缓存与 Decode Draft 生成，点阶段 0 可追到 37、38、39 的输入。

## 数据边界

在[实现页](http://127.0.0.1:5173/#/dsv4/layer/6/attn?tab=2&sourceOp=topk)按框架查看核心入口，展开可见相关执行分支。标有“通用算子”的链接只说明该算子的实现，整模适配和实际运行路径需要另行验证。维护者可用 `pnpm sources:check` 校验锁定源码，用 `pnpm sources:diff` 只读比较上游，详见[框架源码维护](docs/framework-sources.md)。

结构和维度来自[模型版本清单](models/index.json)与[实现基线](docs/sources.json)。逻辑图按机制展开，省略并行通信、内核细节和部分变换。哈希颜色、稀疏命中、路由 ID 都是确定性示例，参数计数只覆盖标注的逻辑矩阵。V4.1 主干依据固定源码展示 Engram Gate 分支与 Mega-mHC 融合边界。静态条件无法证明设备实际执行了融合。没有真实推理、Profiling 或视觉塔展开。

## 开发与校验

```sh
pnpm generate          # 按需下载固定配置，生成目录、源码索引与布局
pnpm format            # Prettier 格式化
pnpm format:check      # Prettier 格式校验
pnpm lint              # Oxlint 静态检查
pnpm check             # 生成、文档、格式、Lint、类型、Vitest
pnpm build             # 生成 dist/ 静态站
pnpm exec playwright install chromium firefox webkit
pnpm test:e2e          # 自动启动 Vite 预览并用 Chromium 检查构建结果
pnpm test:e2e --grep @smoke  # 核心交互
pnpm test:e2e models --grep dsv41  # 按文件和用例名筛选
pnpm test:e2e --last-failed  # 重跑上次失败的用例
ENGINE=firefox APP_URL=http://127.0.0.1:5173/ pnpm test:e2e
ENGINE=webkit APP_URL=http://127.0.0.1:5173/ pnpm test:e2e
pnpm check:sources     # 绕过缓存，联网核对固定版本的配置
pnpm check:sources dsv41 glm54  # 只核对指定模型
pnpm update:model glm54 --dry-run  # 预览上游 main 对应的提交和摘要
pnpm update:model glm54           # 校验后更新清单并写入缓存
```

[模型清单](models/index.json)锁定每个模型的提交和 SHA-256。`generate`、`dev`、`check` 和 `build` 首次运行需要联网下载缺失的 `config.json`，以后复用 `.cache/models/` 中校验通过的文件。浏览器只加载静态产物，无需连接 Hugging Face。

可通过 `HF_ENDPOINT` 指定镜像。`HF_TOKEN` 仅发送给官方 `https://huggingface.co`，请勿将凭据写入仓库。[技术设计](docs/02-architecture.md)说明了模型适配与样式分工。

更新时可用 `--rev <40 位提交 SHA>` 指定版本。运行后检查 `git diff` 中的清单和文档链接，复核实现与图中语义，再执行 `pnpm check` 和 `pnpm build`。常规构建不会自动升级版本。

[浏览器用例](scripts/e2e/)按场景隔离，默认本地 4 个并行进程，CI 使用 2 个。可用 `pnpm test:e2e --workers=1` 串行排查。失败时在 `test-results/` 保留截图和 trace，按终端提示运行 `pnpm exec playwright show-trace <trace.zip 路径>` 查看操作记录。

E2E 使用系统中文字体替代远程字体样式表，Linux 建议安装 `fonts-noto-cjk`。构建内的 Inter 和 JetBrains Mono 仍从本地站点加载。每个用例都检查未捕获的页面异常和意外的外部请求。

需要使用本机 Chrome 可指定 `CHROME_CHANNEL=chrome`。变更模型清单、图拓扑或布局参数后重跑 `pnpm generate`。其他前端修改通过 Vite 热更新。生成目录与工具缓存均不入库。

[产品路径](docs/01-product.md) · [技术设计](docs/02-architecture.md) · [DeepSeek 源码对照](docs/03-deepseek-v41.md) · [阶段计划和验收](docs/04-plan.md) · [组件组合](docs/05-components.md)

本项目独立实现。llm.arch、HuggingArch 仅用于设计比较，不读取它们的代码、YAML、快照或服务。Solid 2 与 Tailwind 负责页面和交互，算子图按计算分支排版，未覆盖的拓扑由 ELK 在构建期布局。配色和字体见 [theme.css](src/styles/theme.css)。Inter 与 JetBrains Mono 的拉丁字符及字体授权声明随页面打包，中文沿用系统字体。
