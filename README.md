# LLMInside

**从一层模型，追到一条真正有源码依据的算子路径。**

LLMInside 是面向模型研究和推理开发者的交互式架构浏览器。首版只支持 [DeepSeek-V4.1-Flash](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash)。计划通过 GitHub Pages 提供静态网页，访问者无需 Python、模型权重或加速卡。

> 当前阶段为 **v0.1 设计评审**。已经初始化 Git、pnpm 依赖和文档检查。包含可操作的 Layer 14 整层交互原型与 mHC 单项样例，完整应用、模型编译器与发布工作流尚未实现，仓库尚未发布。

## 先看哪一份

| 文档 | 可以决定什么 |
| --- | --- |
| [01 · 产品与交互](docs/01-product.md) | 第一版具体展示什么，Layer 14、Layer 26 和 DSpark 如何操作 |
| [组件设计与组合示例](docs/05-components.md) | 从网格、矩阵和多流连线到 SWA、DSA、CSA、HCA、CSA2、mHC 和 DSpark |
| [02 · 技术设计](docs/02-architecture.md) | Solid 2、Tailwind、Kobalte、ELK、D3 各自负责什么，如何独立生成模型图 |
| [03 · 模型与融合依据](docs/03-deepseek-v41.md) | 官方模型、vLLM 和 Ascend 的实现差异，条件与例外如何判定 |
| [04 · 开发与发布](docs/04-plan.md) | 任务、依赖、验收、测试矩阵和 GitHub Pages 回滚 |
| [来源清单](docs/sources.json) | 待实现的模型生成器和源码跳转共同使用的版本基线 |

## 第一版的三个验收问题

1. 打开 Layer 14，能否解释 Engram 把哪些 Token 信息注入四条残差流，以及为什么 13 → 14 的跨层融合会受阻？
2. 打开 Layer 26，能否分别追到 Layer 20 的压缩 KV 和 Layer 24 的 Top-K，并说明候选块的间接来源？
3. 从主干跳转 DSpark，能否看到第 37、38、39 层在哪个位置取值，以及最后如何进入 Markov 和置信度分支？

## 设计原型

![Layer 14 联动演示](docs/figures/layer14.gif)

[静态截图](docs/figures/layer14.png) · [mHC 独立视图](docs/figures/mhc.png)

默认进入 Layer 14。点「逐步演示」沿七步计算路径查看 Engram、两次 mHC 读写、CSA2 和 MoE。可以直接选中间的 N-gram、混合矩阵列、注意力窗口和专家格，右边切换机制、张量与融合说明。窄屏上点节点打开详情。

原型使用手工标注的层事实和固定示例 Token，未接入图生成器，未测量路由、注意力权重或设备性能。构建后直接打开 `dist/layer14.html`，原先的独立视图仍可通过 `dist/mhc.html` 打开。

配色和字体集中在 [theme.css](prototype/theme.css)。离线版内嵌 Inter 与 JetBrains Mono 的拉丁字符集和授权声明，中文使用系统字体。

## 本地检查

使用 `.node-version` 对应的 Node.js 和 `package.json` 指定的 pnpm。当前锁定 Node.js 26.13.0、pnpm 12.18.0。在 WSL 中应使用 Linux 工具链，避免调用 Windows 的 pnpm 脚本。

```sh
pnpm install --frozen-lockfile
pnpm check
pnpm dev
# 或者生成两个离线页面
pnpm build:preview
# 使用已安装的 Playwright Chromium 做浏览器回归
pnpm test:preview
```

当前 `check` 检查原型类型、文档引用、来源清单与条件示例的基本一致性，不会运行模型或访问远端。后续命令见开发计划。

## 仓库边界

- 独立编写领域模型、图生成、融合判定和视图。llm.arch 与 HuggingArch 仅供设计比较，不引入其代码、YAML、快照、导出图、子模块或服务。
- 采用成熟框架解决通用 UI、布局和交互。以官方配置和推理源码为依据，保留固定版本与出处。生产构建只读取仓库内复核过的事实数据。
- 默认分支 `main`，提交 `pnpm-lock.yaml`。生成产物、模型文件、密钥、本地工具缓存不入库。当前为私有开发包，公开发布前再确认本项目许可证及第三方声明。
