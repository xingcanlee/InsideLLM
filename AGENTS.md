# AGENTS.md — InsideLLM

本文件为在 `InsideLLM` 仓库中工作的 AI 编码代理提供权威的工程约定、架构边界、设计约束与校验流程。

---

## 1. 项目定位与不可违背边界

InsideLLM 是一个纯前端静态构建的**本地交互式大模型架构浏览、算子追溯、Attention 原理推演与跨版本对比工具**。

- **技术栈**：Solid 2 (`solid-js` + `@solidjs/web`)、Vite 8、TypeScript 7、Tailwind CSS 4 (`@tailwindcss/vite`)、Kobalte Core、D3 Zoom、ELK.js（构建期布局）、Temml（本地 MathML 公式）、Zod、Vitest、Playwright、Oxlint、Prettier。
- **运行环境**：Node `26.13.0` + pnpm `12.18.0`。若本机仓库根目录下存在 `.tools/bin`，执行命令前可设置：
  ```sh
  export PATH="$PWD/.tools/bin:$PATH"
  ```
- **零外部运行时依赖**：浏览器端只加载静态产物，**严禁在运行时发起任何第三方网络请求**（`scripts/check-app.mjs` 会严格拦截并报错；仅允许本地 origin 与已配置字体源）。
- **事实边界绝对不可篡改**：
  - 所有模型结构、层数、维度与跨层共享关系均由 [models/index.json](models/index.json) 锁定 commit 与 SHA-256，实现出处锁定在 [docs/sources.json](docs/sources.json)。
  - **严禁臆造或修改模型配置、维度、层号或源码行号**。示意图（哈希、稀疏命中、路由 ID）必须保持确定性且明确标注为示意。
  - 不读取任何外部竞品项目（如 llm.arch / HuggingArch）的代码、快照或接口。

---

## 2. 仓库结构与双渲染管线

修改前端代码前，先明确目标属于哪一层、哪条渲染管线：

| 目录 / 文件 | 职责 |
| --- | --- |
| `models/index.json`、`docs/sources.json` | 锁定的上游模型清单、SHA-256 摘要与源码基线 |
| `scripts/` | 构建期配置下载/校验、模型适配器（`adapters/`）、ELK/分支布局计算（`paths.ts`）、`generate.ts` 生成器与各类检查脚本 |
| `src/generated/` | `pnpm generate` 生成的 `catalog.json` 与 `layouts.json`（**禁止手改，不入库**） |
| `src/domain/` | 纯领域逻辑：模型恢复、步骤、算子图、全景/分区拓扑、参数估算、对比路由、Attention Lab 数学与场景（不依赖 UI 框架） |
| `src/controller.ts` | Solid 2 全局状态与 URL Hash 路由同步控制器 |
| `src/styles/theme.css` | 全局设计 Token 单一真源（Tailwind v4 `@theme static` + CSS `light-dark()`） |
| `src/styles/diagram.css` | **渲染管线 A**（架构浏览）SVG 样式与交互状态 |
| `src/ui/` | 页面与组件：`Home.tsx`、`Overview.tsx`、`RegionFigure.tsx`、`LayerFigure.tsx`、`MultiStream.tsx`、`DeepSeekPaths.tsx`、`LayerWorkspace.tsx`、`Operators.tsx`、`Compare.tsx`、`styles.ts`、`tokens.ts` |
| `src/ui/attention-lab/` | **渲染管线 B**（Attention 原理推演）：`AttentionLab.tsx`、`flow/ArchitectureFlowView.tsx`、`flow/MainFlowDiagram.tsx`、`flow/DrillDiagrams.tsx`、`flow/ExtendedFlows.tsx`、`flow/FlowPrimitives.tsx` |
| `tests/` | Vitest 单元测试（模型、机制、对比、分区、Flash、Attention Lab、来源校验等） |

> **关键提醒**：本项目存在两套独立的 SVG 渲染样式入口：
> - **管线 A**（模型全景 / 分区 / 单层图 / 算子图）：由 `src/styles/diagram.css` + `src/ui/tokens.ts` + 机制类名（`.engram`/`.mhc`/`.csa`/`.moe`/`.draft`）驱动。
> - **管线 B**（Attention Lab）：由 `src/ui/attention-lab/flow/FlowPrimitives.tsx` 的色板与图元原语驱动。
>
> 做全局视觉改版时，必须保持两条管线共享同一套 [DESIGN.md](DESIGN.md) 视觉语言与 `theme.css` Token，不能只改一条。

---

## 3. 视觉与 UI 改动强制规范

任何涉及样式、配色、排版、布局、SVG 图形或交互反馈的改动，**开工前必须阅读并严格遵守 [DESIGN.md](DESIGN.md)**：

1. **极净白画廊 + 轻盈线稿 + 少而准的科学专色**：底面保持纯白画廊（无灰底套白框、无 SaaS Hero、无 Eyebrow 眉标、无装饰胶囊、无画布点阵）；专色严格使用普鲁士海蓝（Attention/品牌）、森林松绿（mHC/Linear/V）、博朗信号橙（MoE/路由命中/Top-K/DSpark）与学术赭金（Engram/Diff），严禁回退为 Tailwind 科技蓝/紫/青或沉重炭黑实心块。
2. **字号与动效卫生**：首屏与常规 UI 控件禁止 `< 13px` 文字；MathML 须保留 `var(--cjk)` 及 `mtext` 字体回退防止中文变方框；严禁使用 `transition-all`。
3. **禁止硬编码色值**：所有颜色必须来自 [src/styles/theme.css](src/styles/theme.css) 的语义 Token；浅/深双模式统一通过原生 CSS `light-dark()` 声明，连续热力图统一通过 `color-mix(in srgb, ..., var(--color-paper))` 实现，确保深色模式不发生明度反转。
4. **Tailwind CSS 4 纪律**：在 Solid 组件中始终编写完整静态类名（可配合 [src/ui/styles.ts](src/ui/styles.ts) 的 `cn()`），禁止动态字符串拼接类名（如 `` `bg-${tone}` ``）。
5. **复用共享样式**：按钮、面板、分段控件、输入框、弹窗优先复用 `src/ui/styles.ts` 导出的组合常量，不随意在单页另起圆角、阴影或间距体系。
6. **拒绝模板化反模式**：遵守 `DESIGN.md` 第 5 节的禁令（无 Hero 光晕、无默认七色机制彩虹、无表格彩色胶囊泛滥、无圆角数据格、无常驻点阵背景噪音）。

---

## 4. 代码与稳定性契约

### Solid 2 与组件编写
- 遵守 Solid 2 细粒度响应式习惯：派生态用 `createMemo`，上下文切换用 `<Show keyed>`，列表用 `<For>`，避免破坏响应追踪的提前解构。
- `DiagramCanvas` 负责 D3 Zoom 平移缩放与视口测量，图表坐标必须由容器测量或确定性 `viewBox` 派生，避免依赖窗口全局变量造成窄屏裁切。
- 弹层（`Operators`、`MemoryPanel`、`Damp Gate`、术语表）统一使用原生 `<dialog>` + `showModal()`，菜单与下拉统一沿用 Kobalte（`ModelPicker` / `ChoiceMenu`）。

### 首页与画布回归
- 首页改版须验证搜索、系列筛选、无结果、重置、模型跳转与专题入口。层序列取自模型目录，筛选前后使用同一比例。
- 全景和 Attention 原理复用 `wrap`、`canvasFrame` 与 `DiagramCanvas`。修改布局时在宽于内容上限的视口比较普通态实际边界，验证按钮、`F` 与 `Esc` 全屏往返及 `data-fullscreen` 状态。
- 改动图中文字或占位时按 [DESIGN.md](DESIGN.md) 第 1.3–1.4 节检查。覆盖无条件记忆层与有条件记忆层切换，以及推演步骤与公式抽屉同步，保留无障碍名称和键盘操作。

### 保护 E2E DOM 与可访问性契约
`scripts/check-app.mjs`、`scripts/check-compare.mjs` 和 `scripts/check-layout.mjs` 依赖大量稳定的语义属性与选择器。**重构 UI 时严禁随意删除或改名以下挂钩**（如确需变更，必须同步更新测试并说明原因）：
- 路由与关键属性：`data-home-model`、`data-layer`、`data-step`、`data-choice`、`data-region`、`data-trace`、`data-role`、`data-highlight`、`data-dependency`、`data-op`、`data-field`、`data-selected`、`data-fullscreen`、`data-attention-lab`
- 关键结构类名与无障碍名称：`.homePage`、`.paper`、`.board`、`.detail`、`.inspector`、`.hotspot`、`.modelName`、`.choicePopup`、`.choiceItem`、`.controls button` 的 `aria-label`、按钮精确文案（如 `进入模型全景`、`重置筛选`、`全部层`）
- 溢出检测目标：`body`、`.picture`、`.context`、`.blockHead`、`.bar`、`.node`、`.phase`、`.draftChain`、`.spec dl`（在 390px 与 1280px 宽度下必须满足 `scrollWidth <= clientWidth + 2`）。

### 文档与产物纪律
- `scripts/check-docs.mjs` 会校验 `README.md` 与 `docs/*.md` 中的全部本地相对路径、本地 Hash 路由与固定源码提交链接；修改文档或模型路由后必须跑 `pnpm check:docs`。
- 变更 `models/index.json`、算子图拓扑或布局逻辑后，必须运行 `pnpm generate`。
- 严禁提交 `.cache/`、`dist/`、`src/generated/`、`.tools/`、`.local/` 或任何凭据（`HF_TOKEN` 等）。

---

## 5. 标准开发与验证命令

```sh
# 1. 生成模型索引与布局（变更模型/拓扑后必跑）
pnpm generate

# 2. 格式化代码
pnpm format

# 3. 完整静态与单元测试门禁（提交前必跑）
pnpm check
# 等价于：pnpm generate && pnpm check:docs && pnpm format:check && pnpm lint && pnpm typecheck && pnpm test

# 4. 生产构建
pnpm build

# 5. 端到端与布局回归（改动 UI / 样式 / 交互后必跑）
pnpm test:e2e
# 多浏览器或指定本地开发服务：
# ENGINE=firefox APP_URL=http://127.0.0.1:5173/ pnpm test:e2e
# CHROME_CHANNEL=chrome pnpm test:e2e

# 6. 模型配置核查与受控更新（仅显式要求更新模型时使用）
pnpm check:sources [modelId...]
pnpm update:model <modelId> --dry-run
```

---

## 6. 变更交付标准（Definition of Done）

完成任意代码或视觉改造前，必须满足以下全部条件：

1. `pnpm check` 全部通过（零 Prettier 差异、零 Oxlint 警告、零 TypeScript 错误、全部 Vitest 通过、文档引用校验通过）。
2. 涉及 UI、样式或交互变更时，`pnpm build` 与 `pnpm test:e2e` 全部通过。
3. 涉及视觉改版时，对照 [DESIGN.md](DESIGN.md) 第 6 节自检清单，至少在 **1280px 桌面端** 与 **390px 移动端**、**浅色与深色双主题** 下验证关键页面（首页、DeepSeek-V4.1 全景与 L14、Attention Lab、Compare 矩阵）无溢出、无截断、无深色模式反色缺陷。
4. 仅改动任务范围内的文件，保持 diff 干净聚焦，不引入未授权的新第三方依赖。
