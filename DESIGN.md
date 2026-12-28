---
name: insidellm-design-system
description: "InsideLLM 的权威视觉、排版、科研插图与交互知识表达设计体系。以信息传递与注意力分配为核心，融合极净白画廊、精密中英混排、双管线科研插图语法与文字/公式/图形/交互四维联动。"
version: "4.0.0"
---

# Design like InsideLLM

**核心原则：信息传递与注意力分配优先 · 极净白画廊与内紧外松留白 · 科研插图级轻盈线稿 · 文字/公式/图形/交互四维联动。**

InsideLLM 是一个面向研究者与工程师的本地交互式大模型架构图谱与原理推演工作台。我们兼顾**专业性、信息密度、审美与易理解性**——既拒绝压抑沉重的纯黑实心块，也拒绝泛滥的 Tailwind 彩虹胶囊、卡片套卡片、多余分割线与 SaaS 营销壳子。

---

## 1. 排版与阅读韵律（Typography & Spatial Rhythm）

排版的本质是**信息传递与注意力分配**。层级依靠**样式（字号、字重、色值）**与**空间（亲密性、缩进、行宽）**双重杠杆共同建立，严禁在同一位置叠加过多样式。

### 1.1 角色化字阶与行高/字距

所有字号与行高定义在 [src/styles/theme.css](src/styles/theme.css)，首屏与常规 UI 控件禁止 `< 13px` 蚂蚁字：

| 角色 | Token | 字号 | 行高 | 字距 / 换行纪律 |
| --- | --- | --- | --- | --- |
| 首页主标题 | `h1` | `32px`（移动端 `26px`） | `1.12` | `-0.032em`、`text-wrap: balance` |
| 页面大标题 | `--text-display` | `22px` (`1.375rem`) | `1.18` | `-0.02em`、`text-wrap: balance` |
| 模块/区块标题 | `--text-heading` | `17px` (`1.0625rem`) | `1.32` | `-0.015em`、`text-wrap: balance` |
| 子标题 / 卡片标题 | `--text-subhead` | `15px` (`0.9375rem`) | `1.42` | `-0.014em`、`text-wrap: balance` |
| 正文说明（Prose） | `--text-prose` | `14.5px` (`0.90625rem`) | `1.72` | `font-weight: 420`、`-0.006em`、`max-w-[62ch]`、`text-wrap: pretty` |
| 常规界面控件（UI） | `--text-ui` | `14px` (`0.875rem`) | `1.5` | 按钮、列表项、表格正文 |
| 元数据与紧凑标注 | `--text-caption` | `13px` (`0.8125rem`) | `1.45` | 导航、图例、技术参数下限；表头/小标题可配 `+0.015em ~ +0.02em` 微字距 |

### 1.2 光学平衡与中英混排纪律

- **自动中英间距**：根元素启用原生 `text-autospace: normal`，在不污染复制文本的前提下自动提供符合 W3C CLREQ 的中英/数字微间距。
- **行内等宽视觉对齐**：等宽字体字宽与 x-height 偏大，正文段落与详情内的行内 `code` 统一缩放为 `0.875em`（`letter-spacing: -0.01em`），避免代码词在中文段落中显得突兀粗重。
- **版面灰度（Typographic Color）**：利用 `Inter` 可变字重（正文 `420`、标题 `600`）与柔和正文墨色 `--color-body` 控制段落整体灰度，在缩略或灰度视图下依然层次清晰。
- **数值对齐**：全局启用 `font-variant-numeric: tabular-nums`；数据矩阵表格的数值列（层数、维度、上下文等）统一采用 `font-mono tabular-nums` 并右对齐（`.numCol`）。
- **MathML 中文回退**：`.formula math` 强制追加 `var(--cjk)`，且 `.formula math mtext { font-family: var(--font-sans); }`，杜绝跨平台 `\text{中文}` 乱码。

### 1.3 亲密性（内紧外松）与去分割线原则

- **标题与内容亲密绑定**：子标题始终遵循**上宽下紧**（复用 [src/ui/styles.ts](src/ui/styles.ts) 的 `sectionHeading`：`mt-6 mb-2`），靠留白自然区分模块归属，而非为每个小节堆砌水平分割线。
- **减少嵌套边框**：弹窗（`<dialog>`）与抽屉内部直接采用细线分隔与留白排版，禁止“弹窗套卡片、卡片套子卡片、图标再套边框”的多重盒框。
- **线条要传递信息**。分组标题已有名称、色彩和层范围时，不再加竖线。保留数据流、依赖箭头、当前选择和帮助逐行对齐的细线。
- **文字只补充图中看不出的信息**。保留维度、单位、示意标识、来源和必要的交互反馈。已经由选项、连线或当前步骤表达的内容，不在图首、图尾重复。移除说明时一并清理边框和无用占位。

### 1.4 首页与画布

- **品牌标识**。InsideLLM 连写，Inside 和 LLM 同字重，分别使用正文墨色与品牌海蓝。导航与浏览器标签页共用[三层镂空图标](src/inside-llm.svg)，保留中心负形。
- **首页保持极简双栏选模型**。单行抬头下方紧接系列筛选与图例，主体采用宽屏 Master-Detail 分栏：左侧为留白分组的单行 3 列模型索引（模型名、统一比例带底轨层序列、估算参数），右侧为紧凑粘性预览卡，内嵌**可交互架构剖面图**（真实跨层共享弧线、循环回流、记忆节点、残差轨道与 FFN 稀疏刻度，支持指针扫查定位并点击直达对应层）与 40 点稀疏激活印章。不堆砌精选卡片带、机制速筛行或页尾重复统计；窄屏回落为双行简洁列表。
- **模型全景与 Attention 原理共用画布边界**。普通态保留全局导航，工具栏和画布左右对齐，画布有相同的细边框和页边距。缩放、适应画布和全屏操作放在画布右上方。只有主动进入全屏才铺满窗口，退出后恢复原有边界。
- **操作与结果分开**。Attention 原理页用“绑定模型”和“推演详情”标明操作。详情通过“公式推演”“显存估算”“数值实验”“源码”四个标签切换内容。显存数值与示例或模型、层、上下文和精度一起展示。底栏聚焦当前步骤和图元检视，逐步公式集中在抽屉中，标出当前步。

---

## 2. 色彩与画廊表面（Surface & Sparse Scientific Spot Colors）

所有颜色集中声明在 [src/styles/theme.css](src/styles/theme.css) 的原生 CSS `light-dark()` 中，组件与 SVG 内严禁硬编码 HEX。

### 2.1 极净白画廊 & Obsidian 深色表面

| 语义角色 | CSS Token | 浅色模式 (Light) | 深色模式 (Dark) | 用途 |
| --- | --- | --- | --- | --- |
| 画廊底面 / 纸面 | `--color-canvas` / `--color-paper` | `#FFFFFF` / `#FFFFFF` | `#0E1013` / `#13161B` | 全站通透底面，无灰底套白框 |
| 极轻次表面 | `--color-surface-subtle` / `-muted` | `#F8F9FA` / `#F1F3F5` | `#191D24` / `#20252E` | 表头、分段底槽、悬停微反馈 |
| 细线分隔 | `--color-line-subtle` / `--color-line` / `--color-line-strong` | `#F0F2F5` / `#E6E8EC` / `#CFD4DC` | `#1D2129` / `#252A33` / `#363D49` | 1px 精密分隔，无常驻阴影 |
| 文字层级 | `--color-ink` / `--color-body` / `--color-soft` / `--color-faint` | `#18191B` / `#45494F` / `#6B7280` / `#9AA0A6` | `#F2F4F7` / `#C8CDD5` / `#969EA9` / `#69707A` | 仅用于排版文字，严禁拿 `--color-ink` 填图元实心砖 |

### 2.2 四色科学专色（Sparse Scientific Spot Colors）

全站严禁使用 Tailwind 科技蓝/AI 紫/电子青/亮玫红，严格限定 **4 个印刷级科学专色**，图元内部以**纸白/极淡 `wash` 底 + 轻盈线稿**为主：

| 专色名称 | Token 族 | 浅色（Accent / Mark / Pale / Wash） | 深色（Accent / Mark / Pale / Wash） | 语义归属 |
| --- | --- | --- | --- | --- |
| **普鲁士海蓝**（Prussian Marine） | `--color-primary*` / `--color-mech-attn*` | `#1B4F72` / `#2A6B96` / `#BDD7EA` / `#F2F7FB` | `#68A8D8` / `#5C9ED0` / `#234766` / `#122333` | 品牌主行动色、全局/稀疏 Attention、KV 数据流、连续权重热力图 |
| **森林松绿**（Botanical Pine） | `--color-mech-mhc*` / `--color-mech-linear*` / `--color-latent*` | `#246B50` / `#348365` / `#B9DFCF` / `#F2F9F6` | `#5EC29A` / `#4EB38B` / `#1E4B3A` / `#10261E` | mHC/iHC/AttnRes 残差流、线性/滑窗注意力、Attention Lab V/潜变量、融合通过态 |
| **博朗信号橙**（Signal Vermilion） | `--color-mech-moe*` / `--color-mech-draft*` / `--color-hit*` | `#C84B1D` / `#D86336` / `#F3C9B8` / `#FDF5F2` | `#F08A5D` / `#E67C4E` / `#593323` / `#291913` | MoE/FFN 线稿、路由命中专家、Top-K 重选索引、解耦 RoPE 尾部、DSpark 与 Decode 闭环 |
| **学术赭金**（Scholarly Ochre） | `--color-mech-engram*` / `--color-diff-*` | `#9A6B16` / `#B58224` / `#E9D8AD` / `#FCF9F0` | `#E5B85B` / `#D6A94D` / `#4F3E1D` / `#241D0F` | Engram/PLE 条件记忆、架构对比 `.changed` 差异高亮 |

- **连续热力图**：统一使用 `color-mix(in srgb, <baseColor> <pct>%, var(--color-paper))`，双主题自动保证明度单调递增不反色。

---

## 3. 科研插图级双渲染管线 SVG 语法（Scientific Diagram Grammar）

本项目包含两条 SVG 渲染管线——**管线 A**（模型全景、分区、单层图、算子图：[src/styles/diagram.css](src/styles/diagram.css) + [src/ui/Glyphs.tsx](src/ui/Glyphs.tsx)）与**管线 B**（Attention Lab：[src/ui/attention-lab/flow/FlowPrimitives.tsx](src/ui/attention-lab/flow/FlowPrimitives.tsx)）。两条管线必须共享同一套出版级图形语言：

1. **四级线宽层级（Stroke Hierarchy）**：
   - `--stroke-frame`（`1px`）：分区外框（`.field`）、缓存容器底框，极轻底染（`fill-opacity: 0.18–0.24`）；
   - `--stroke-wire`（`1.35px`）：常规数据连线，统一 `stroke-linecap: round` 与 `stroke-linejoin: round`；
   - `--stroke-node`（`1.45px`）：功能模块框（`.shape`、`WeightBox`、`ModuleBox`）与运算圆环（`Add`、`OpCircle`）；
   - `--stroke-active`（`2px`）：选中态、跨层依赖迹线、算子邻域高亮边（`.edge.related`）。
2. **统一锐角矢量箭头**：管线 A（`ArrowTip`、算子图 marker）与管线 B（`FlowDefs`）统一采用收腰锐角矢量箭头（Notched vector arrow），替代粗钝实心三角形。
3. **防线字粘连与跨层底衬**：
   - 跨层依赖箭头（`Traces`）铺设纸面底衬（`var(--color-paper)` 粗描边），确保穿越图块与连线时路径依然锐利；
   - 数据线旁标签使用 `paint-order: stroke` 纸面光晕，避免文字被线条切断。
4. **去贴纸化图元容器**：`CacheStack` 等复合容器采用一体化细线内嵌表头（左对齐标题 + 右对齐等宽规格），禁止在边框上叠加突出圆角胶囊贴纸。
5. **聚光降噪与空间连续性**：
   - 算子图选中节点时，非邻接边柔和淡隐（`.edge.dimmed`），上下游直接依赖边高亮，立刻凸显数据流邻域；
   - 单层图和 Attention 原理图默认按当前可见内容的实际边界等比缩放并居中。仅绘制当前层和阶段使用的模块，Engram、PLE、DSpark 输入与采样头缺席时不留占位。手动缩放或平移后，切层保持主体位置，Prefill 和 Decode 分别记住视图。窄屏推演首尾展示完整路径，中间步骤跟随当前模块。
   - Attention Lab 分步推演时自动聚光当前步骤、柔和淡隐前序已完成步骤。

---

## 4. 四维联动知识表达（Prose × Formula × Diagram × Interaction）

借鉴可探索式技术写作理念，复杂架构原理必须打通**文字、公式、图形与交互**四个维度，让读者通过单变量操作直观验证机制因果：

1. **公式符号联动（[src/ui/FormulaLegend.tsx](src/ui/FormulaLegend.tsx)）**：
   - 在模块公式面板（`.equationPanel`）下方提供紧凑的语义 HTML 符号对照条（不额外引入 `<math>` 节点，保持主公式唯一）；
   - 关键符号直接绑定状态：点击 `g_j` 切换 Engram 门控（公式、路径图与示例选择同步更新），点击 `y_j` 轮换 mHC 高亮残差流，点击 `SWA`/`Top-K` 切换稀疏分支，点击 `w_e`/`S(h)` 在路由与共享专家间切换。
2. **分步推演同步公式与点击固定检视（[src/ui/attention-lab/flow/ArchitectureFlowView.tsx](src/ui/attention-lab/flow/ArchitectureFlowView.tsx)）**：
   - 全部 10 种注意力机制的每一步推演均配置精确的 `formulaTex`（[src/ui/attention-lab/flow/spec.ts](src/ui/attention-lab/flow/spec.ts)），切换步骤时同步更新底栏说明、SVG 聚光与抽屉中的 MathML 公式高亮，支持 `←` / `→` 键盘逐步推演；
   - 悬停图元即时预览张量形状与作用，**点击任意张量/权重/缓存图元可固定说明**（`Esc` 或按钮返回步骤说明）；
   - 「推演详情」面板（[src/ui/attention-lab/DetailDrawer.tsx](src/ui/attention-lab/DetailDrawer.tsx)）与主图双向同步当前步。宽屏并排展示，窄屏使用模态抽屉。默认展开当前步骤，可查看全部公式与当前步的真实框架源码锚点。
3. **事实边界不可篡改**：所有层数、维度、共享拓扑与源码行号均来自锁定上游配置；示意性哈希命中、稀疏选中与路由专家始终保持确定性并明确标注。

---

## 5. 反模式禁令（Anti-Patterns）

- 严禁 SaaS Hero 大横幅、Eyebrow 装饰眉标、双 CTA 按钮墙、常驻点阵背景噪音。
- 严禁在静态元数据（层数、维度、状态词）上堆砌彩色圆角胶囊或表格徽章瀑布；优先使用“6px 专色圆点 + 清晰文字”或纯净排版层级。
- 严禁 `transition: all` / `transition-all`，所有过渡显式声明属性（140–220ms `ease-out`）并遵循 `prefers-reduced-motion`。
- 严禁在组件中动态拼接 Tailwind 类名或硬编码 HEX 色值。

---

## 6. 复用原语与交付自检清单（Verification Checklist）

### 共享原语索引
- **设计 Token 单一真源**：[src/styles/theme.css](src/styles/theme.css)
- **语义配色映射**：[src/ui/tokens.ts](src/ui/tokens.ts)
- **共享 UI 组合类**：[src/ui/styles.ts](src/ui/styles.ts)（`wrap`、`canvasFrame`、`panel`、`button`、`primaryButton`、`segmented`、`paragraph`、`sectionHeading`、`sectionLabel`、`insetSurface`）
- **折叠行**：[Disclosure](src/ui/Disclosure.tsx) 保留原生展开语义。箭头收起时朝右，展开时朝下，标题用品牌色，计数保持次级。正文与标题文字左对齐，组尾留白。只有嵌套的源码列表使用细线表示从属关系，紧凑输入框保持行内排列。
- **SVG 图元原语**：管线 A [src/ui/Glyphs.tsx](src/ui/Glyphs.tsx) & [src/styles/diagram.css](src/styles/diagram.css)；管线 B [src/ui/attention-lab/flow/FlowPrimitives.tsx](src/ui/attention-lab/flow/FlowPrimitives.tsx)

### 每次视觉/交互改版必检项
1. **门禁全绿**：`pnpm check`（生成、文档引用、格式化、Oxlint、TypeScript、Vitest）、`pnpm build` 与 `pnpm test:e2e` 全部通过。
2. **双视口 × 双主题抽检**：在 **1280px 桌面端** 与 **390px 移动端**、**浅色与深色模式** 下检查首页、DeepSeek-V4.1 全景与 L14、Attention Lab（含分步推演与子图）、Compare 矩阵，确保零溢出、零截断、无深色反色。
3. **内容与状态核查**。检查未配置模块的层、推演首尾和首页筛选结果，确认没有装饰竖线、空框或重复说明。宽屏上对照两页的普通态边界并验证全屏往返。
4. **排版灰度与中英混排核查**：确认标题与正文间“内紧外松”、正文行宽克制、行内 `code` 光学字号协调、数值列对齐清晰、无多余分割线与卡片套卡片。
