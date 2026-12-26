---
name: llminside-design-system
description: "LLMInside 的权威视觉与交互设计规范。采用极净白画廊（Crisp Gallery White）+ 轻盈线稿（Airy Linework）+ 少而准的科学专色（Prussian Marine Blue / Botanical Pine / Signal Vermilion / Scholarly Ochre），彻底告别黑沉复印感与 Tailwind 蓝紫青 AI 味。"
version: "3.0.0"
---

# Design like LLMInside

**核心原则：极净白画廊底面 + 轻盈线稿与留白 + 少而准的科学专色。**

LLMInside 是一个面向研究者与工程师的本地交互式大模型架构图谱与原理推演工作台。我们既拒绝压抑沉重的纯黑/炭灰实心块，也拒绝泛滥的 Tailwind 科技蓝/AI 紫/青绿彩虹与 SaaS 营销壳子。

---

## 1. 视觉体系（Visual System）

### 1.1 极净白画廊表面（Crisp Gallery White & Obsidian）

所有颜色集中声明在 [src/styles/theme.css](src/styles/theme.css) 的原生 CSS `light-dark()` 中，组件与 SVG 内严禁硬编码 HEX。

| 语义角色 | CSS Token | 浅色模式 (Light) | 深色模式 (Dark) | 用途 |
| --- | --- | --- | --- | --- |
| 画廊底面 / 纸面 | `--color-canvas` / `--color-paper` | `#FFFFFF` / `#FFFFFF` | `#0E1013` / `#13161B` | 全站通透纯白画廊，无灰底套白框 |
| 极轻次表面 | `--color-surface-subtle` / `-muted` | `#F8F9FA` / `#F1F3F5` | `#191D24` / `#20252E` | 表头、分段底槽、悬停微反馈 |
| 细线分隔 | `--color-line-subtle` / `--color-line` / `--color-line-strong` | `#F0F2F5` / `#E6E8EC` / `#CFD4DC` | `#1D2129` / `#252A33` / `#363D49` | 1px 精密分隔，无常驻阴影 |
| 文字层级 | `--color-ink` / `--color-body` / `--color-soft` / `--color-faint` | `#18191B` / `#45494F` / `#6B7280` / `#9AA0A6` | `#F2F4F7` / `#C8CDD5` / `#969EA9` / `#69707A` | 仅用于排版文字，严禁拿 `--color-ink` 填图元砖块 |

### 1.2 少而准的科学专色（Sparse Scientific Spot Colors）

全站摒弃 `#2563EB` 科技蓝、`#6D48D4` AI 紫、`#0D9488` 电子青、`#BE3A64` 亮玫红，只保留 **4 个克制、印刷级、去 AI 味的科学专色**，且图形内部以**白底/极淡轻染底 + 轻盈线稿**为主：

| 专色名称 | Token 族 | 浅色（Accent / Mark / Pale / Wash） | 深色（Accent / Mark / Pale / Wash） | 语义归属 |
| --- | --- | --- | --- | --- |
| **普鲁士海蓝**（Prussian Marine） | `--color-primary*` / `--color-mech-attn*` | `#1B4F72` / `#2A6B96` / `#BDD7EA` / `#F2F7FB` | `#68A8D8` / `#5C9ED0` / `#234766` / `#122333` | 品牌 Logo 与主行动色、Attention、KV 数据流、连续权重热力图 |
| **森林松绿**（Botanical Pine） | `--color-mech-mhc*` / `--color-mech-linear*` / `--color-latent*` | `#246B50` / `#348365` / `#B9DFCF` / `#F2F9F6` | `#5EC29A` / `#4EB38B` / `#1E4B3A` / `#10261E` | mHC/iHC/AttnRes 残差流、线性/滑窗注意力、Attention Lab V/潜变量、融合通过态 |
| **博朗信号橙**（Signal Vermilion） | `--color-mech-moe*` / `--color-mech-draft*` / `--color-hit*` | `#C84B1D` / `#D86336` / `#F3C9B8` / `#FDF5F2` | `#F08A5D` / `#E67C4E` / `#593323` / `#291913` | MoE/FFN 线稿、路由命中专家、Top-K 重选索引、解耦 RoPE 尾部、DSpark 与 Decode 闭环 |
| **学术赭金**（Scholarly Ochre） | `--color-mech-engram*` / `--color-diff-*` | `#9A6B16` / `#B58224` / `#E9D8AD` / `#FCF9F0` | `#E5B85B` / `#D6A94D` / `#4F3E1D` / `#241D0F` | Engram/PLE 条件记忆、架构对比 `.changed` 差异高亮 |

- **轻盈线稿原则**：像 MoE 的 `Shared`、路由专家块、`WeightBox`、`ModuleBox` 等图形默认采用**极淡 `wash` 底色 + `1px–1.35px` 纤细专色描边 + 深/专色文字**，只在选中激活时转为实心填充，保证整张图始终轻盈透亮。
- **连续热力图**：统一使用 `color-mix(in srgb, <baseColor> <pct>%, var(--color-paper))`，双模式自动保证对比度递增不反色。

### 1.3 严格字号纪律与公式回退

- **4 档紧凑字阶，首屏零 `< 13px` 蚂蚁字**：`--text-caption`（**13px**，按钮/导航/元数据下限）、`--text-ui` / `--text-prose`（**14px**，正文与列表统一字号）、`--text-heading`（**17px**）、`--text-display`（**22px**；首页 `<h1>` 32px 与顶栏品牌 20px 独立定级）。
- **字体**：`Inter` + 系统中文无衬线 + `JetBrains Mono`（数值全局 `tabular-nums`）。
- **MathML 中文回退**：`.formula math` 强制追加 `var(--cjk)` 且 `.formula math mtext { font-family: var(--font-sans); }`，根治跨平台 `\text{中文}` 乱码豆腐块。

---

## 2. 开屏与分画布规范（Canvas Discipline）

1. **首页（[Home.tsx](src/ui/Home.tsx)）— 直出图谱索引，拒绝 SaaS Hero**：
   - 无居中营销大横幅、无标题上方 Eyebrow 眉标、无双 CTA 按钮墙；
   - 顶栏左对齐 `<h1>` + 单句说明 + 唯一主按钮（“进入模型全景”）与文字链（“架构对比矩阵 →”）；
   - 紧接 3 列细线分隔的问题导向精选入口（无卡片套卡片）与单行系列筛选 + 搜索条，首屏直接进入模型目录。
2. **模型全景与单层图（[Overview.tsx](src/ui/Overview.tsx) / [MultiStream.tsx](src/ui/MultiStream.tsx) / [DeepSeekPaths.tsx](src/ui/DeepSeekPaths.tsx)）**：
   - 无 Engram 的层（如 L0）保留跨层空间连续性（切层 L0 → L1 时 Attention / MoE 像素位置完全锁定不跳动），并在顶部空槽以极轻 1px 虚线框注明“本层未配置 Engram · 残差直通”，消除突兀空白感；
   - `.field` 底色极轻（`fill-opacity: 0.35`），无 `.dot-grid` 点阵噪点；`Shared` 与路由专家采用轻盈线稿框而非厚重实心砖。
3. **Attention Lab（[AttentionLab.tsx](src/ui/attention-lab/AttentionLab.tsx) / [MainFlowDiagram.tsx](src/ui/attention-lab/flow/MainFlowDiagram.tsx)）**：
   - 拆掉外层“卡片套工具栏”的多重边框，采用顶栏下直接通栏铺开的极净白画廊工作区；
   - 去掉画布顶部装饰性静态胶囊和底部 Prefill 大圆角胶囊，改用干净排版文字；分步推演时自动聚光当前步骤（前序步骤柔和淡隐）。
4. **对比矩阵（[Compare.tsx](src/ui/Compare.tsx)）**：
   - 去掉 47 行表格内重复的方框徽章瀑布，改用“6px 科学专色圆点 + 清晰文字”的极净排版层级；直角 `LayerStrip` 以普鲁士海蓝 vs 森林松绿清晰呈现混合层序。

---

## 3. 工程与动效铁律

- 严禁 `transition: all` / `transition-all`，所有过渡显式声明属性（140–220ms `ease-out`），并遵守 `prefers-reduced-motion`。
- 严禁在静态元数据（节点数、维度、规格）上滥用装饰胶囊或方框；边框形态优先留给可交互控件与表格差异态。
- 每次视觉修改须经真实浏览器抽检 Desktop（1280px）与 Mobile（390px）、浅色与深色双模式，并通过 `pnpm check`、`pnpm build`、`pnpm test:e2e`。
