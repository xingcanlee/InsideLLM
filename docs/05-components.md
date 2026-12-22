# 05 · 从小图到可组合的机制

**以用户能问出的问题划分组件。** 单元格的绘制可以共用，点击后的含义由各机制解释。比如点击专家 17 要看路由和权重，点击注意力第 17 列可能要追到另一层产生的压缩槽位。图形相似不代表数据结构相同。

![mHC 单屏原型，选定输出流与对应矩阵列](figures/mhc.png)

## 1. 哪些值得封装

| 用户看到什么 | 共享绘图能力 | 对外的语义组件 | 必须由上层提供的信息 |
| --- | --- | --- | --- |
| 小方格里点亮若干专家 | CellGrid，批量绘格与键盘定位 | ExpertPool | 专家 ID、路由集合、Top-K、共享分支、示例来源 |
| gate、up、down 矩形 | MatrixGlyph + ScaleLegend | ProjectionStrip | 逻辑输入输出轴、分组、切片、共享或打包关系 |
| 蓝色注意力方格、选中行 | CellGrid + Axis + RangeOutline | AttentionMap | 每条路径的列空间、可见范围、候选和命中、是否示意 |
| KV 缓存横条 | MetricBar + ScaleLegend | CacheBreakdown | 窗口与共享槽、量纲、dtype、实际持有者、估算口径 |
| 多条旁路，混合后回写 | LaneBundle + PortNode + EdgePath | ResidualFlow | 输入流、读出、残差变换、写回、系数来源、内嵌子图 |
| N-gram 查表与注入 | TokenStrip + LookupTable + LaneBundle | EngramView | 哈希列、表槽、每流门、共用值、屏蔽条件 |
| 多层抽取、草稿、验证 | TapList + StageStrip + TokenStrip | DraftPipeline | 抽取端口、阶段、草稿位置、头、阶段条件 |
| 可展开标题与右栏 | 原生 details 或 Kobalte + Tailwind | MechanismCard、Inspector、SourceLink | 插槽、稳定引用、指标、证据、展开状态 |
| 算子边框跨越多个区域 | BoundaryBracket + StatusLabel | FusionOverlay | 边界成员、条件、阻断原因、实现源码 |

**拆分次序**　先实现 Layer 14 一张卡和一个展开视图。第二个真实使用者出现时再提取公共几何与事件逻辑。表中列出职责，初版允许同文件内的小函数。单个方格、单根线、单行说明、每种激活函数都无需独立组件。矩阵用矩形和纹理填充，专家格或掩码用批量绘制，避免为几十万权重创建 DOM。

## 2. 三种尺度，共用一份选择状态

- **摘要**　层列表放一枚图标、角色和两个关键数，例如 `4 streams`、`6 / 384 + 1`。只显示局部连线，不跑自动布局。
- **机制**　卡片内显示可交互的小图、公式与来源。图例和选择联动，保留当前 token 或 query。宽屏左右排，窄屏上下排。
- **算子**　展开选定子图，上下游保留短端口。仅这里使用 ELK。切换到 Ascend 后叠加融合范围，仍能返回之前的格子、残差流或草稿位置。

外壳只管标题、工具区、内容与说明插槽。使用 Solid 的普通组件组合，避免解析自定义页面 DSL。下面是建议接口，代码仅作设计示例。

```tsx
<MechanismCard title="Attention" summary={roleLabel()}>
  <ResidualFlow spec={attnBoundary()} selection={selection()} onPick={pick}>
    <AttentionView plan={attention()} onPick={pick} />
  </ResidualFlow>
  <EvidenceList refs={evidence()} />
</MechanismCard>
```

`ResidualFlow` 内可换成 MoE、Dense FFN 或折叠的子图入口。流图根据容器测量结果把内容放入预留区域，内部卡片独立排版。摘要只保留子图入口。Engram 是层入口对多流的更新，单独排在 Attention 前，不能强塞到每个子层槽里。

## 3. 注意力拆成并行路径

一层可以同时读取本地窗口与历史槽位。按相互独立的路径建模，每条路径都要说明 **读什么、怎么选、谁提供**。头分组、投影、位置编码、量化分别记录，避免枚举出 `isCSA && isMLA && isShared` 之类的组合。

```ts
type PortRef = { node: string, port: string }
type Selection =
  | { kind: 'all-visible' }
  | { kind: 'topk', k: number, indexer: PortRef, candidates?: PortRef }
  | { kind: 'reuse', indices: PortRef }
type ReadPath =
  | { kind: 'window', width: number, kv: PortRef }
  | { kind: 'tokens', kv: PortRef, select: Selection }
  | { kind: 'slots', ratio: number, kv: PortRef, select: Selection }
type AttentionPlan = {
  query: PortRef
  paths: readonly ReadPath[]
  combine: 'joint-softmax' | 'separate-then-merge'
  output: PortRef
}
```

端口指向生成器、外部缓存或其他层。压缩器的重叠、池化、位置规则留在相应节点中。`ratio=1` 依然有槽和索引。组合策略决定是否共用归一化，不能从图上画了两条带就推断两次 Attention。

| 机制或变体 | 可组合的路径 | 展开后的关键交互 | v0.1 |
| --- | --- | --- | --- |
| 全因果 / SWA | 全部可见 token / 最近 W 个 token | 移动 query，对照逻辑位置与环形缓存 | SWA 实现，全因果作测试 |
| [DSA · V3.2](https://huggingface.co/deepseek-ai/DeepSeek-V3.2) | 原始 token + Indexer 选 Top-K | 点击选中位置看索引分数与主注意力的区别 | 扩展样例 |
| [CSA · V4](https://huggingface.co/deepseek-ai/DeepSeek-V4-Flash/blob/main/inference/model.py) | 窗口 + 压缩槽 + Indexer | 槽映射回覆盖的原始区间，可表示重叠 | 扩展样例 |
| [HCA · V4](https://huggingface.co/deepseek-ai/DeepSeek-V4-Flash) | 窗口 + 重压缩槽，遍历可见槽 | 对照槽覆盖范围与窗口，不画 Top-K | 扩展样例 |
| CSA2 · L14 | 窗口 + 本层生成槽 + 本层选取 | 点开压缩、索引、写缓存的分叉 | 实现 |
| CSA2 · L24 | 窗口 + 读取 L20 槽 + 在候选块内重新选取 | 点候选回 L20，点结果停留在 L24 | 实现 |
| CSA2 · L26 | 窗口 + L20 槽 + 复用 L24 结果 | 显示两个直接来源和一条间接链 | 实现 |

**显示规则**　横轴分区标明 token、压缩槽、候选块，纵轴是 query。索引、候选块、最终读集合使用不同图例。框选一个槽可以反查原文区间，但不把整个区间画成实际点积。给定 query 位置 q，从 0 计的因果 SWA 区间为 `[max(0,q-W+1), q]`。示例 q=130、W=128 命中 3…130。百万长度仅传区间、稀疏 ID 和分桶密度，缩放到足够细才显示单元。模型配置只能确定可见范围和预算，无法确定某个 token 真正选中的列。

## 4. mHC 要能表达跨子层的数据

1. **读出**　输入 `X[C,D]` 用来自前一子层的 `pre[C]` 加权求和得到 `h[D]`，再归一化并送入内容槽。
2. **并行计算系数**　当前 X 产生 `preNext[C]`、`post[C]`、`comb[C,C]`。前者接到下一个子层，后两者留在当前子层。用虚线标注系数依赖，点击可展开投影和 Sinkhorn。
3. **写回**　每条输出 `Y[j] = post[j] × block(norm(h)) + Σᵢ comb[i,j] × X[i]`。默认折叠 C² 条边为矩阵。选输出 j 时只展开该列及其输入贡献，未知权重不编码成线宽。
4. **复用**　普通残差用单流、恒等旁路和相加。门控残差在写回端增加 gate。mHC 有独立的混合矩阵和延后的 pre。均可复用流束与端口。流数来自张量轴，支持 1、4、8 的示例，宽度不足时合并成带数量标记的流束。
5. **融合**　跨层融合按实际算子集合圈选。13 → 14 在 Engram 前断开，14 内部仍可显示候选。收起内容时把标记映射到最近可见边界，不能把整层染成“已融合”。

## 5. MoE、Engram 与 DSpark 的组合

- **MoE**　Router → ExpertPool → Combine，共享专家另走一条线。主干为 384 选 6 加 1 个共享专家，草稿改为 128 选 3，直接复用 ExpertPool。展示的示例 ID 固定且可复现，标明“示意”。共享专家不消耗 Top-K 名额。权重带按输入宽、输出高画出 gate/up 各 5120 → 2304，down 为 2304 → 5120。合并存储时画一个外框及两个分区，逻辑参数只算一次。截图中的 256 选 8 和门控规则不沿用。
- **Engram**　同一 TokenStrip 展示 2、3、4-gram，按 8 个哈希头分组。点击一组追到查表、拼接与投影，分出四份 key、一个共享 value。复用 LaneBundle 展示逐流注入，关闭 mask 时所有流直通。无实际分词与哈希输入时只标列号。
- **DSpark**　外层用 DraftPipeline。三处 Tap → 各自沿流轴求均值 → Concat → 投影，另一路展示首 token 与噪声位。StageStrip 内部可逐个展开已有 ResidualFlow、SWA、MoE。五个位置单独显示，末端为 Markov、采样、置信度。Prefill 仅保留建缓存路径。草稿与主模型验证之间标清调用边界。未来其他 MTP 可替换阶段图，无需模拟 DSpark 的头。

## 6. 扩展和降级

编译阶段由模型适配器生成图，展示阶段按 `kind` 在本地静态表中选视图。数据文件只含 ID、参数和证据，禁止携带脚本、组件名或动态加载 URL。新增机制先用通用节点、端口和属性面板展示，只有出现独特交互时才写专用视图。新模型若只改层数、路由或共享关系，只改事实与组合。新增设备融合只加实现映射和条件测试。

Grid 只发出 `row/column`，语义组件映射为 `node + port + focus`。focus 区分 expert、query、slot、stream、stage、position。鼠标悬浮为临时态，点击或 Enter 固定，Esc 取消。每个图提供等价的摘要和可操作列表，避免几百个 Tab 停靠点。尺寸变化仅重新排版，选择和来源保持不变。

参见[技术设计](02-architecture.md)、[模型依据](03-deepseek-v41.md)和[验收计划](04-plan.md)。
