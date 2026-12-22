# 02 · 技术设计

## 决策与依据

| 研究对象 | 复用思路 | 本项目的独立实现 |
| --- | --- | --- |
| [llm.arch · 识别](https://github.com/nthuat/llm.arch/blob/862b36240ae70bfd2f7b56d1482ad5d943ca70d9/docs/arch.js)与[机制小图](https://github.com/nthuat/llm.arch/blob/862b36240ae70bfd2f7b56d1482ad5d943ca70d9/docs/mechanisms.js) | 浏览器中解释结构，让人从一层直接点到一个权重 | 模型适配器显式声明机制、位置与张量来源。仅按命名猜测容易把 Engram 漏掉，也不能从全局 fp8 推断每个专家权重的逻辑形状。 |
| [HuggingArch · 加载](https://github.com/shenh10/HuggingArch/blob/66e78066292e3baf9cd4b1626f1602a8848f772b/backend/arch/loader.py)与[计算图](https://github.com/shenh10/HuggingArch/blob/66e78066292e3baf9cd4b1626f1602a8848f772b/backend/rendering/_compute_graph.py) | 显式表达嵌套计算、张量维度与设备实现 | 用 TypeScript 生成有端口的分层图。构建时解引用和校验，同名局部算子独立。设备相关重排、转换和融合放在覆盖层。 |
| [vLLM 与 Ascend](03-deepseek-v41.md) | 实际模块边界、缓存生产者、执行路径选择 | 固定提交，提取可验证的输入条件、逻辑节点映射及源码位置。分派与运行时命中分开记录。 |

比较只用于确定需求。项目不读取上述两款可视化工具的任何文件或接口，也不依赖 vLLM 安装。模型源码只作事实核对和链接，不在构建时下载执行。发布前核对开源声明、模型资料使用范围和第三方库许可证。

## 技术边界

| 技术 | 选择与边界 |
| --- | --- |
| [Solid 2](https://docs.solidjs.com/getting-started/manual-setup/) + Vite + TypeScript | 细粒度更新，`@solidjs/web` 提供 render 和 JSX 类型，`@solidjs/vite-plugin` 编译。无 SSR 和全栈路由需求。 |
| [Tailwind CSS 4](https://tailwindcss.com/docs/installation/using-vite) + [Kobalte](https://kobalte.dev/docs/core/overview/introduction/) | Tailwind 负责布局和样式，原生控件优先。复杂弹窗、标签页、浮层再按需引入 Kobalte。[Base UI](https://base-ui.com/react/overview/quick-start) 面向 React，首版不引入第二套运行时。 |
| [ELK.js](https://github.com/kieler/elkjs) + [D3 Zoom](https://d3js.org/d3-zoom) | ELK layered 给多端口 DAG 排版，Worker 延迟加载，D3 处理视口变换。Solid 持有 SVG 节点。固定构图的小图直接计算坐标。 |
| Node + Zod | 复核配置、编译模型、校验静态文件。首版数据量由结构和机制数决定，没有通用 Python 后端、WASM 解析器或数据库依赖。 |

## 从模型事实到页面

```mermaid
flowchart LR
  A[固定配置与源码记录] --> B[模型适配器]
  B --> C[层计划和逻辑图]
  C --> D[形状与依赖校验]
  C --> E[实现映射与条件规则]
  D --> F[分片 JSON]
  E --> F
  F --> G[Solid 结构卡片]
  F --> H[局部算子图]
  F --> I[条件与出处面板]
```

预生成的是 **层实例、张量流向、跨层引用和证据索引**，不包含推理结果、真实注意力矩阵或屏幕坐标。构建时生成一次，访问者切换层时不再解析模型源码。宽度、缩放、临时选取与条件求值留给客户端。

### 计划目录

```text
models/deepseek-v41-flash/   facts.ts、plan.ts、build.ts、evidence.ts
src/graph/                   节点端口、形状表达式、通用校验
src/implementations/         vllm、ascend 的映射、派发规则与证据
src/ui/                      原生控件与 Kobalte 封装
src/visuals/                 图元、机制视图、选择与图例
src/explorer/                哈希路由、加载、检查器、布局 Worker
scripts/                     事实更新、编译与站点检查
public/generated/            构建生成，忽略提交
tests/                       模型断言、反例、交互与视觉回归
```

当前 `prototype/` 验证 Layer 14 的整层交互和 mHC 的独立视图。进入主应用时保留测试用例和可用图元，将固定输入移到模型适配器。

### 数据契约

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
- 条件支持 all、any、not 和有类型比较。`false` 优先阻断 all，`true` 优先满足 any，信息不足返回 unknown。按程序顺序评估互斥分支，优先分支未知时不得直接选后续分支。分开显示 eligible、blocked、unknown、unmapped，每项列出条件值和来源。
- 逻辑参数按唯一 weight ID 去重。每 token 参与参数、权重占用字节、KV 状态分别计算。打包矩阵保留区间映射。仅具备配置时先展示逻辑维度，不能精确确定的分片、scale、padding 保留未知。

### 数据加载与更新

初次加载只取目录和层表。按 `import.meta.env.BASE_URL` 解析资源，相对路径不越过站点根。按版本和实例缓存图，取消过时请求，Worker 结果必须匹配当前请求编号。布局失败保留端口列表。切换视图不重新执行模型生成。详情见[组合规范](05-components.md)。

更新分三类。已有模型新 revision 先核对 config 和推理代码差异，修改白名单事实及出处后重跑快照。新变体复用已有模板并补层断言。新机制补显式生成函数、来源与反例，通用图可先显示。新增设备只扩展实现规则。禁止仅靠配置键或模型名称自动声称完整支持。

版本以[来源清单](sources.json)为准。依赖安装后构建可断网。上游同步和线上链接检查属于维护任务，独立于站点构建。
