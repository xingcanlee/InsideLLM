# 框架源码维护

[框架基线](sources.json)锁定提交、源码文件 SHA-256 和 Ascend 上游验证过的 vLLM 提交。[符号索引](source-symbols.json)记录相对文件、Python 限定名、可选分支、定位结果和符号摘要。普通构建只读取这两个本地文件。`pnpm generate` 校验版本、文件归属和范围，把精简的源码位置生成到 `src/generated`。组件按稳定键引用，禁止手改生成物。

[维护工具](../scripts/framework_sources.py)使用 Python 3.12 以上版本的标准库。首次核验需要访问 GitHub，缓存位于 `.cache/frameworks`。工具解析 AST，不导入框架，也不依赖 NPU、模型权重或 Python 推理环境。`pnpm check:sources` 仍用于模型配置。

## 模块源码的证据范围

每处模型链接说明它在当前步骤中的作用。**前向计算**可以是直接执行运算，也可以是组织运算并调用对应算子。**条件路径**仅在特定后端、设备、批次或并行配置下适用。**局部计算**只覆盖部分节点。**构造与绑定**、**调用与分派**和**层间交接**分别记录对象选择、运行分支和状态传递。三者单独出现时，都不足以证明已定位计算代码。

- 优先定位执行方法。子类只定义构造或继承时，链接实际执行的父类方法，并把子类留作绑定依据。调用方与被调用方可以使用不同的符号名。
- 在算子图打开实现时，优先展示已核对的节点分支。没有独立分支时保留模块入口。跨层复用时，Attention 原理的源码与算子图跳转使用同一来源层。
- 复核时按框架、模型、物理层和逻辑步骤去重。默认入口按页面首条非通用源码的作用分类。构造、分派和交接不能并入前向计算数，也不能从静态路径推导硬件运行结果。

## 如何判定通用算子关联

实现页将 vLLM Ascend 的通用算子折叠显示，单独统计。一个模块可以同时有专用适配器和通用算子参考，统计模块时优先计入专用路径。同一次融合调用也可能产生残差和与归一化结果两个逻辑步骤。模块数不能用来推算独立内核数或整模支持率。

- 新增模型时，先从模型构造和解码层调用核对实际算子，再核对 Ascend 的注册、分派条件和返回值。仅凭维度整除、同名类或相似的路由配置，不能加入通用路径。
- 残差写回要检查下一层及模型末尾。HY‑3 最后一层单独执行加法。Kimi K2.6 的 MLA 则需要同时核对语言模型构造、普通 MLA 后端及实现类选择。
- 更新锁定提交时，结合 `tests/ascend-sparse.test.ts` 的反例检查算子边界。符号摘要能发现函数变化，不能证明调用条件依旧成立。通用参考不代表已在对应设备、精度和并行方式上跑通。

## 检查与更新

```sh
pnpm sources:check
pnpm sources:diff
pnpm sources:update ascend --dry-run
python3 -m unittest discover -s tests -p test_framework_sources.py
```

`check` 比对锁定文件、符号内容和行号。`diff` 和 `--dry-run` 只写下载缓存。可以指定 `vllm`、`ascend`、`sglang` 中的一个。前两者默认比较各自的 main。SGLang 当前追踪 [PR #60922](https://github.com/sgl-project/sglang/pull/60922) 的 head，以保留 GLM-5.4 循环路径，其他 SGLang 模型引用同一快照中的常规入口。切换到主线前需复核循环实现和页面的 PR 标识。

将输出中的完整提交赋给 `REV`。复核后在工作分支执行以下步骤。

```sh
pnpm sources:diff ascend --revision "$REV" --patch
pnpm sources:update ascend --revision "$REV" --reviewed
pnpm sources:check
pnpm check
pnpm build
pnpm test:e2e
```

- `moved` 表示定义内容未变，可自动修正行号。`changed` 表示定义内容变化，应审核调用关系、配置条件、页面说明和测试。应用实际内容或依赖变化必须显式指定 `--reviewed`。
- `unresolved` 表示符号缺失、重名、片段不唯一、下载失败或校验失败。工具拒绝写入，`--reviewed` 也不会跳过。文档中的固定链接只有在原片段唯一匹配时才自动迁移。
- Ascend 的 `.github/vllm-main-verified.commit` 与本地 vLLM 不一致时，工具提示版本组合未经验证。站内三份源码可独立参考，无法据此断言联合部署可用。
- [定时检查](../.github/workflows/framework-sources.yml)每周一及手动运行时只读比较上游。修改锁文件或维护工具的 PR 会执行单测与固定版本校验。该工作流不更新分支、不发布站点。

## 新增或重新定位符号

在 `.local/remap.json` 中使用稳定键指定替代定义。每个框架的文件名分别相对 `vllm/`、`vllm_ascend/`、`python/sglang/srt/`。下面的示例定位 Ascend 的 V4 索引器。

```json
{
  "DeepseekV4Indexer.forward": {
    "file": "models/deepseek_v4/indexer.py",
    "symbol": "DeepseekV4Indexer.forward"
  }
}
```

`symbol` 支持 `类名.方法名` 或 `起始符号..终止符号`。默认取完整定义。精确定位分支时，可加 `focus` 数组，两个元素分别为起止行相对定义首行的零起始偏移，包含装饰器和末行。文档冲突的键使用 `doc:` 加旧仓库相对路径及行号，替代定义的文件名也从仓库根目录起算。

```sh
pnpm sources:diff ascend --revision "$REV" --remap .local/remap.json
pnpm sources:update ascend --revision "$REV" --remap .local/remap.json --reviewed
```

新增键后在[模块映射](../src/domain/mechanisms/sources.ts)或对应的后端文件中引用，并补充适用与不适用的测试。全文件和符号摘要由工具计算。核对 Git 差异与页面跳转后再提交。
