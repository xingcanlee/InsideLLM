# 03 · DeepSeek-V4.1-Flash 模型依据和实现映射

论文中的 Causal Encoder（L0 至 L19）和 Decoder（L20 至 L39）指主干内部的分段。全景按 SWA、CSA2 的压缩比例及共享关系组织，L20 计算 1:1 长程 KV 和 Top-K，并生成候选池。

## 版本和证据

本方案锁定 [DeepSeek-V4.1-Flash 配置](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214/blob/1589ebaad349c28fa53ee02584ff0b48c1728522/config.json) 与 [参考推理](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214/blob/1589ebaad349c28fa53ee02584ff0b48c1728522/inference/model.py)，不将带其他日期后缀的版本自动视为等价。vLLM 采用工作区 main 的提交，Ascend 采用本地分支与 upstream/main 的公共基线，避免把本地 EPLB 实验当成通用行为。精确 revision 和文件摘要见[来源清单](sources.json)。这些快照用于静态对照，未验证两仓组合安装或端到端推理。

| 入口 | 关注点 |
| --- | --- |
| [vLLM 注册](https://github.com/vllm-project/vllm/blob/9991f6d7a9b0428ed5cb12333b34d72ce546b07f/vllm/model_executor/models/registry.py#L378) → [平台模块](https://github.com/vllm-project/vllm/blob/9991f6d7a9b0428ed5cb12333b34d72ce546b07f/vllm/models/deepseek_v41/__init__.py) → [NVIDIA 层](https://github.com/vllm-project/vllm/blob/9991f6d7a9b0428ed5cb12333b34d72ce546b07f/vllm/models/deepseek_v41/nvidia/model.py#L592-L777) | 先确定平台分派再映射实现。类名、文件名和 checkpoint 前缀不能单独决定机制。 |
| [Ascend 注册](https://github.com/vllm-project/vllm-ascend/blob/24b8321c5c08f495538513a1e410ffbbaa7f6cf2/vllm_ascend/models/__init__.py#L100) → [层计划](https://github.com/vllm-project/vllm-ascend/blob/24b8321c5c08f495538513a1e410ffbbaa7f6cf2/vllm_ascend/models/deepseek_v41/model.py#L702-L757) → [层执行](https://github.com/vllm-project/vllm-ascend/blob/24b8321c5c08f495538513a1e410ffbbaa7f6cf2/vllm_ascend/models/deepseek_v41/model.py#L1400-L1436) | 逻辑层在这里被绑定到缓存、通信与条件融合路径。 |
| [vLLM 共享注意力](https://github.com/vllm-project/vllm/blob/9991f6d7a9b0428ed5cb12333b34d72ce546b07f/vllm/models/deepseek_v41/attention.py#L411-L456) 与 [Ascend 拓扑测试](https://github.com/vllm-project/vllm-ascend/blob/24b8321c5c08f495538513a1e410ffbbaa7f6cf2/tests/ut/models/test_deepseek_v41_layer_plan.py#L51-L71) | 主干层数、KV 与索引的生产和消费是可独立验证的事实。 |

## 1. 生成层计划

[论文图 3 和第 2.1 节](https://arxiv.org/pdf/2609.19969#page=7)将主干分为因果编码器（L0 至 L19）和解码器（L20 至 L39）。解码器以编码器输出构建全局 KV。全景展示各层的逻辑关系，未逐 Token 模拟 Prefill 对部分解码层计算的跳过。论文中的 Full、Reindex、Reuse 分别对应计算长程 KV 和 Top-K、仅重算 Top-K、同时复用长程 KV 和 Top-K。L20 还负责生成候选池。

`text_config` 给出 40 个主干层。`compress_ratios` 有 43 项，先截取前 40 项，剩余项不能扩展主干。设 i 为层号。当 ratio 非零时，分别查找截至第 i 层最近一次计算长程 KV 和 Top-K 的层，找不到或 KV 压缩比不匹配则构建失败。来源等于本层时创建生产端口，禁止自引用。

| 层 | ratio | KV / Index | 该层额外工作 |
| --- | --- | --- | --- |
| 0、1 | 0 | 无共享路径 | 仅 SWA，1 另有 Engram |
| 2、8、14 | 2 | 本层 / 本层 | 计算 2:1 压缩 KV 和 Top-K，L14 另有 Engram |
| 3–7、9–13、15–19 | 2 | 组内首层 / 组内首层 | 复用各组首层的长程 KV 和 Top-K |
| 20 | 1 | 20 / 20 | 计算 1:1 长程 KV 和 Top-K，提供候选池和索引键 |
| 21–23 | 1 | 20 / 20 | 直接使用 20 的 Top-K |
| 24、28、32、36 | 1 | 20 / 本层 | 在 L20 的候选池内重算 Top-K |
| 其余 25–39 | 1 | 20 / 本组首层 | 复用 L20 的长程 KV 和本组首层的 Top-K |

“计算 KV”会选中 L2、L8、L14 和 L20。“计算 Top-K”还会选中 L24、L28、L32 和 L36。后四层在 L20 的候选池内重算 Top-K，因此属于“复用 KV”，不属于“全复用”。L26 有两条直接的跨层读取边，其候选块来源需沿 L24 的上游追踪。L21 不做候选过滤。

```mermaid
flowchart LR
  A[L20 历史 KV] --> D[L26 稀疏注意力]
  B[L20 索引键] --> C[L24 Indexer]
  F[L20 候选块] --> C
  C -->|Top-K| D
  E[L26 本地滑动窗口] --> D
```

## 2. SWA 与 CSA2

主路径为 5120 → 1280 → 64 × 512 的 Q，单 KV 头，RoPE 宽 64，输出分 8 组，输出低秩维度 1024。索引路径 32 × 128，Top-K 上限 512。候选块最多 2048 个，每块 8 个位置。这三个数量分别代表索引预算、块数和块大小。

- 所有主干层保留 128 的本地窗口。Q 和窗口 KV 分别归一化。压缩器直接从子层 RMSNorm 输出分支，与窗口投影并行。ratio 为 1 时，各层仍可复用或重算 Top-K。
- 计算和重算 Top-K 时均使用 `weights_proj` 把 5120 维输入映射到 32 个头权重，查询来自归一化后的 Q latent。[重算 Top-K 示意图](figures/reselect.png)中候选块限制打分范围，后续复用层直接读取选择结果。
- 每个查询头的 `attn_sink` 在 Softmax 分母中增加一项。加权聚合并逆旋转后，每组 8 个头拼成 4096 维向量，`wo_a` 独立投影到 1024 维。8 组拼成 8192 维后通过 `wo_b` 输出 5120 维。两级权重合计 75,497,472 个逻辑参数，仅统计输出投影。
- [参考实现](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214/blob/1589ebaad349c28fa53ee02584ff0b48c1728522/inference/model.py#L724-L789)先用旋转前 latent 生成索引相关结果，压缩 KV 再进行 RoPE、量化和缓存写入。把窗口与历史的 KV 及位置集合拼接后执行稀疏注意力。压缩槽尚为空时历史读取为空。
- [Ascend Indexer](https://github.com/vllm-project/vllm-ascend/blob/24b8321c5c08f495538513a1e410ffbbaa7f6cf2/vllm_ascend/models/deepseek_v41/indexer.py#L156-L224) 与 [vLLM 分派示例](https://github.com/vllm-project/vllm/blob/9991f6d7a9b0428ed5cb12333b34d72ce546b07f/vllm/models/deepseek_v41/amd/rocm.py#L884-L903)用于区分计算 KV 和 Top-K、重算 Top-K 与全复用。CSA2 是本项目给这组路径的展示名，原始配置仍显示各字段。不同平台的函数名不强行统一。

## 3. Engram

[参考门控](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214/blob/1589ebaad349c28fa53ee02584ff0b48c1728522/inference/model.py#L335-L365) 与[注入顺序](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214/blob/1589ebaad349c28fa53ee02584ff0b48c1728522/inference/model.py#L1263-L1276)表明，仅 L1 和 L14 在进入层时更新多流状态。[vLLM Engram](https://github.com/vllm-project/vllm/blob/9991f6d7a9b0428ed5cb12333b34d72ce546b07f/vllm/models/deepseek_v41/common/engram.py#L374-L444)提供实现对应关系。

| 步骤 | 逻辑轴和检查点 |
| --- | --- |
| 哈希、查表 | 2、3、4-gram 各 8 头，输入 [B,S,24]，查表得 [B,S,24,256] |
| 拼接与投影 | 6144 → 25600，切分 4 × 5120 的 key 和 5120 的共享 value |
| 门控 | 每条流独立沿 D 归一化，用 `q_weight` 和 `k_weight` 逐通道加权，点积除以 D 的平方根后保留符号开方并做 sigmoid。mask 为假则 gate 归零 |
| 写回 | 每流加上 gate × value，输入输出均为 [B,S,4,5120] |

只算两张表的逻辑参数为 `(384006168 + 384016682) × 256 = 196613849600`。这既不含投影权重，也不表示每 token 激活整张表。估计存储需另外知道打包、精度、分片与驻留策略。

## 4. mHC 与 MoE

[参考 Block](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214/blob/1589ebaad349c28fa53ee02584ff0b48c1728522/inference/model.py#L949-L996)每个子层使用上一子层传来的 pre。当前输入经过展平、归一化统计、系数投影与切分，得到 4 个 pre、4 个 post 和 4 × 4 个 comb，配置给出 20 次 Sinkhorn 迭代。当前 post 取两倍 Sigmoid，和 comb 一起写回，pre 交给下一个子层。首层使用初始化系数，最后一次 pre 读出送到主头。详见[流图与公式](05-components.md)。

[参考路由](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214/blob/1589ebaad349c28fa53ee02584ff0b48c1728522/inference/model.py#L811-L833)与 [Ascend MoE](https://github.com/vllm-project/vllm-ascend/blob/24b8321c5c08f495538513a1e410ffbbaa7f6cf2/vllm_ascend/models/deepseek_v41/model.py#L252-L477)分开记录。主干 384 选 6，另有 1 个共享专家，专家中间维度 2304。路由为 sqrt(softplus)，修正偏置用于选取，按未加偏置的分数归一化后乘 1.5。SwiGLU 门分支在 SiLU 前截断上界 10，up 分支限于 [-10, 10]。图像位置可使用独立偏置，Engram 掩码可屏蔽图像位置。页面只展开文本主干，配置中的 32 层视觉编码器未展开。配置中的 BF16、FP8 动态量化、32 × 32 权重块和专家 FP4 描述不同属性，禁止一个全局字节倍数覆盖所有矩阵。

## 5. DSpark

[主干取值](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214/blob/1589ebaad349c28fa53ee02584ff0b48c1728522/inference/model.py#L1263-L1285)发生在 L37、38、39 各自**进入 Block 前**。每层分别沿四流求均值，再按最后一维拼接为 [B,S,15360]。main_proj → main_norm 还原到 5120。[vLLM](https://github.com/vllm-project/vllm/blob/9991f6d7a9b0428ed5cb12333b34d72ce546b07f/vllm/models/deepseek_v41/nvidia/dspark.py#L211-L236) 和 [Ascend](https://github.com/vllm-project/vllm-ascend/blob/24b8321c5c08f495538513a1e410ffbbaa7f6cf2/vllm_ascend/models/deepseek_v41/dspark.py#L344-L358)使用打平后的 token 维度表示辅助输入。

[草稿实现](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214/blob/1589ebaad349c28fa53ee02584ff0b48c1728522/inference/model.py#L1103-L1160)含 3 个阶段，使用 SWA 与 128 选 3 的路由。三层各自从 `x_main` 投影并写入上下文窗口 KV。Prefill 只准备缓存。[Decode](figures/dsswa.png) 时各层读取自己的上下文窗口，与本层草稿块的 KV 一同参与注意力。块输入首位为种子，其余四位为噪声位。草稿块大小为 5，Markov 秩 256，末端依次修正 logits、采样并计算置信度。置信头将线性输出送入 Sigmoid，得到接受概率估计。预测的 5 个草稿 Token 加原始种子构成长度 6 的序列。三个阶段、五个位置和最终接受数分开标注，接受数没有运行数据时未知。`mtp.*` 是存储命名空间。

## 6. Ascend 融合如何解释

**Engram Gate 按顺序判断。** 依据[源码](https://github.com/vllm-project/vllm-ascend/blob/24b8321c5c08f495538513a1e410ffbbaa7f6cf2/vllm_ascend/models/deepseek_v41/engram/layer.py#L72-L106)、[A3 能力](https://github.com/vllm-project/vllm-ascend/blob/24b8321c5c08f495538513a1e410ffbbaa7f6cf2/vllm_ascend/device/hardware_profile.py#L444)和 [A5 能力](https://github.com/vllm-project/vllm-ascend/blob/24b8321c5c08f495538513a1e410ffbbaa7f6cf2/vllm_ascend/device/hardware_profile.py#L578-L580)。

1. packed rows 且有 hbm_gate_weight 时，先走 hbm_engram_gate。
2. NPU、无旋转、支持未旋转门控时选 fused_engram_gate，A5 具备对应能力。
3. NPU、有旋转、支持旋转门控时选 fused_engram_gate_a3，A3 具备对应能力。
4. 否则走默认 engram_gate。上游条件未知时保留可能分支。仅凭设备名无法判定最终调用。

**Mega-mHC 按边界判断。** [初始化](https://github.com/vllm-project/vllm-ascend/blob/24b8321c5c08f495538513a1e410ffbbaa7f6cf2/vllm_ascend/models/deepseek_v41/model.py#L1221-L1227)要求 4 流、D 可被 1024 整除、迭代数至少 1、非 masked MC2 图，并由[设备与库检查](https://github.com/vllm-project/vllm-ascend/blob/24b8321c5c08f495538513a1e410ffbbaa7f6cf2/vllm_ascend/third_party/deepgemm.py#L61-L65)确认能力、32 或 36 个 Cube 核和可用 DeepGEMM。还需 [x、residual、norm.weight 均为 BF16](https://github.com/vllm-project/vllm-ascend/blob/24b8321c5c08f495538513a1e410ffbbaa7f6cf2/vllm_ascend/models/deepseek_v41/model.py#L1297-L1299)。

| 边界 | 基础条件之外的判断 |
| --- | --- |
| [Attention → FFN](https://github.com/vllm-project/vllm-ascend/blob/24b8321c5c08f495538513a1e410ffbbaa7f6cf2/vllm_ascend/models/deepseek_v41/model.py#L1317-L1353) | 通用 mega_mhc 与直接写专家缓冲分开。后者要求对应方法存在、无 SP/PCP、MLP TP=1、token 数大于零且返回有效结果，否则仍可执行普通 mega_mhc。 |
| [FFN → 下一层 Attention](https://github.com/vllm-project/vllm-ascend/blob/24b8321c5c08f495538513a1e410ffbbaa7f6cf2/vllm_ascend/models/deepseek_v41/model.py#L1354-L1375) | 调用者需具备状态和下一层。下一层有 Engram 时须先物化残差，0 → 1 和 13 → 14 被阻断。14 → 15 仍取决于其余条件。打包 QKV 另有检查。 |

实现页直接列出与当前步骤相邻的融合边界。结构允许时列出运行限制，Engram 阻断跨层融合时解释原因，算子图不绘制该边界的融合虚线。未标注的路径不能推断为不支持，静态结果也不能证明内核已执行。
