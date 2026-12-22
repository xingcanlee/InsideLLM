export const range = (n: number) => Array.from({length:n}, (_,i)=>i)
export const tracks = range(4)
export const labels = {
  engram: ["Engram", "条件记忆", "MEMORY"],
  mhc: ["mHC", "多流残差", "RESIDUAL"],
  csa: ["CSA2", "压缩稀疏注意力", "ATTENTION"],
  moe: ["MoE", "混合专家", "FEED-FORWARD"]
}
export type Part = keyof typeof labels
export const steps = [
  ["engram", "Engram", "N-gram 查表与注入", "四条残差流分别计算门值，共用一份记忆向量。被掩码屏蔽的位置保持原样。", "335-L365"],
  ["mhc", "mHC · 读出", "L13 FFN → CSA2", "用上一层 FFN 生成的 pre 合并四条流，经过 RMSNorm 送入注意力。", "977-L990"],
  ["csa", "CSA2", "SWA + Top-K", "本层生成压缩 KV 和索引。每个 query 同时读取本地窗口和选中的历史槽，下一组层直接复用结果。", "724-L789"],
  ["mhc", "mHC · 写回", "Attention → 残差", "把注意力结果按 post 分配到四条流，再与 comb 混合后的残差相加。", "949-L996"],
  ["mhc", "mHC · 读出", "CSA2 → MoE", "用注意力子层生成的 pre 合并更新后的四条流，经过 RMSNorm 送入专家网络。", "987-L996"],
  ["moe", "MoE", "6 routed + 1 shared", "修正偏置参与选取六个专家。用原始分数归一化后加权，最后加上共享专家的输出。", "811-L905"],
  ["mhc", "mHC · 写回", "FFN → 残差", "用 FFN 的 post 和 comb 写回四条流。此处生成的 pre 将用于 Layer 15 的注意力读出。", "949-L996"]
] as const

export const source = "https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash/blob/314113f8a7dadb388215396ba5fbee2c610a04d6/inference/model.py#L"
export const ascend = "https://github.com/vllm-project/vllm-ascend/blob/24b8321c5c08f495538513a1e410ffbbaa7f6cf2/vllm_ascend/models/deepseek_v41/"
export const tensors = {
  engram: [["hash_ids","24"],["lookup","24 × 256"],["wkv","6144 → 25600"],["key","4 × 5120"],["value","5120"],["gate","4"],["output","4 × 5120"]],
  mhc: [["residual","4 × 5120"],["mix projection","20480 → 24"],["pre","4"],["post","4"],["comb","4 × 4"],["block input","5120"],["output","4 × 5120"]],
  csa: [["q_a","5120 → 1280"],["q_b","1280 → 64 × 512"],["kv","1 × 512"],["RoPE","64"],["index_q","32 × 128"],["index_topk","≤ 512"],["output","5120"]],
  moe: [["router","5120 → 384"],["indices","6"],["weights","6"],["gate_proj","5120 → 2304"],["up_proj","5120 → 2304"],["down_proj","2304 → 5120"],["output","5120"]]
}
export const demoExperts = [
  [8,77,150,223,250,365], [32,53,120,166,228,314],
  [21,86,101,211,293,357], [5,62,135,187,267,338]
]
export const roles = (n:number) => n === 0 ? "Engram" : n < 4 ? "Attention" : "FFN"
export const pressed = (b:boolean) => b ? "true" : "false"
export const pos = (sample:number) => 4092 + sample
