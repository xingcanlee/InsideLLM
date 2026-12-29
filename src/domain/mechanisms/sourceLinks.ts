export const sourceRoles = {
  compute: "前向计算",
  partial: "局部计算",
  dispatch: "调用与分发",
  setup: "构造与绑定",
  conditional: "条件路径",
  boundary: "层间交接",
} as const
export type Role = keyof typeof sourceRoles

export type Implementation = {
  role?: Role
  backend: "vLLM" | "Ascend" | "SGLang"
  kind: "code" | "article"
  title: string
  path: string
  note?: string
  pr?: boolean
  scope?: "common"
}

// Source paths are relative to the framework root in the revisions pinned in docs/sources.json.
// A source describes a possible implementation, not the user's runtime configuration.
export function vllm(role: Role, path: string, title: string, note?: string): Implementation {
  return { role, backend: "vLLM", kind: "code", path, title, note }
}
export function ascend(role: Role, path: string, title: string, note?: string): Implementation {
  return { role, backend: "Ascend", kind: "code", path, title, note }
}
