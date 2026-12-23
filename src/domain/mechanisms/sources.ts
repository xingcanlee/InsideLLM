import type { StepId } from "../steps.ts"
import type { Phase } from "../model.ts"

// Relative to the pinned deepseek_v41 package in each backend.
const mhc: readonly [string, string] = ["nvidia/model.py#L698-L777", "model.py#L1273-L1355"]
const locations: Record<StepId | "context" | "draft", readonly [string, string]> = {
  taps: ["nvidia/dspark.py#L231-L236", "dspark.py#L347-L352"],
  context: ["nvidia/dspark.py#L239-L269", "dspark.py#L390-L422"],
  draft: ["nvidia/dspark.py#L272-L330", "dspark.py#L314-L342"],
  head: ["nvidia/dspark.py#L537-L565", "dspark.py#L552-L560"],
  ffn: ["nvidia/model.py#L147-L224", "model.py#L252-L369"],
  read: mhc,
  mix: mhc,
  write: mhc,
  inject: mhc,
  memory: ["common/engram.py#L1893-L1969", "engram/common.py#L122-L156"],
  attn: ["attention.py#L464-L505", "model.py#L528-L583"],
}
export function sourcePath(id: StepId, draft: boolean, phase: Phase, backend: "vllm" | "ascend") {
  const key = draft && id === "attn" ? (phase === "prefill" ? "context" : "draft") : id
  return locations[key][backend === "vllm" ? 0 : 1]
}
