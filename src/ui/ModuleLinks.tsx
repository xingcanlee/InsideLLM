import { href, tabs, type Route } from "../domain/navigation"
import { cn } from "./styles"

export function ModuleLinks(p: { route: Route; label: string; class?: string }) {
  return (
    <div class={cn("flex flex-wrap gap-x-3 text-caption text-primary [&_a:hover]:underline", p.class)}>
      {tabs.map((tabName, tab) => (
        <a href={href({ ...p.route, tab })} aria-label={p.label + " " + tabName}>
          {tabName} ↗
        </a>
      ))}
    </div>
  )
}
