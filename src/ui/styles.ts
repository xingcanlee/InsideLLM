import { clsx, type ClassValue } from "clsx"
import { extendTailwindMerge } from "tailwind-merge"

const twMerge = extendTailwindMerge({
  extend: {
    classGroups: {
      "font-size": ["text-caption", "text-ui", "text-prose", "text-subhead", "text-heading", "text-display"],
    },
  },
})

export function cn(...classes: ClassValue[]) {
  return twMerge(clsx(classes))
}

export const wrap =
  "mx-auto w-[calc(100%-48px)] max-w-[1380px] max-xl:w-[calc(100%-28px)] max-sm:w-[calc(100%-20px)]"

export const panel = "min-w-0 rounded-lg border border-line bg-paper"

export const dialogStyle =
  "m-auto overscroll-contain overflow-hidden rounded-xl border border-line bg-paper text-ink p-0 shadow-[0_20px_50px_-16px_rgb(0_0_0/0.28),0_4px_16px_rgb(0_0_0/0.08)]"

export const dialogHeader =
  "flex items-center gap-3 min-h-[54px] px-5 py-2.5 border-b border-line bg-paper [&>b]:text-base [&>b]:font-semibold max-sm:px-3 max-sm:[&>b]:text-sm"

export const button =
  "inline-flex items-center justify-center gap-1.5 rounded-md border border-line bg-paper px-3 py-1.5 text-caption font-medium text-body hover:bg-surface-hover hover:border-line-strong hover:text-ink"

export const primaryButton =
  "inline-flex items-center justify-center gap-1.5 rounded-md border border-cta-bg bg-cta-bg px-3 py-1.5 text-caption font-medium text-cta-fg hover:bg-cta-hover hover:border-cta-hover"

export const subtleButton =
  "inline-flex items-center justify-center gap-1.5 rounded-md border border-transparent bg-surface-subtle px-2.5 py-1.5 text-caption font-medium text-body hover:bg-surface-hover hover:text-ink"

export const iconButton =
  "inline-flex shrink-0 items-center justify-center rounded-md size-8 text-soft enabled:hover:bg-surface-hover enabled:hover:text-ink"

export const toggle = cn(
  button,
  "border-line text-body hover:border-line-strong hover:bg-surface-hover hover:text-ink aria-pressed:border-primary-border aria-pressed:bg-primary-soft aria-pressed:font-semibold aria-pressed:text-primary",
)

export const trigger =
  "flex min-h-[34px] w-full items-center justify-between gap-2.5 px-3 py-1 rounded-md border border-line bg-paper text-ui font-medium text-ink hover:border-line-strong hover:bg-surface-subtle data-expanded:border-primary/60 data-expanded:ring-2 data-expanded:ring-primary/15 focus-visible:ring-2 focus-visible:ring-primary/15 [&>svg]:shrink-0 [&>svg]:rotate-90 [&>svg]:text-soft [&>svg]:transition-transform data-expanded:[&>svg]:rotate-270 data-expanded:[&>svg]:text-ink"

export const segmented =
  "inline-flex shrink-0 items-center rounded-lg border border-line bg-surface-subtle p-0.5"

export const segmentedItem =
  "rounded-[6px] px-2.5 py-1 text-caption font-medium text-soft hover:text-ink aria-pressed:bg-paper aria-pressed:font-semibold aria-pressed:text-ink aria-pressed:ring-1 aria-pressed:ring-line"

export const inputStyle =
  "rounded-md border border-line bg-paper px-3 py-1.5 text-ui text-ink placeholder:text-soft focus:border-primary focus:ring-2 focus:ring-primary/15 focus:outline-none"

export const badge =
  "inline-flex items-center gap-1 rounded-[4px] border border-line bg-surface-subtle px-1.5 py-0.5 text-caption font-medium text-body"

export const paragraph = "mt-1 mb-3 text-prose text-pretty text-body"
