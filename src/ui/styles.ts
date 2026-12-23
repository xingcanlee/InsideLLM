import { clsx, type ClassValue } from "clsx"
import { twMerge } from "tailwind-merge"

export function cn(...classes: ClassValue[]) {
  return twMerge(clsx(classes))
}

export const wrap =
  "mx-auto w-[calc(100%-48px)] max-w-[1380px] max-xl:w-[calc(100%-28px)] max-sm:w-[calc(100%-20px)]"
export const panel =
  "min-w-0 rounded-xl border border-line bg-paper shadow-[0_1px_2px_#19294407,0_3px_10px_#19294403]"
export const dialogStyle =
  "m-auto overscroll-contain overflow-hidden bg-white text-ink p-0 rounded-xl backdrop:bg-[#12244466] backdrop:backdrop-blur-[3px]"
export const dialogHeader =
  "flex items-center gap-3.5 h-[54px] px-4 border-b border-line [&>b]:text-base max-sm:px-2 max-sm:[&>b]:text-sm"
export const button =
  "inline-flex items-center justify-center gap-1 rounded-md border border-line bg-white px-2.5 py-1.5 text-xs font-[550] text-body hover:bg-slate-50 hover:border-slate-300"
export const iconButton =
  "inline-flex shrink-0 items-center justify-center rounded-md size-8 text-soft enabled:hover:bg-blue-50 enabled:hover:text-primary"
export const toggle = cn(
  button,
  "border-pale text-accent hover:border-mark hover:bg-wash aria-pressed:border-mark aria-pressed:bg-wash",
)
export const trigger =
  "flex h-[34px] w-full items-center justify-between gap-3 px-2.5 rounded-lg border border-line bg-white font-[550] tracking-tight text-body shadow-xs hover:border-slate-300 hover:bg-slate-50 data-expanded:border-blue-400 data-expanded:ring-3 data-expanded:ring-blue-100 focus-visible:ring-3 focus-visible:ring-blue-100 [&>svg]:shrink-0 [&>svg]:rotate-90 [&>svg]:text-soft [&>svg]:transition-transform data-expanded:[&>svg]:rotate-270 data-expanded:[&>svg]:text-primary"
export const paragraph = "mt-1 mb-3 text-pretty leading-[1.75] text-body"
