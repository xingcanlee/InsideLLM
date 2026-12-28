import { createEffect } from "solid-js"

// A lazy view's effects can run while the previous route is still in the DOM.
// Native showModal requires a connected node, even when the ref is available.
export function useModal(ref: () => HTMLDialogElement, onOpen?: (dialog: HTMLDialogElement) => void) {
  createEffect(
    () => true,
    () => {
      const dialog = ref()
      let observer: MutationObserver | undefined
      function open() {
        if (!dialog.isConnected) return
        observer?.disconnect()
        dialog.showModal()
        onOpen?.(dialog)
      }
      if (dialog.isConnected) open()
      else {
        observer = new MutationObserver(open)
        observer.observe(document, { childList: true, subtree: true })
      }
      return () => {
        observer?.disconnect()
        if (dialog.open) dialog.close()
      }
    },
  )
}
