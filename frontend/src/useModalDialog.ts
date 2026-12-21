import { onBeforeUnmount, onMounted, useTemplateRef } from 'vue'

export function useModalDialog(onClose: () => void, canDismiss = () => true) {
  const dialog = useTemplateRef<HTMLDialogElement>('dialog')
  onMounted(() => dialog.value?.showModal())
  onBeforeUnmount(() => {
    if (dialog.value?.open) dialog.value.close()
  })

  function close() {
    if (!dialog.value?.open) return
    dialog.value.close()
    onClose()
  }

  function dismissOnCancel(event: Event) {
    event.preventDefault()
    if (canDismiss()) close()
  }

  function dismissBackdrop(event: MouseEvent) {
    const element = dialog.value
    if (!element || event.target !== element || !canDismiss()) return
    const { left, right, top, bottom } = element.getBoundingClientRect()
    if (
      event.clientX < left ||
      event.clientX >= right ||
      event.clientY < top ||
      event.clientY >= bottom
    ) {
      close()
    }
  }

  return { close, dismissBackdrop, dismissOnCancel }
}
