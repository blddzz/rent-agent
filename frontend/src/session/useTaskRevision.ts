import { ref } from 'vue'

export function useTaskRevision() {
  const actionId = ref<string | null>(null)
  const draft = ref('')
  function open(id: string) {
    if (actionId.value !== id) draft.value = ''
    actionId.value = id
  }
  function cancel() {
    actionId.value = null
    draft.value = ''
  }
  async function submit(
    revise: (id: string, text: string) => Promise<unknown>,
  ) {
    const id = actionId.value
    if (id && (await revise(id, draft.value)) && actionId.value === id) cancel()
  }
  return { actionId, draft, open, cancel, submit }
}
