import { requestJson } from './http'

export interface ViewingSlot {
  starts_at: string
  ends_at: string
  travel_buffer_minutes: number
}

export interface Appointment {
  id: string
  listing_id: string
  slot: ViewingSlot
  status: 'confirmed' | 'cancelled'
  revision: number
}

export type DraftRequest =
  | { operation: 'create'; listing_id: string; slot: ViewingSlot }
  | { operation: 'reschedule'; appointment_id: string; slot: ViewingSlot }
  | { operation: 'cancel'; appointment_id: string }

export interface ViewingDraft {
  id: string
  operation: DraftRequest['operation']
  listing_id: string
  appointment_id: string | null
  appointment_revision: number | null
  slot: ViewingSlot
  status: 'pending' | 'applied' | 'discarded'
  result_appointment_id: string | null
}

interface AvailabilityInput {
  status: 'available' | 'off_market'
  source_note: string
}

export interface ViewingCandidate {
  id: string
  title: string
  city: string
  availability: (AvailabilityInput & { reported_at: string }) | null
}

export interface ViewingSchedule {
  candidates: ViewingCandidate[]
  appointments: Appointment[]
  drafts: ViewingDraft[]
}

const route = '/api/viewings'

export function fetchSchedule(workspaceId?: string) {
  const query = workspaceId
    ? `?${new URLSearchParams({ workspace_id: workspaceId })}`
    : ''
  return requestJson<ViewingSchedule>(`${route}${query}`)
}

export function createDraft(data: DraftRequest, workspaceId?: string) {
  const query = workspaceId
    ? `?${new URLSearchParams({ workspace_id: workspaceId })}`
    : ''
  return requestJson<ViewingDraft>(`${route}/drafts${query}`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(data),
  })
}

export function confirmDraft(id: string, workspaceId?: string) {
  const query = workspaceId
    ? `?${new URLSearchParams({ workspace_id: workspaceId })}`
    : ''
  return requestJson<ViewingDraft>(
    `${route}/drafts/${encodeURIComponent(id)}/confirm${query}`,
    { method: 'POST' },
  )
}

export function discardDraft(id: string, workspaceId?: string) {
  const query = workspaceId
    ? `?${new URLSearchParams({ workspace_id: workspaceId })}`
    : ''
  return requestJson<ViewingDraft>(
    `${route}/drafts/${encodeURIComponent(id)}${query}`,
    { method: 'DELETE' },
  )
}

export function updateAvailability(
  id: string,
  data: AvailabilityInput,
  workspaceId?: string,
) {
  const query = workspaceId
    ? `?${new URLSearchParams({ workspace_id: workspaceId })}`
    : ''
  return requestJson(
    `${route}/listings/${encodeURIComponent(id)}/availability${query}`,
    {
      method: 'PUT',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(data),
    },
  )
}

const beijingTime = new Intl.DateTimeFormat('zh-CN', {
  timeZone: 'Asia/Shanghai',
  year: 'numeric',
  month: '2-digit',
  day: '2-digit',
  hour: '2-digit',
  minute: '2-digit',
  hourCycle: 'h23',
})

export function beijingInput(iso: string) {
  const { year, month, day, hour, minute } = Object.fromEntries(
    beijingTime
      .formatToParts(new Date(iso))
      .map(({ type, value }) => [type, value]),
  )
  return `${year}-${month}-${day}T${hour}:${minute}`
}

export function showSlot(slot: ViewingSlot) {
  return `${beijingTime.format(new Date(slot.starts_at))} 至 ${beijingTime.format(new Date(slot.ends_at))}`
}
