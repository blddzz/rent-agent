import { requestJson } from '../../http'
import type { Listing, ListingCorrection, ListingInput } from '../../listings'
import type { CandidatePage } from './types'

function route(workspace: string) {
  return `/api/workspaces/${encodeURIComponent(workspace)}/candidates`
}

function post<T>(url: string, body: unknown, signal?: AbortSignal) {
  return requestJson<T>(url, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(body),
    signal,
  })
}

export function readCandidates(ws: string, page: number, signal: AbortSignal) {
  return requestJson<CandidatePage>(`${route(ws)}?page=${page}&page_size=50`, {
    cache: 'no-store',
    signal,
  })
}

export function refreshCandidates(
  ws: string,
  force: boolean,
  signal: AbortSignal,
) {
  return post<CandidatePage>(`${route(ws)}/refresh`, { force }, signal)
}

export function compareCandidates(
  ws: string,
  page: number,
  signal: AbortSignal,
) {
  return post<CandidatePage>(
    `${route(ws)}/compare`,
    { page, page_size: 50, refresh: false },
    signal,
  )
}

export function confirmCandidate(
  ws: string,
  id: string,
  data: ListingCorrection,
) {
  return post<Listing>(`${route(ws)}/${encodeURIComponent(id)}/confirm`, data)
}

export function createCandidate(ws: string, data: ListingInput) {
  return post<Listing>(route(ws), data)
}

export function removeCandidate(ws: string, id: string) {
  return requestJson<{ deleted: boolean }>(
    `${route(ws)}/${encodeURIComponent(id)}`,
    { method: 'DELETE' },
  )
}
