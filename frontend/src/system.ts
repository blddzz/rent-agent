export interface SystemStatus {
  db_backend: 'sqlite' | 'mysql'
  cache_backend: 'memory' | 'redis'
  agent_mode: 'demo' | 'model'
  map_provider: 'demo' | 'amap'
  listing_providers: string[]
}

function isSystemStatus(value: unknown): value is SystemStatus {
  if (typeof value !== 'object' || value === null || Array.isArray(value)) {
    return false
  }
  const record = value as Record<string, unknown>
  return (
    (record.db_backend === 'sqlite' || record.db_backend === 'mysql') &&
    (record.cache_backend === 'memory' || record.cache_backend === 'redis') &&
    (record.agent_mode === 'demo' || record.agent_mode === 'model') &&
    (record.map_provider === 'demo' || record.map_provider === 'amap') &&
    Array.isArray(record.listing_providers) &&
    record.listing_providers.every((item) => typeof item === 'string')
  )
}

export async function fetchSystemStatus(): Promise<SystemStatus | null> {
  try {
    const response = await fetch('/api/system/status', { cache: 'no-store' })
    if (!response.ok) return null
    const data: unknown = await response.json()
    return isSystemStatus(data) ? data : null
  } catch {
    return null
  }
}
