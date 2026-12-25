import assert from 'node:assert/strict'
import { basename } from 'node:path'
import { test } from 'node:test'
import config from '../vite.config'

test('build includes the default page, legacy V1 and the V2 bookmark', () => {
  const input = config.build?.rolldownOptions?.input
  assert.ok(Array.isArray(input))
  assert.deepEqual(input.map((path) => basename(path)).sort(), [
    'index.html',
    'v1.html',
    'v2.html',
  ])
})

test('model settings keep the browser host on any local Vite port', () => {
  const proxy = config.server?.proxy?.['/api']
  assert.ok(proxy && typeof proxy === 'object')
  assert.equal(proxy.changeOrigin, false)
})
