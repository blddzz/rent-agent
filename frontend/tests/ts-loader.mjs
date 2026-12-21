import { existsSync } from 'node:fs'
import { registerHooks } from 'node:module'
import { fileURLToPath } from 'node:url'

registerHooks({
  resolve(specifier, context, nextResolve) {
    try {
      return nextResolve(specifier, context)
    } catch (error) {
      if (
        (specifier.startsWith('./') || specifier.startsWith('../')) &&
        context.parentURL?.startsWith('file:')
      ) {
        const candidates = [`${specifier}.ts`, `${specifier}/index.ts`]
        for (const candidate of candidates) {
          const url = new URL(candidate, context.parentURL)
          if (existsSync(fileURLToPath(url))) {
            return nextResolve(url.href, context)
          }
        }
      }
      throw error
    }
  },
})
