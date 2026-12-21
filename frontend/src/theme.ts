import { computed, ref } from 'vue'

export type ThemeMode = 'light' | 'dark' | 'system'

const STORAGE_KEY = 'rent-agent-theme'
const VALID_MODES: readonly ThemeMode[] = ['light', 'dark', 'system']

function readStoredTheme(): ThemeMode {
  try {
    const saved = localStorage.getItem(STORAGE_KEY)
    if (saved && (VALID_MODES as readonly string[]).includes(saved)) {
      return saved as ThemeMode
    }
  } catch {
    // Storage may be unavailable in privacy modes.
  }
  return 'system'
}

const mediaQuery =
  typeof window !== 'undefined' && typeof window.matchMedia === 'function'
    ? window.matchMedia('(prefers-color-scheme: dark)')
    : null

const systemDark = ref(mediaQuery?.matches ?? false)
const theme = ref<ThemeMode>(readStoredTheme())

const resolvedTheme = computed<'light' | 'dark'>(() => {
  if (theme.value === 'dark') return 'dark'
  if (theme.value === 'light') return 'light'
  return systemDark.value ? 'dark' : 'light'
})

const themeLabel = computed(() => {
  if (theme.value === 'light') return '浅色'
  if (theme.value === 'dark') return '深色'
  return '跟随系统'
})

const nextThemeLabel = computed(() => {
  if (theme.value === 'light') return '深色'
  if (theme.value === 'dark') return '跟随系统'
  return '浅色'
})

function applyThemeToDocument() {
  if (typeof document === 'undefined') return
  document.documentElement.dataset.theme = theme.value
  const meta = document.querySelector<HTMLMetaElement>(
    'meta[name="theme-color"]',
  )
  if (meta) {
    meta.setAttribute(
      'content',
      resolvedTheme.value === 'dark' ? '#09090b' : '#ffffff',
    )
  }
}

function setTheme(mode: ThemeMode) {
  theme.value = mode
  try {
    localStorage.setItem(STORAGE_KEY, mode)
  } catch {
    // Keep in-memory preference if storage is blocked.
  }
  applyThemeToDocument()
}

function cycleTheme() {
  const next: ThemeMode =
    theme.value === 'light'
      ? 'dark'
      : theme.value === 'dark'
        ? 'system'
        : 'light'
  setTheme(next)
}

mediaQuery?.addEventListener('change', (event) => {
  systemDark.value = event.matches
  applyThemeToDocument()
})

applyThemeToDocument()

export function useTheme() {
  return {
    theme,
    resolvedTheme,
    themeLabel,
    nextThemeLabel,
    setTheme,
    cycleTheme,
  }
}
