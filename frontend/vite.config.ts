import vue from '@vitejs/plugin-vue'
import { resolve } from 'node:path'
import { defineConfig } from 'vite'

const apiTarget = process.env.VITE_API_TARGET || 'http://127.0.0.1:8081'

export default defineConfig({
  plugins: [vue()],
  build: {
    rolldownOptions: {
      input: ['index.html', 'v1.html', 'v2.html'].map((page) =>
        resolve(import.meta.dirname, page),
      ),
    },
  },
  server: {
    host: '127.0.0.1',
    port: 5173,
    strictPort: true,
    // Keep Host aligned with Origin and Referer for local model settings.
    proxy: { '/api': { target: apiTarget, changeOrigin: false } },
  },
})
