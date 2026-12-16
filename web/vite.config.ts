import { defineConfig } from 'vite'
import react from '@vitejs/plugin-react'

// 静态资源输出到 dist/，由 Python 后端托管或独立部署
export default defineConfig({
  base: './',
  plugins: [react()],
  build: {
    outDir: 'dist',
    chunkSizeWarningLimit: 1500,
  },
  server: {
    port: 5173,
    proxy: {
      '/api': 'http://127.0.0.1:8787',
      '/healthz': 'http://127.0.0.1:8787',
    },
  },
})
