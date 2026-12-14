import react from '@vitejs/plugin-react'
import { defineConfig } from 'vite'

// In development, /api goes to the Compose stack's web container (which proxies to FastAPI),
// or to GANNET_API (e.g. the live server) to try UI changes against real data.
export default defineConfig({
  plugins: [react()],
  server: {
    proxy: { '/api': { target: process.env.GANNET_API ?? 'http://localhost:8080', changeOrigin: true } },
    fs: { allow: ['..'] }, // contracts/classes.json lives at the repo root
  },
})
