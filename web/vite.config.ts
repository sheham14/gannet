import react from '@vitejs/plugin-react'
import { defineConfig } from 'vite'

// In development, /api goes to the Compose stack's web container (which proxies to FastAPI).
export default defineConfig({
  plugins: [react()],
  server: {
    proxy: { '/api': 'http://localhost:8080' },
    fs: { allow: ['..'] }, // contracts/classes.json lives at the repo root
  },
})
