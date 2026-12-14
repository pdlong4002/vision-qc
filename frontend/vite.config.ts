import tailwindcss from '@tailwindcss/vite'
import react from '@vitejs/plugin-react'
import { defineConfig } from 'vite'

// https://vite.dev/config/
export default defineConfig({
  plugins: [react(), tailwindcss()],
  server: {
    // same-origin /api in dev: no CORS setup needed (VITE_API_URL overrides, e.g. in Docker)
    proxy: { '/api': 'http://localhost:8000' },
  },
})
