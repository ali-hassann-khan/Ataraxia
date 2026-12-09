import tailwindcss from '@tailwindcss/vite';
import { defineConfig } from 'vite';

export default defineConfig({
  plugins: [tailwindcss()],
  server: { port: 5173, strictPort: true, proxy: { '/observatory': process.env.ATARAXIA_OBSERVATORY_BACKEND || 'http://127.0.0.1:8000' } },
  build: { rollupOptions: { output: { manualChunks: { charts: ['recharts'] } } } },
});
