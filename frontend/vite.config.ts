import react from '@vitejs/plugin-react';
import { defineConfig } from 'vite';

// The browser only talks to Vite, which forwards API calls to the backend.
const backend = 'http://127.0.0.1:8765';
const proxy = { '/api': backend, '/audio': backend };

export default defineConfig({
  plugins: [react()],
  // A fixed port: moving to another one silently would open the wrong app.
  server: { port: 5180, strictPort: true, proxy },
  preview: { port: 5180, strictPort: true, proxy },
});
