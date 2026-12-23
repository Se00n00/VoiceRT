import { defineConfig } from "vite";
import solid from "vite-plugin-solid";
import tailwindcss from "@tailwindcss/vite";

export default defineConfig({
  plugins: [solid(), tailwindcss()],
  clearScreen: false,
  optimizeDeps: {
    // Only scan the app's index.html, not thousands of HTML files in src-tauri.
    entries: ["index.html"],
  },
  server: {
    port: 1420,
    strictPort: true,
    watch: {
      ignored: ["**/src-tauri/**"],
    },
  },
  build: {
    outDir: "dist",
    target: "es2021",
    // Never inline the AudioWorklet as a data: URL — it must load as a
    // same-origin file module inside the WebView.
    assetsInlineLimit: 0,
  },
});
