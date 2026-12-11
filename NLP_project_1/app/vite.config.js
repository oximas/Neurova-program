import { defineConfig } from "vite";
import react from "@vitejs/plugin-react";

// base "./" = relative asset URLs, so the build works on any GitHub Pages project URL
// (https://<user>.github.io/<repo>/) without knowing the repo name.
export default defineConfig({
  base: "./",
  plugins: [react()],
  test: {
    environment: "node",
    include: ["tests/**/*.test.js"],
    testTimeout: 60000,
  },
});
