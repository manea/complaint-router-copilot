import fs from "node:fs";
import { chromium, defineConfig } from "@playwright/test";

function resolveChromiumExecutable(): string | undefined {
  const defaultPath = chromium.executablePath();
  if (defaultPath && fs.existsSync(defaultPath)) {
    return undefined;
  }
  const candidates = [
    "/usr/bin/google-chrome",
    "/usr/bin/chromium",
    "/usr/bin/chromium-browser",
  ];
  for (const candidate of candidates) {
    if (fs.existsSync(candidate)) {
      return candidate;
    }
  }
  return undefined;
}

const executablePath = resolveChromiumExecutable();

export default defineConfig({
  testDir: "./e2e",
  fullyParallel: false,
  workers: 1,
  retries: 0,
  timeout: 45_000,
  expect: {
    timeout: 10_000,
  },
  reporter: [["list"]],
  use: {
    baseURL: "http://127.0.0.1:5175",
    headless: true,
    acceptDownloads: true,
    trace: "retain-on-failure",
    launchOptions: executablePath ? { executablePath } : {},
  },
  webServer: [
    {
      command:
        "PROVIDER_MODE=stub DATABASE_BACKEND=memory EMBEDDINGS_BACKEND=hash uv run uvicorn complaint_router.api:app --host 127.0.0.1 --port 8011",
      cwd: "..",
      url: "http://127.0.0.1:8011/health",
      reuseExistingServer: !process.env.CI,
      timeout: 30_000,
    },
    {
      command:
        "VITE_PROXY_TARGET=http://127.0.0.1:8011 npx vite --host 127.0.0.1 --port 5175 --strictPort",
      cwd: ".",
      url: "http://127.0.0.1:5175",
      reuseExistingServer: !process.env.CI,
      timeout: 30_000,
    },
  ],
});
