import { chromium } from "@playwright/test";
import path from "node:path";
import fs from "node:fs";

const OUT_DIR = path.resolve(process.cwd(), "..", "report", "assets");
const BASE_URL = process.env.BASE_URL || "http://127.0.0.1:5176";
const API_URL = process.env.API_URL || "http://127.0.0.1:8012";

async function main() {
  fs.mkdirSync(OUT_DIR, { recursive: true });
  const browser = await chromium.launch({
    headless: true,
    executablePath: fs.existsSync("/usr/bin/google-chrome") ? "/usr/bin/google-chrome" : undefined,
  });
  const context = await browser.newContext({ viewport: { width: 1360, height: 1080 } });
  const page = await context.newPage();

  // Seed 4 realistic demo tickets (including 1 low-confidence for Review Queue)
  const seeds = [
    {
      customer_id: "C-4812",
      subject: "Duplicate charge on September invoice",
      message:
        "I was charged $85 twice for my September subscription bill and nobody answered my earlier email. Please refund the second charge.",
    },
    {
      customer_id: "C-4819",
      subject: "EU dashboard offline (503 outage)",
      message:
        "Our entire EU workspace has been down with 503 outage errors for two hours. If not fixed today we will cancel our contract.",
    },
    {
      customer_id: "C-4815",
      subject: "Damaged docking station received",
      message:
        "The USB-C docking station arrived damaged with a dead HDMI port. I would like an exchange or return.",
    },
    {
      customer_id: "C-4821",
      subject: "Question regarding Tuesday",
      message:
        "Checking in regarding Tuesday's brief conversation; please advise next steps.",
    },
  ];
  for (const s of seeds) {
    await fetch(`${API_URL}/tickets`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(s),
    });
  }

  // 1. Agent Workspace screenshot (select billing ticket + generate draft so all 3 panels + 5 badges + Send gate show)
  await page.goto(`${BASE_URL}/`, { waitUntil: "networkidle" });
  await page.getByText("Duplicate charge on September invoice").first().click();
  const genBtn = page.getByRole("button", { name: /generate draft/i });
  if (await genBtn.isVisible()) {
    await genBtn.click();
    await page.waitForSelector("textarea", { timeout: 5000 });
    await page.waitForTimeout(400);
  }
  await page.screenshot({ path: path.join(OUT_DIR, "workspace.png"), fullPage: true });

  // 2. Team-Lead Review Queue screenshot (tight viewport height so card + all 8 queues frame cleanly)
  await page.setViewportSize({ width: 1360, height: 595 });
  await page.goto(`${BASE_URL}/review`, { waitUntil: "networkidle" });
  await page.waitForTimeout(400);
  await page.screenshot({ path: path.join(OUT_DIR, "review_queue.png"), fullPage: false });

  // 3. Blinded Counterbalanced Study Mode screenshot (in active session)
  await page.setViewportSize({ width: 1360, height: 1080 });
  await page.goto(`${BASE_URL}/study`, { waitUntil: "networkidle" });
  const pidInput = page.locator("input[type='text']").first();
  if (await pidInput.isVisible()) {
    await pidInput.fill("P-01");
  }
  const startBtn = page.getByRole("button", { name: /start/i }).first();
  if (await startBtn.isVisible()) {
    await startBtn.click();
    await page.waitForTimeout(500);
  }
  await page.screenshot({ path: path.join(OUT_DIR, "study_mode.png"), fullPage: true });

  await browser.close();
  console.log("Captured 3 GUI screenshots in", OUT_DIR);
}

main().catch((err) => {
  console.error(err);
  process.exit(1);
});
