import fs from "node:fs";
import { expect, test } from "@playwright/test";

test.describe("Complaint Router & Agent Copilot E2E", () => {
  test("Flow 1: 3-panel agent workspace, draft generation, Top-3 cases, 5 badges, and XSS safety", async ({
    page,
  }) => {
    await page.goto("/");

    // Top nav health badge & client switcher
    await expect(page.getByText("Complaint Router & Agent Copilot")).toBeVisible();
    await expect(page.getByTestId("health-badge")).toContainText(/OK/i);
    await expect(page.getByTestId("client-switcher")).toHaveValue("acme_support");

    // Submit a sample complaint via "+ New Complaint" modal
    await page.getByTestId("open-new-ticket-btn").click();
    await expect(page.getByTestId("new-ticket-modal")).toBeVisible();
    await page.getByTestId("fill-sample-ticket-btn").click();
    await page.getByTestId("submit-new-ticket-btn").click();
    await expect(page.getByTestId("new-ticket-modal")).toBeHidden();

    // Verify 3 panels show complaint, Jev routing card, and Top-3 similar resolved cases
    await expect(page.getByTestId("selected-ticket-subject")).toContainText(
      "Duplicate invoice charge on monthly subscription",
    );
    await expect(page.getByTestId("routing-queue-value")).toContainText("billing_and_payments");
    await expect(page.getByTestId("routing-cache-badge")).toContainText("cache_hit:");
    await expect(page.getByTestId("routing-fallback-badge")).toContainText("fallback_used: false");

    const similarCases = page.locator('[data-testid^="similar-case-"]');
    await expect(similarCases).toHaveCount(3);

    // Generate grounded draft and verify 5 verification badges (4 Jev + 1 policy_code)
    await page.getByTestId("generate-draft-btn").click();
    await expect(page.getByTestId("reply-textarea")).not.toHaveValue("");

    const allBadges = page.locator('[data-testid^="check-badge-"]');
    await expect(allBadges).toHaveCount(5);
    await expect(page.locator('[data-testid^="check-badge-"][data-source="jev"]')).toHaveCount(4);
    await expect(
      page.locator('[data-testid^="check-badge-"][data-source="policy_code"]'),
    ).toHaveCount(1);
    await expect(page.getByTestId("send-reply-btn")).toBeEnabled();

    // XSS safety check: submit complaint containing script/img markup and verify literal rendering
    const xssPayload = '<img src=x onerror="window.__xssTriggered=true"> billing invoice error';
    await page.getByTestId("open-new-ticket-btn").click();
    await page.getByTestId("new-ticket-subject").fill(xssPayload);
    await page
      .getByTestId("new-ticket-message")
      .fill(`Please fix my billing invoice issue: ${xssPayload}`);
    await page.getByTestId("submit-new-ticket-btn").click();

    await expect(page.getByTestId("selected-ticket-subject")).toHaveText(xssPayload);
    const xssFired = await page.evaluate(
      () => (window as unknown as { __xssTriggered?: boolean }).__xssTriggered === true,
    );
    expect(xssFired).toBe(false);
  });

  test("Flow 2: 1.5s debounced check, stale-hash UI guard, $900 refund policy block, and edited send outcome", async ({
    page,
  }) => {
    await page.goto("/");

    // Create a fresh billing complaint via UI
    await page.getByTestId("open-new-ticket-btn").click();
    await page.getByTestId("new-ticket-subject").fill("Invoice #9920 charged twice on card");
    await page
      .getByTestId("new-ticket-message")
      .fill(
        "My credit card was billed twice for invoice #9920 on our monthly subscription. Please refund the duplicate payment charge.",
      );
    await page.getByTestId("submit-new-ticket-btn").click();
    await expect(page.getByTestId("selected-ticket-subject")).toContainText("Invoice #9920");

    // Generate initial draft -> Send should start enabled
    await page.getByTestId("generate-draft-btn").click();
    const textarea = page.getByTestId("reply-textarea");
    const sendBtn = page.getByTestId("send-reply-btn");
    const statusBanner = page.getByTestId("check-status-banner");
    await expect(sendBtn).toBeEnabled();

    const originalDraft = await textarea.inputValue();

    // 1) Edit draft -> Send MUST disable immediately, banner MUST show stale, debounced /check fires ~1.5s later
    const checkPromise1 = page.waitForResponse(
      (resp) =>
        /\/api\/tickets\/[^/]+\/check$/.test(resp.url()) && resp.request().method() === "POST",
    );
    const editStart = Date.now();
    await textarea.fill(`${originalDraft} We have also flagged invoice #9920 for priority follow-up.`);

    // Immediate stale-hash UI guard check (before debounce completes)
    await expect(sendBtn).toBeDisabled();
    await expect(statusBanner).toContainText("Checks stale");

    const checkResp1 = await checkPromise1;
    const elapsedMs = Date.now() - editStart;
    expect(checkResp1.status()).toBe(200);
    expect(elapsedMs).toBeGreaterThanOrEqual(1200);

    // After fresh /check completes with can_send === true, Send re-enables
    await expect(sendBtn).toBeEnabled();
    await expect(statusBanner).toContainText("badges match current text");

    // 2) Introduce deterministic policy violation ($900 refund exceeds $500 supervisor hard cap)
    const checkPromise2 = page.waitForResponse(
      (resp) =>
        /\/api\/tickets\/[^/]+\/check$/.test(resp.url()) && resp.request().method() === "POST",
    );
    await textarea.fill(
      "Hello, we apologize for the duplicate charge on invoice #9920. We will issue a $900 refund right away. Could you confirm your account email?",
    );
    await expect(sendBtn).toBeDisabled();
    await expect(statusBanner).toContainText("Checks stale");

    const checkResp2 = await checkPromise2;
    expect(checkResp2.status()).toBe(200);
    const violationPayload = (await checkResp2.json()) as {
      can_send: boolean;
      policy_violations: Array<{ rule_id: string }>;
    };
    expect(violationPayload.can_send).toBe(false);
    expect(violationPayload.policy_violations.some((v) => v.rule_id === "refund_exceeds_hard_cap")).toBe(
      true,
    );

    // Policy violation box visible, policy_code badge failed, and Send STAYS disabled
    await expect(page.getByTestId("policy-violations-box")).toBeVisible();
    await expect(page.getByTestId("policy-violations-box")).toContainText("refund_exceeds_hard_cap");
    await expect(page.getByTestId("check-badge-policy_numeric_guard")).toHaveAttribute(
      "data-passed",
      "false",
    );
    await expect(sendBtn).toBeDisabled();

    // 3) Fix the policy violation -> wait for debounced /check -> Send re-enables -> send -> outcome === "edited"
    const checkPromise3 = page.waitForResponse(
      (resp) =>
        /\/api\/tickets\/[^/]+\/check$/.test(resp.url()) && resp.request().method() === "POST",
    );
    await textarea.fill(
      "Hello, we apologize for the duplicate charge on invoice #9920. Once verified, we can process an eligible refund of $50 within 5 business days. Could you please confirm your account email and order number?",
    );
    await expect(sendBtn).toBeDisabled();

    const checkResp3 = await checkPromise3;
    expect(checkResp3.status()).toBe(200);
    await expect(page.getByTestId("policy-violations-box")).toHaveCount(0);
    await expect(sendBtn).toBeEnabled();

    await sendBtn.click();
    await expect(page.getByTestId("send-outcome-banner")).toBeVisible();
    await expect(page.getByTestId("send-outcome-value")).toHaveText("edited");
  });

  test("Flow 3: Review Queue displays low-confidence ticket and allows team-lead queue override", async ({
    page,
  }) => {
    await page.goto("/");

    // Submit an ambiguous complaint with no queue keywords to trigger needs_review === true
    const createRespPromise = page.waitForResponse(
      (resp) => resp.url().endsWith("/api/tickets") && resp.request().method() === "POST",
    );
    await page.getByTestId("open-new-ticket-btn").click();
    await page.getByTestId("fill-ambiguous-ticket-btn").click();
    await page.getByTestId("submit-new-ticket-btn").click();

    const createResp = await createRespPromise;
    expect(createResp.status()).toBe(201);
    const createdTicket = (await createResp.json()) as {
      ticket_id: string;
      routing: { needs_review: boolean };
    };
    expect(createdTicket.routing.needs_review).toBe(true);

    // Navigate to /review and confirm the ticket appears with Jev probability breakdown
    await page.getByTestId("nav-review-tab").click();
    await expect(page).toHaveURL(/\/review$/);

    const reviewCard = page.getByTestId(`review-card-${createdTicket.ticket_id}`);
    await expect(reviewCard).toBeVisible();
    await expect(page.getByTestId(`review-probs-${createdTicket.ticket_id}`)).toBeVisible();

    // Override queue to a valid YAML queue (customer_service) and submit
    await page
      .getByTestId(`review-queue-select-${createdTicket.ticket_id}`)
      .selectOption("customer_service");
    await page.getByTestId(`review-approve-btn-${createdTicket.ticket_id}`).click();

    await expect(page.getByTestId("review-approved-banner")).toContainText(createdTicket.ticket_id);
    await expect(page.getByTestId("review-approved-banner")).toContainText("customer_service");
    await expect(reviewCard).toHaveCount(0);
  });

  test("Flow 4: /study counterbalanced A/B flow with clean manual control & blinded CSV export", async ({
    page,
  }) => {
    await page.goto("/study");
    await expect(page.getByTestId("study-setup-view")).toBeVisible();

    await page.getByTestId("study-participant-input").fill("E2E-PARTICIPANT-01");
    await page.getByTestId("study-ticket-count-select").selectOption("2");
    await page.getByTestId("study-start-btn").click();

    const seenConditions: string[] = [];

    for (let step = 0; step < 2; step += 1) {
      const activeView = page.getByTestId("study-active-view");
      await expect(activeView).toBeVisible();
      await expect(page.getByTestId("study-timer")).toContainText("ms");

      const condition = await activeView.getAttribute("data-condition");
      expect(condition === "copilot" || condition === "manual").toBe(true);
      seenConditions.push(condition!);

      if (condition === "manual") {
        // Control condition MUST show only subject + complaint + blank reply box (zero AI hints)
        await expect(page.getByTestId("study-manual-panel")).toBeVisible();
        await expect(page.getByTestId("study-copilot-panel")).toHaveCount(0);
        await expect(page.getByTestId("study-copilot-queue")).toHaveCount(0);
        await expect(page.getByTestId("study-copilot-priority")).toHaveCount(0);
        await expect(page.getByTestId("study-similar-cases")).toHaveCount(0);
        await expect(page.getByTestId("draft-checks-list")).toHaveCount(0);
        await expect(page.getByTestId("study-reply-input")).toHaveValue("");

        await page
          .getByTestId("study-reply-input")
          .fill(
            "Hello, thank you for contacting us. Could you please share your order or invoice number so we can look into this right away?",
          );
      } else {
        // Copilot condition MUST show queue/priority, similar cases, pre-filled draft, and 5 checks
        await expect(page.getByTestId("study-copilot-panel")).toBeVisible();
        await expect(page.getByTestId("study-copilot-queue")).toBeVisible();
        await expect(page.getByTestId("study-copilot-priority")).toBeVisible();
        await expect(page.getByTestId("study-similar-cases")).toBeVisible();
        await expect(page.getByTestId("study-reply-input")).not.toHaveValue("");
        await expect(page.locator('[data-testid^="check-badge-"]')).toHaveCount(5);
      }

      await page.getByTestId("study-submit-btn").click();
    }

    // Verify counterbalancing produced 1 copilot and 1 manual item
    expect(seenConditions.sort()).toEqual(["copilot", "manual"]);

    // Verify completion screen and Download Blinded CSV action
    await expect(page.getByTestId("study-complete-panel")).toBeVisible();
    const downloadBtn = page.getByTestId("download-blinded-csv-btn");
    await expect(downloadBtn).toBeVisible();

    const exportRespPromise = page.waitForResponse(
      (resp) =>
        /\/api\/study\/sessions\/[^/]+\/export$/.test(resp.url()) &&
        resp.request().method() === "GET",
    );
    const downloadPromise = page.waitForEvent("download");
    await downloadBtn.click();

    const [exportResp, download] = await Promise.all([exportRespPromise, downloadPromise]);
    expect(exportResp.status()).toBe(200);
    const exportJson = (await exportResp.json()) as Array<Record<string, unknown>>;
    expect(exportJson).toHaveLength(2);
    for (const row of exportJson) {
      expect(Object.prototype.hasOwnProperty.call(row, "condition")).toBe(false);
      expect(typeof row.blind_id).toBe("string");
    }

    // Verify downloaded CSV file omits condition column and contains 2 data rows
    expect(download.suggestedFilename()).toMatch(/^study-STD-.*-blinded\.csv$/);
    const filePath = await download.path();
    expect(filePath).toBeTruthy();
    const csvContent = fs.readFileSync(filePath!, "utf-8");
    const lines = csvContent.trim().split(/\r?\n/);
    expect(lines[0]).toBe(
      "blind_id,subject,complaint_message,reply_text,rubric_resolves_issue,rubric_follows_policy,rubric_tone",
    );
    expect(lines[0]).not.toContain("condition");
    expect(lines.length).toBeGreaterThanOrEqual(3); // 1 header + 2 rows
  });
});
