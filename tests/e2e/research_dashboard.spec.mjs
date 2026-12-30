import { test, expect } from "@playwright/test";
import http from "node:http";
import fs from "node:fs";
import path from "node:path";
import { execFileSync } from "node:child_process";
import os from "node:os";

const REPO_ROOT = path.resolve(path.dirname(new URL(import.meta.url).pathname), "..", "..");
const WEB_DIR = path.join(REPO_ROOT, "tools", "research_dashboard", "web");

const STRICT_CSP =
  "default-src 'self'; script-src 'self'; style-src 'self'; img-src 'self' data:; object-src 'none'; base-uri 'none'; frame-ancestors 'none'";

const MIME = {
  ".html": "text/html; charset=utf-8",
  ".css": "text/css; charset=utf-8",
  ".js": "application/javascript; charset=utf-8",
  ".json": "application/json; charset=utf-8",
};

function buildRealSnapshotWithTelemetry() {
  const tmpDir = fs.mkdtempSync(path.join(os.tmpdir(), "wsp-dash-uat-"));
  const telemetryPath = path.join(tmpDir, "telemetry.json");
  const snapshotPath = path.join(tmpDir, "snapshot.json");

  const telemetryFixture = {
    available: true,
    collected_at: "2026-12-30T19:14:45Z",
    slices: [
      {
        id: "gpu-slice-0",
        name: "GPU Slice 0 (24 GB)",
        status: "available",
        utilization_pct: 0,
        vram_used_gb: 0.4,
        vram_total_gb: 24.0,
        workload: "Idle and ready for dispatch",
      },
      {
        id: "gpu-slice-1",
        name: "GPU Slice 1 (24 GB)",
        status: "idle_reserved",
        utilization_pct: 2,
        vram_used_gb: 14.2,
        vram_total_gb: 24.0,
        reservation_reason: "Reserved for live interactive model serving",
      },
      {
        id: "gpu-slice-2",
        name: "GPU Slice 2 (48 GB)",
        status: "active",
        utilization_pct: 91,
        vram_used_gb: 41.6,
        vram_total_gb: 48.0,
        workload: "Test D collaborative swarm evaluation",
      },
    ],
    nodes: [
      {
        name: "worker-cpu-01",
        role: "sandbox-pool",
        cpu_pct: 38,
        ram_used_gb: 22.5,
        ram_total_gb: 64.0,
      },
    ],
    workloads: [
      {
        id: "wl-test-d",
        name: "lwe-swarm-eval",
        kind: "eval-runner",
        runtime_s: 1120,
        eta_s: 680,
        depends_on: "model-server-primary",
        stalled: false,
      },
    ],
    queued_jobs: [
      {
        id: "job-test-e-phase0",
        name: "Test E Phase 0 Qualification",
        status: "queued",
        required_resource: "GPU Slice (24 GB)",
      },
    ],
  };

  fs.writeFileSync(telemetryPath, JSON.stringify(telemetryFixture, null, 2), "utf-8");

  execFileSync(
    "python3",
    [
      "-m",
      "tools.research_dashboard.compiler",
      "--repo-root",
      REPO_ROOT,
      "--telemetry-json",
      telemetryPath,
      "--generated-at",
      "2026-12-30T19:15:00Z",
      "--out",
      snapshotPath,
    ],
    { cwd: REPO_ROOT, stdio: "pipe" }
  );

  const snapshot = JSON.parse(fs.readFileSync(snapshotPath, "utf-8"));
  fs.rmSync(tmpDir, { recursive: true, force: true });
  return snapshot;
}

function startStaticServer(getSnapshot) {
  return new Promise((resolve) => {
    const server = http.createServer((req, res) => {
      const urlPath = (req.url || "/").split("?")[0];
      res.setHeader("Content-Security-Policy", STRICT_CSP);
      res.setHeader("X-Content-Type-Options", "nosniff");

      if (urlPath === "/api/snapshot.json") {
        res.writeHead(200, { "Content-Type": MIME[".json"] });
        res.end(JSON.stringify(getSnapshot()));
        return;
      }

      const rel = urlPath === "/" ? "index.html" : urlPath.replace(/^\/+/, "");
      const filePath = path.join(WEB_DIR, rel);
      if (!filePath.startsWith(WEB_DIR) || !fs.existsSync(filePath)) {
        res.writeHead(404);
        res.end("Not found");
        return;
      }
      const ext = path.extname(filePath);
      res.writeHead(200, { "Content-Type": MIME[ext] || "application/octet-stream" });
      fs.createReadStream(filePath).pipe(res);
    });
    server.listen(0, "127.0.0.1", () => {
      const addr = server.address();
      resolve({ server, baseUrl: `http://127.0.0.1:${addr.port}` });
    });
  });
}

async function attachErrorTrackers(page) {
  const pageErrors = [];
  const consoleErrors = [];
  await page.addInitScript(() => {
    window.__cspViolations = [];
    document.addEventListener("securitypolicyviolation", (e) => {
      window.__cspViolations.push({
        violatedDirective: e.violatedDirective,
        effectiveDirective: e.effectiveDirective,
        blockedURI: e.blockedURI,
        sourceFile: e.sourceFile,
      });
    });
  });
  page.on("pageerror", (err) => pageErrors.push(String(err)));
  page.on("console", (msg) => {
    if (msg.type() === "error") consoleErrors.push(msg.text());
  });
  return { pageErrors, consoleErrors };
}

test.describe("Research Observability Dashboard Browser UAT", () => {
  let baseSnapshot;
  let activeSnapshot;
  let server;
  let baseUrl;

  test.beforeAll(async () => {
    baseSnapshot = buildRealSnapshotWithTelemetry();
    activeSnapshot = baseSnapshot;
    const started = await startStaticServer(() => activeSnapshot);
    server = started.server;
    baseUrl = started.baseUrl;
  });

  test.afterAll(async () => {
    if (server) {
      await new Promise((r) => server.close(r));
    }
  });

  test("desktop 1440x900: strict CSP, exceptions, DAG edge & historical node inspection, compute, mark caught up", async ({
    page,
  }) => {
    activeSnapshot = baseSnapshot;
    await page.setViewportSize({ width: 1440, height: 900 });
    const { pageErrors, consoleErrors } = await attachErrorTrackers(page);

    await page.goto(baseUrl, { waitUntil: "networkidle" });

    // Primary view and Management by Exception cards rendered.
    await expect(page.locator("#heading-changes")).toHaveText("What's Changed Since My Last Visit");
    await expect(page.locator(".exception-card")).toHaveCount(baseSnapshot.exceptions.length);
    await expect(
      page.locator('.exception-card[data-exception-type="idle_capacity_with_queued_work"]')
    ).toBeVisible();

    // Compute overview distinguishes Available vs Reserved (Idle) and shows freshness timestamp.
    await expect(page.locator("#compute-freshness-badge")).toContainText("2026-12-30T19:14:45Z");
    await expect(page.locator('[data-slice-status="available"]')).toContainText("Available");
    await expect(page.locator('[data-slice-status="idle_reserved"]')).toContainText("Reserved (Idle)");

    // Click a historical edge -> Edge Inspector shows "Why did we take this branch?" with all 4 fields & Reconstructed context.
    const edgeTarget = page.locator('.dag-edge-group[data-edge-id="edge-cp-think-cart-to-nothink-base"]');
    await edgeTarget.locator(".dag-edge-hit").click({ force: true });
    const inspector = page.locator("#inspector-body");
    await expect(inspector).toContainText("Why did we take this branch?");
    await expect(inspector).toContainText("Reconstructed context");
    await expect(inspector).toContainText("Preceding Evidence");
    await expect(inspector).toContainText("Remaining Uncertainty");
    await expect(inspector).toContainText("Experimental Delta");
    await expect(inspector).toContainText("Expected Learning");

    // Click an inferred edge -> Edge Inspector distinguishes "Inferred from ledger" (never falsely labels Preregistered).
    const inferredEdge = page.locator('.dag-edge-group[data-edge-id="edge-lwe-finding-to-open-cartridges"]');
    await inferredEdge.locator(".dag-edge-hit").click({ force: true });
    await expect(inspector).toContainText("Inferred from ledger");

    // Click a historical node -> Node Inspector shows "Reconstructed context".
    const histNode = page.locator('.dag-node-group[data-node-id="hist-cp-think6k-base"]');
    await histNode.click({ force: true });
    await expect(inspector).toContainText("Reconstructed context");
    await expect(inspector).toContainText("Decision Criteria");

    // Mark caught up persists in localStorage across reload.
    await page.locator("#mark-caught-up-btn").click();
    const saved = await page.evaluate(() => JSON.parse(localStorage.getItem("wsp_dashboard_visit_v1") || "null"));
    expect(saved).not.toBeNull();
    expect(saved.last_visit_at).toBe("2026-12-30T19:15:00Z");

    await page.reload({ waitUntil: "networkidle" });
    await expect(page.locator("#changes-subtitle")).toContainText("2026-12-30T19:15:00Z");

    // Zero horizontal overflow, zero CSP violations, zero JS/console errors.
    const overflow = await page.evaluate(() => document.documentElement.scrollWidth - document.documentElement.clientWidth);
    expect(overflow).toBeLessThanOrEqual(0);
    const cspViolations = await page.evaluate(() => window.__cspViolations);
    expect(cspViolations).toEqual([]);
    expect(pageErrors).toEqual([]);
    expect(consoleErrors).toEqual([]);
  });

  test("zero-material-change honesty banner fires when runs complete without material changes", async ({
    page,
  }) => {
    const zeroMaterialSnap = structuredClone(baseSnapshot);
    zeroMaterialSnap.generated_at = "2026-12-30T21:00:00Z";
    zeroMaterialSnap.change_events = [
      {
        id: "ev-run-null-1",
        timestamp: "2026-12-30T20:30:00Z",
        category: "run_completed",
        material_change: false,
        summary: "Completed replication check (no shift)",
        significance: "Matched baseline within noise.",
        limitations: "",
        node_id: null,
        question_id: "Q5",
        run_id: "run-null-1",
      },
      {
        id: "ev-run-null-2",
        timestamp: "2026-12-30T20:45:00Z",
        category: "run_completed",
        material_change: false,
        summary: "Completed second replication check (no shift)",
        significance: "Matched baseline within noise.",
        limitations: "",
        node_id: null,
        question_id: "Q5",
        run_id: "run-null-2",
      },
    ];
    activeSnapshot = zeroMaterialSnap;

    const { pageErrors, consoleErrors } = await attachErrorTrackers(page);
    await page.addInitScript(() => {
      localStorage.setItem(
        "wsp_dashboard_visit_v1",
        JSON.stringify({
          last_visit_at: "2026-12-30T19:15:00Z",
          last_seen_snapshot_sha: "prev",
          last_seen_node_ids: [],
          last_seen_run_ids: [],
        })
      );
    });

    await page.goto(baseUrl, { waitUntil: "networkidle" });
    await expect(page.locator("#zero-material-callout")).toBeVisible();
    await expect(page.locator("#zero-material-callout")).toContainText(
      "2 experiment(s) completed since your last visit without materially changing our understanding."
    );

    const cspViolations = await page.evaluate(() => window.__cspViolations);
    expect(cspViolations).toEqual([]);
    expect(pageErrors).toEqual([]);
    expect(consoleErrors).toEqual([]);
  });

  test("open human decisions render concrete options and stay visible after mark caught up", async ({
    page,
  }) => {
    const decSnap = structuredClone(baseSnapshot);
    decSnap.human_decisions = [
      {
        id: "dec-uat-open",
        title: "Choose Follow-Up Track",
        question_id: "Q5",
        status: "open",
        severity: "warning",
        summary: "Select the next experiment to prioritize.",
        options: ["Option A: Run qualification gate", "Option B: Run dual-adapter team"],
        recommended_action: "Option A first.",
        created_at: "2026-12-30T19:00:00Z",
      },
    ];
    decSnap.exceptions = [
      {
        id: "exc-human-dec-uat-open",
        type: "human_decision_required",
        severity: "warning",
        title: "Choose Follow-Up Track",
        reason: "Select the next experiment to prioritize.",
        options: ["Option A: Run qualification gate", "Option B: Run dual-adapter team"],
        recommended_action: "Option A first.",
        question_id: "Q5",
        node_id: null,
        ref_id: "dec-uat-open",
      },
    ];
    activeSnapshot = decSnap;
    const { pageErrors, consoleErrors } = await attachErrorTrackers(page);
    await page.addInitScript(() => {
      localStorage.setItem(
        "wsp_dashboard_visit_v1",
        JSON.stringify({
          last_visit_at: "2026-12-30T19:15:00Z",
          last_seen_snapshot_sha: "prev",
          last_seen_node_ids: [],
          last_seen_run_ids: [],
        })
      );
    });

    await page.goto(baseUrl, { waitUntil: "networkidle" });
    const excCard = page.locator('.exception-card[data-exception-type="human_decision_required"]');
    await expect(excCard).toContainText("Needs Your Decision");
    await expect(excCard).toContainText("Option A: Run qualification gate");
    await expect(excCard).toContainText("Option B: Run dual-adapter team");
    await expect(excCard).toContainText("Recommended: Option A first.");

    const changesSection = page.locator("#changes-grid");
    await expect(changesSection).toContainText("Still open");
    await expect(changesSection).toContainText("Option A: Run qualification gate");
    await expect(changesSection).toContainText("Option B: Run dual-adapter team");

    const cspViolations = await page.evaluate(() => window.__cspViolations);
    expect(cspViolations).toEqual([]);
    expect(pageErrors).toEqual([]);
    expect(consoleErrors).toEqual([]);
  });

  test("mobile 390x844: zero horizontal overflow and mobile lineage edge/node inspection works", async ({
    page,
  }) => {
    activeSnapshot = baseSnapshot;
    await page.setViewportSize({ width: 390, height: 844 });
    const { pageErrors, consoleErrors } = await attachErrorTrackers(page);

    await page.goto(baseUrl, { waitUntil: "networkidle" });

    // Mobile list fallback is visible and interactive.
    const mobileEdgeBtn = page.locator('[data-mobile-edge-id="edge-cp-think-cart-to-nothink-base"]');
    await expect(mobileEdgeBtn).toBeVisible();
    await mobileEdgeBtn.click();
    await expect(page.locator("#inspector-body")).toContainText("Why did we take this branch?");

    const overflow = await page.evaluate(() => document.documentElement.scrollWidth - document.documentElement.clientWidth);
    expect(overflow).toBeLessThanOrEqual(0);
    const cspViolations = await page.evaluate(() => window.__cspViolations);
    expect(cspViolations).toEqual([]);
    expect(pageErrors).toEqual([]);
    expect(consoleErrors).toEqual([]);
  });
});
