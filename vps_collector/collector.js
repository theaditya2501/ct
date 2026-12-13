const { chromium } = require("playwright");
const { execFileSync } = require("child_process");

const TARGET_URL = "https://www.g3iddl0x.cc/#/pages/games/wingo/wingo";
const PROFILE_DIR = "/opt/wingo-collector/browser-profile";
const RELOAD_EVERY_MS = 60 * 60 * 1000;

const PHONE = process.env.WINGO_PHONE || "";
const PASSWORD = process.env.WINGO_PASSWORD || "";

function saveRounds(rows) {
  if (!rows.length) return;
  const out = execFileSync("python3", ["/opt/wingo-collector/save_round.py"], {
    input: JSON.stringify(rows),
    encoding: "utf-8",
  });
  console.log(`[${new Date().toISOString()}] Saved:`, out.trim());
}

function msUntilNextResult(targetSec = 3) {
  const now = new Date();
  const sec = now.getSeconds();
  const ms = now.getMilliseconds();
  let waitSec = targetSec - sec;
  if (waitSec <= 0) waitSec += 60;
  return waitSec * 1000 - ms;
}

async function ensureLoggedIn(page) {
  if (!page.url().includes("/pages/login/")) return true;
  if (!PHONE || !PASSWORD) {
    console.error("[Auth] Redirected to login but WINGO_PHONE / WINGO_PASSWORD not set.");
    return false;
  }
  console.log(`[${new Date().toISOString()}] Logging in with phone ${PHONE}...`);
  await page.waitForTimeout(1500);
  const inputs = page.locator("input");
  if ((await inputs.count()) >= 2) {
    await inputs.nth(0).fill(PHONE);
    await inputs.nth(1).fill(PASSWORD);
  } else {
    return false;
  }
  await page.waitForTimeout(500);
  await page.locator("text=Log in").last().click();
  await page.waitForTimeout(5000);
  if (!page.url().includes("/pages/games/wingo/wingo")) {
    await page.goto(TARGET_URL, { waitUntil: "domcontentloaded", timeout: 60000 });
    await page.waitForTimeout(4000);
  }
  return !page.url().includes("/pages/login/");
}

async function scrapeRows(page) {
  return page.evaluate(() => {
    const rows = [];
    document
      .querySelectorAll(".GameRecord__C-body .van-row, .GameRecord__C-body > div")
      .forEach((el) => {
        const txt = (el.innerText || "").trim();
        const m = txt.match(/(\d{10,18})[\s\S]*?\b(\d)\b/);
        if (m) rows.push({ issue_no: m[1], number: parseInt(m[2], 10) });
      });
    return rows;
  });
}

async function run() {
  const context = await chromium.launchPersistentContext(PROFILE_DIR, {
    headless: true,
    viewport: { width: 412, height: 915 },
    userAgent:
      "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/131.0.0.0 Safari/537.36",
    args: ["--no-sandbox", "--disable-dev-shm-usage", "--disable-gpu", "--no-zygote"],
  });

  const page = context.pages()[0] || (await context.newPage());
  await page.route("**/*", (route) => {
    const type = route.request().resourceType();
    if (type === "image" || type === "media" || type === "font") return route.abort();
    return route.continue();
  });

  console.log(`[${new Date().toISOString()}] Opening ${TARGET_URL}`);
  await page.goto(TARGET_URL, { waitUntil: "domcontentloaded", timeout: 60000 });
  await page.waitForTimeout(4000);
  await ensureLoggedIn(page);
  await page.waitForSelector(".GameRecord__C-body", { timeout: 30000 }).catch(() => {});

  const seen = new Set();
  const initial = await scrapeRows(page).catch(() => []);
  if (initial.length) {
    saveRounds(initial);
    initial.forEach((r) => seen.add(r.issue_no));
  }

  let lastReload = Date.now();

  while (true) {
    // Sleep until :03s past the minute (right when WinGo 1Min result is published)
    const waitMs = msUntilNextResult(3);
    await new Promise((res) => setTimeout(res, waitMs));

    try {
      if (page.url().includes("/pages/login/")) {
        await ensureLoggedIn(page);
        await page.waitForSelector(".GameRecord__C-body", { timeout: 30000 }).catch(() => {});
      }

      // Check once at :03s; if new round not rendered yet, wait 3s and check once more
      let fresh = (await scrapeRows(page)).filter((r) => !seen.has(r.issue_no));
      if (!fresh.length) {
        await page.waitForTimeout(3000);
        fresh = (await scrapeRows(page)).filter((r) => !seen.has(r.issue_no));
      }

      if (fresh.length) {
        saveRounds(fresh);
        fresh.forEach((r) => seen.add(r.issue_no));
      }

      if (Date.now() - lastReload > RELOAD_EVERY_MS) {
        await page.reload({ waitUntil: "domcontentloaded", timeout: 60000 });
        await page.waitForTimeout(3000);
        await ensureLoggedIn(page);
        await page.waitForSelector(".GameRecord__C-body", { timeout: 30000 }).catch(() => {});
        lastReload = Date.now();
      }
    } catch (err) {
      console.error(`[${new Date().toISOString()}] Cycle error:`, err.message);
      try {
        await page.goto(TARGET_URL, { waitUntil: "domcontentloaded", timeout: 60000 });
        await page.waitForTimeout(3000);
        await ensureLoggedIn(page);
      } catch (_) {}
    }
  }
}

run().catch((err) => {
  console.error("Fatal collector error:", err);
  process.exit(1);
});
