// SPDX-License-Identifier: Apache-2.0
// Renders docs/og/card.html into the social-preview assets:
//   docs/og.jpg               1200×630 Open Graph / Twitter card
//   docs/apple-touch-icon.png 180×180 home-screen / messaging icon
// Usage (from the repo root):  node docs/og/render.cjs
const path = require("path");
const { chromium } = require("playwright");

(async () => {
  const docs = path.resolve(__dirname, "..");
  const card = "file://" + path.join(__dirname, "card.html");
  const browser = await chromium.launch({ args: ["--use-gl=angle", "--use-angle=swiftshader", "--enable-unsafe-swiftshader"] });
  try {
    const page = await browser.newPage({ viewport: { width: 1200, height: 630 }, deviceScaleFactor: 1 });
    await page.goto(card);
    await page.waitForSelector("body[data-ready]");
    await page.screenshot({ path: path.join(docs, "og.jpg"), type: "jpeg", quality: 88 });

    const icon = await browser.newPage({ viewport: { width: 512, height: 512 }, deviceScaleFactor: 180 / 512 });
    await icon.goto(card + "?icon=1");
    await icon.waitForSelector("body[data-ready]");
    await icon.screenshot({ path: path.join(docs, "apple-touch-icon.png") });
  } finally {
    await browser.close();
  }
})();
