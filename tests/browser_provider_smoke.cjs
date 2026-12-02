#!/usr/bin/env node
'use strict';

// Check that the browser renders search results in the order returned by each provider.
const assert = require('node:assert/strict');
const crypto = require('node:crypto');
const fs = require('node:fs');
const path = require('node:path');
const { execFileSync } = require('node:child_process');
const { chromium } = require('playwright');

const ROOT = path.resolve(__dirname, '..');
const DEFAULT_IDS = ['ref-02', 'ref-05', 'ref-08', 'ref-03', 'ref-09'];
const ALTERNATE_IDS = ['ref-09', 'ref-03', 'ref-08', 'ref-05', 'ref-02'];
const TIMEOUT = 10000;

function localOrigin(value) {
  const url = new URL(value);
  assert(url.protocol === 'http:' && ['localhost', '127.0.0.1'].includes(url.hostname),
    'Service addresses must use http://localhost or http://127.0.0.1');
  assert(!url.username && !url.password && !url.search && !url.hash && url.pathname === '/',
    'Service addresses must not include credentials, a path, or query parameters');
  return url.origin;
}

function options(argv) {
  const result = { defaultUrl: 'http://127.0.0.1:5000', alternateUrl: 'http://127.0.0.1:5001' };
  const flags = { '--default-url': 'defaultUrl', '--alternate-url': 'alternateUrl', '--output-dir': 'outputDir' };
  for (let index = 0; index < argv.length; index++) {
    const flag = argv[index];
    assert(Object.hasOwn(flags, flag) && argv[index + 1], `Unknown option or missing value: ${flag}`);
    result[flags[flag]] = argv[++index];
  }
  assert(result.outputDir && path.isAbsolute(result.outputDir), '--output-dir must be an absolute local path');
  result.defaultUrl = localOrigin(result.defaultUrl);
  result.alternateUrl = localOrigin(result.alternateUrl);
  assert.notEqual(result.defaultUrl, result.alternateUrl, 'Use two independently configured local services');
  return result;
}

async function waitUntil(predicate, description) {
  const end = Date.now() + TIMEOUT;
  do {
    if (await predicate()) return;
    await new Promise(resolve => setTimeout(resolve, 40));
  } while (Date.now() < end);
  throw new Error(`Timed out waiting for ${description}`);
}

async function imageProperties(locator) {
  const handle = await locator.elementHandle();
  assert(handle, 'Image element is absent');
  const properties = {};
  try {
    for (const key of ['complete', 'naturalWidth', 'naturalHeight', 'currentSrc']) {
      const property = await handle.getProperty(key);
      try { properties[key] = await property.jsonValue(); }
      finally { await property.dispose(); }
    }
  } finally {
    await handle.dispose();
  }
  return properties;
}

function gitMetadata() {
  try {
    return {
      commit: execFileSync('git', ['rev-parse', 'HEAD'], { cwd: ROOT, encoding: 'utf8' }).trim(),
      working_tree_dirty: Boolean(execFileSync('git', ['status', '--porcelain'], { cwd: ROOT, encoding: 'utf8' }).trim()),
    };
  } catch {
    return { commit: null, working_tree_dirty: null };
  }
}

function requestFields(request) {
  const body = request.postData() || '';
  assert(!body.includes('filename='), 'This check must select an example through the UI');
  const values = [...body.matchAll(/name="(image_id|k)"\r\n\r\n([^\r]*)/g)];
  return Object.fromEntries(values.map(match => [match[1], match[2]]));
}

async function checkService(browser, manifest, report, label, origin, expectedIds, outputDir, seenRequestIds) {
  const evidence = { label, origin, page_url: origin + '/', expected_ids: expectedIds,
    browser_requests: [], external_requests: [], page_errors: [], passed: false };
  report.services.push(evidence);
  const context = await browser.newContext({ viewport: { width: 1440, height: 1000 }, serviceWorkers: 'block' });
  const page = await context.newPage();
  page.setDefaultTimeout(TIMEOUT);
  page.on('pageerror', error => evidence.page_errors.push(String(error)));
  page.on('request', request => {
    const url = new URL(request.url());
    if (!['http:', 'https:'].includes(url.protocol)) return;
    evidence.browser_requests.push({ method: request.method(), url: request.url(), resource_type: request.resourceType() });
    if (url.origin !== origin) evidence.external_requests.push(request.url());
  });
  try {
    const navigation = await page.goto(evidence.page_url, { waitUntil: 'networkidle', timeout: 20000 });
    assert(navigation && navigation.status() === 200, `${label}: page did not return HTTP 200`);
    await page.locator('#examplesList button').first().waitFor({ state: 'visible' });
    await page.locator('#resultsGallery .result-card').first().waitFor({ state: 'visible' });
    await page.waitForLoadState('networkidle');
    const [response] = await Promise.all([
      page.waitForResponse(response => {
        const url = new URL(response.url());
        return url.origin === origin && url.pathname === '/api/search' && response.request().method() === 'POST';
      }),
      page.locator('[data-k="5"]').click(),
    ]);
    const payload = await response.json();
    const request = response.request();
    evidence.http = { method: request.method(), url: response.url(), status: response.status(),
      content_type: request.headers()['content-type'], fields: requestFields(request),
      request_id: payload.request_id, response: payload };
    assert.equal(response.status(), 200, `${label}: search HTTP status`);
    assert.equal(payload.status, 'ready');
    assert.equal(payload.source, 'fixture');
    assert.deepEqual(Object.keys(payload).sort(), ['request_id', 'results', 'source', 'status']);
    assert.equal(typeof payload.request_id, 'string');
    assert(payload.request_id && !payload.request_id.startsWith('example-'), 'Expected a real, fresh request ID');
    assert(!seenRequestIds.has(payload.request_id), 'Providers reused a request ID');
    seenRequestIds.add(payload.request_id);
    assert.match(evidence.http.content_type || '', /^multipart\/form-data;/);
    assert.deepEqual(evidence.http.fields, { image_id: 'query-hit', k: '5' });
    assert.deepEqual(payload.results.map(hit => hit.image_id), expectedIds);
    for (const [index, hit] of payload.results.entries()) {
      assert.equal(hit.rank, index + 1);
      assert.equal(hit.cosine_score, null, 'Fixture scores must remain uncomputed');
      assert.equal(hit.thumbnail_url, manifest.get(hit.image_id).thumbnail_url);
      assert.equal(new URL(hit.thumbnail_url, origin).origin, origin);
    }
    await waitUntil(async () => (await page.locator('#requestIdText').innerText()).includes(payload.request_id),
      `${label} request ID to reach the page`);
    const cards = page.locator('#resultsGallery .result-card');
    await waitUntil(async () => JSON.stringify((await cards.locator('.result-card__id').allTextContents()).map(x => x.trim())) === JSON.stringify(expectedIds),
      `${label} DOM cards to match the real response order`);
    assert.equal(await cards.count(), expectedIds.length);
    assert.equal(await page.locator('.result-card__score').count(), 0, 'Null scores must not appear as computed values');
    evidence.dom = { request_id_text: await page.locator('#requestIdText').innerText(),
      response_status_text: await page.locator('#responseStatusText').innerText(),
      source_badge: await page.locator('#globalSourceBadge').innerText(), cards: [] };
    assert.match(evidence.dom.source_badge, /source=fixture/);
    assert.match(evidence.dom.response_status_text, /status=ready.*source=fixture/);
    for (const [index, hit] of payload.results.entries()) {
      const card = cards.nth(index);
      const image = card.locator('.result-card__img');
      await image.scrollIntoViewIfNeeded();
      let loaded;
      await waitUntil(async () => {
        loaded = await imageProperties(image);
        return loaded.complete === true && loaded.naturalWidth > 0 && loaded.naturalHeight > 0;
      }, `${label} image ${hit.image_id} to decode`);
      const domId = (await card.locator('.result-card__id').innerText()).trim();
      const domRank = (await card.locator('.result-card__rank').innerText()).trim();
      const src = await image.getAttribute('src');
      assert.equal(domId, hit.image_id);
      assert.equal(domRank, '#' + hit.rank);
      assert.equal(new URL(src, origin).href, new URL(hit.thumbnail_url, origin).href);
      assert.equal(loaded.currentSrc, new URL(hit.thumbnail_url, origin).href);
      assert.equal(loaded.naturalWidth, manifest.get(hit.image_id).width);
      assert.equal(loaded.naturalHeight, manifest.get(hit.image_id).height);
      evidence.dom.cards.push({ image_id: domId, rank_text: domRank, src, ...loaded });
    }
    await page.keyboard.press('Control+Home');
    await page.waitForLoadState('networkidle');
    for (let index = 0; index < await cards.count(); index++) {
      const box = await cards.nth(index).boundingBox();
      assert(box && box.width > 0 && box.height > 0, `${label}: card is not displayed`);
      evidence.dom.cards[index].box = box;
      if (index) {
        const previous = evidence.dom.cards[index - 1].box;
        assert(box.y >= previous.y - 2, `${label}: visual order moves backwards between rows`);
        if (Math.abs(box.y - previous.y) <= 2) assert(box.x > previous.x, `${label}: visual order is not left-to-right`);
      }
    }
    assert.deepEqual(evidence.external_requests, [], `${label}: unexpected request outside this service origin`);
    assert.deepEqual(evidence.page_errors, [], `${label}: browser JavaScript error`);
    const screenshot = path.join(outputDir, label + '-provider.png');
    await page.screenshot({ path: screenshot, fullPage: true });
    evidence.screenshot = { path: screenshot, sha256: crypto.createHash('sha256').update(fs.readFileSync(screenshot)).digest('hex') };
    evidence.passed = true;
  } finally {
    await context.close();
  }
}

async function main() {
  const args = options(process.argv.slice(2));
  fs.mkdirSync(args.outputDir, { recursive: true });
  const manifest = new Map(JSON.parse(fs.readFileSync(path.join(ROOT, 'demo/media/manifest.json'), 'utf8')).images.map(row => [row.image_id, row]));
  const report = { started_at: new Date().toISOString(), transport: 'real_chromium_ui_and_http',
    ...gitMetadata(), page_route: '/', expected_k: 5, services: [], passed: false };
  const executablePath = process.env.BROWSER_EXECUTABLE || process.env.PLAYWRIGHT_CHROMIUM_EXECUTABLE || chromium.executablePath();
  let browser;
  try {
    browser = await chromium.launch({ executablePath, headless: true,
      args: ['--disable-background-networking', '--disable-default-apps', '--no-first-run'] });
    report.chromium = { version: browser.version(), executable: executablePath };
    const seenRequestIds = new Set();
    await checkService(browser, manifest, report, 'default', args.defaultUrl, DEFAULT_IDS, args.outputDir, seenRequestIds);
    await checkService(browser, manifest, report, 'alternate', args.alternateUrl, ALTERNATE_IDS, args.outputDir, seenRequestIds);
    report.passed = true;
  } catch (error) {
    report.error = { name: error.name, message: error.message, stack: error.stack };
    throw error;
  } finally {
    report.finished_at = new Date().toISOString();
    fs.writeFileSync(path.join(args.outputDir, 'browser-provider-evidence.json'), JSON.stringify(report, null, 2) + '\n');
    if (browser) await browser.close();
  }
  console.log(`PASS: default and alternate providers match real HTTP/DOM order; evidence: ${path.join(args.outputDir, 'browser-provider-evidence.json')}`);
}

main().catch(error => { console.error(error); process.exitCode = 1; });
