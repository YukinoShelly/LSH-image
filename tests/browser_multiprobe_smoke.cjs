'use strict';

// Use a real LSH service with examples, at least two bits per band and --measure-recall.
const assert = require('node:assert/strict');
const { chromium } = require('playwright');

const url = new URL(process.argv[2] || 'http://127.0.0.1:5055/');
assert(url.protocol === 'http:' && ['localhost', '127.0.0.1'].includes(url.hostname));
const isSearch = response => new URL(response.url()).pathname === '/api/search';

async function check(browser, width) {
  const page = await browser.newPage({ viewport: { width, height: 850 } });
  page.setDefaultTimeout(10000);
  const slider = page.locator('#probeSlider');

  async function search(action, m) {
    const [response] = await Promise.all([page.waitForResponse(isSearch), action()]);
    const result = await response.json();
    assert.equal(response.status(), 200);
    assert.equal(result.source, 'lsh');
    // Chromium can omit multipart bodies containing files from the network log.
    const body = response.request().postDataBuffer();
    if (body) assert.match(body.toString('latin1'), new RegExp('name="m"\\r\\n\\r\\n' + m + '\\r\\n'));
    await page.waitForFunction(id => document.querySelector('#requestIdText').textContent === id,
      result.request_id);
    assert.equal(await slider.inputValue(), String(m));
    assert.equal(await page.locator('#probeValue').textContent(), 'm = ' + m);
    const size = Number(await page.locator('.probe-panel').getAttribute('data-library-size'));
    assert.equal(await page.locator('#candidateCount').textContent(),
      result.candidate_count.toLocaleString('zh-CN') + ' 张');
    assert.equal(await page.locator('#candidateRate').textContent(),
      (100 * result.candidate_count / size).toFixed(1) + '%');
    assert.equal(await page.locator('#recallValue').textContent(),
      Math.round(100 * result.recall_at_100) + '%');
    assert.deepEqual(await page.locator('.result-card__id').allTextContents(),
      result.results.map(hit => hit.image_id));
    assert.equal(await page.evaluate(() => document.documentElement.scrollWidth), width);
    return result;
  }

  const initial = await search(() => page.goto(url.href), 0);
  const middle = await search(() => slider.press('ArrowRight'), 1);
  const box = await slider.boundingBox();
  const end = await search(() => page.mouse.click(box.x + box.width - 4, box.y + box.height / 2), 2);
  for (const key of ['candidate_count', 'recall_at_100']) {
    assert(initial[key] <= middle[key] && middle[key] <= end[key]);
  }
  const one = await search(() => page.click('[data-k="1"]'), 2);
  assert.deepEqual(one.results, end.results.slice(0, 1));
  assert.equal(one.candidate_count, end.candidate_count);
  assert.equal(one.recall_at_100, end.recall_at_100);

  const jpeg = await page.locator('#queryPreviewImg').getAttribute('src');
  const sample = await page.request.get(new URL(jpeg, url.href).href);
  const buffer = await sample.body();
  const upload = await search(() => page.setInputFiles('#fileInput', {
    name: 'query.jpg', mimeType: 'image/jpeg', buffer
  }), 2);
  assert.equal(upload.candidate_count, end.candidate_count);
  assert.deepEqual(upload.results, one.results);

  // Hold the m=1 response until the next request has rendered m=0.
  let release;
  const gate = new Promise(resolve => { release = resolve; });
  await page.route('**/api/search', async route => {
    const response = await route.fetch();
    await gate;
    await route.fulfill({ response });
  }, { times: 1 });
  const [slow] = await Promise.all([page.waitForRequest(isSearch), slider.press('ArrowLeft')]);
  const latest = await search(() => slider.press('Home'), 0);
  const delivered = page.waitForResponse(response => response.request() === slow);
  release();
  await (await delivered).finished();
  await page.evaluate(() => new Promise(resolve => requestAnimationFrame(() => requestAnimationFrame(resolve))));
  assert.equal(await page.locator('#requestIdText').textContent(), latest.request_id);
  assert.equal(latest.candidate_count, initial.candidate_count);

  await page.route('**/api/search', route => route.abort(), { times: 1 });
  await slider.press('End');
  await page.locator('#stateError').waitFor();
  assert.equal(await page.locator('#candidateCount').textContent(), '—');
  const retry = await search(() => page.click('#btnRetrySearch'), 2);
  assert.equal(retry.candidate_count, end.candidate_count);
  await page.close();
  console.log('PASS:', width, 'px, candidate counts', initial.candidate_count,
    middle.candidate_count, end.candidate_count);
}

(async () => {
  const browser = await chromium.launch({ executablePath: process.env.BROWSER_EXECUTABLE });
  try {
    for (const width of [1366, 670, 390]) await check(browser, width);
  } finally {
    await browser.close();
  }
})().catch(error => { console.error(error); process.exitCode = 1; });
