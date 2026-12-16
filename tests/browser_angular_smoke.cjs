'use strict';

// The gallery demo must have --measure-recall enabled.
const { chromium } = require('playwright');
const assert = require('node:assert/strict');
const url = new URL(process.argv[2] || 'http://127.0.0.1:5056/');
assert(url.protocol === 'http:' && ['127.0.0.1','localhost','[::1]'].includes(url.hostname));
url.searchParams.set('mode', 'angular');
url.searchParams.set('k', '10');

async function check(browser, width) {
  const page = await browser.newPage({viewport: {width, height: 900}});
  page.setDefaultTimeout(15000);
  const errors = [];
  page.on('pageerror', err => errors.push(err.message));
  async function query(action, angular) {
    const [reply] = await Promise.all([
      page.waitForResponse(res => new URL(res.url()).pathname === '/api/search'), action()
    ]);
    assert.equal(reply.status(), 200);
    const data = await reply.json();
    await page.waitForFunction(id => document.querySelector('#requestIdText').textContent === id, data.request_id);
    assert.equal(await page.isVisible('#probeSlider'), !angular);
    assert.equal(await page.isVisible('#scanSetting'), angular);
    assert.equal(await page.textContent('#candidateCount'), data.candidate_count.toLocaleString('zh-CN') + ' 张');
    assert.equal(await page.textContent('#rateLabel'), angular ? '精排比例' : '候选率');
    if (angular) {
      assert.equal(await page.textContent('#signatureCount'), data.signature_scan.count.toLocaleString('zh-CN'));
      assert.equal(data.signature_scan.count, Number(await page.getAttribute('.probe-panel','data-library-size')));
      assert.equal(await page.textContent('#candidateRate'),
        (100*data.candidate_count/data.signature_scan.count).toFixed(1) + '%');
    } else assert.equal(data.signature_scan, undefined);
    assert.deepEqual(await page.locator('.result-card__id').allTextContents(), data.results.map(hit => hit.image_id));
    assert.equal(await page.evaluate(() => document.documentElement.scrollWidth), width);
    return data;
  }
  const first = await query(() => page.goto(url.href), true);
  assert(first.results.length > 0);
  if (process.env.SCREEN_DIR) {
    await page.screenshot({path: process.env.SCREEN_DIR + '/angular-' + width + '.png'});
  }
  const one = await query(() => page.click('[data-k="1"]'), true);
  assert.deepEqual(one.results, first.results.slice(0,1));
  assert.equal(first.candidate_count, one.candidate_count);
  await query(() => page.click('[data-mode="bands"]'), false);
  await query(() => page.locator('#probeSlider').press('End'), false);
  const back = await query(() => page.click('[data-mode="angular"]'), true);
  assert.deepEqual(back.results, one.results);
  const img = await page.request.get(new URL(await page.getAttribute('#queryPreviewImg','src'),url).href);
  const buffer = await img.body();
  const file = await query(() => page.setInputFiles('#fileInput',{name:'q.jpg',mimeType:'image/jpeg',buffer}), true);
  assert.deepEqual(file.results, one.results);
  await page.route('**/api/search', route => route.abort(), {times:1});
  await page.click('[data-k="5"]');
  await page.locator('#stateError').waitFor();
  assert.equal(await page.textContent('#signatureCount'), '—');
  const retry = await query(() => page.click('#btnRetrySearch'), true);
  assert.deepEqual(retry.results, first.results.slice(0,5));
  assert.deepEqual(errors, []);
  console.log('PASS', width, first.signature_scan.count, first.candidate_count, first.recall_at_100);
  await page.close();
}

(async () => {
  const browser = await chromium.launch({executablePath:process.env.BROWSER_EXECUTABLE});
  try {
    for (const w of [1366,670,390,320]) await check(browser,w);
  } finally {
    await browser.close();
  }
})().catch(err => { console.error(err); process.exitCode=1; });
