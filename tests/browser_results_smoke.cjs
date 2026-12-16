'use strict';

// Requires an LSH demo with project CSVs and E7's exported Copydays graph.
const { chromium } = require('playwright');
const assert = require('node:assert/strict');
const url = new URL(process.argv[2] || 'http://127.0.0.1:5055/');
assert(url.protocol === 'http:' && ['localhost', '127.0.0.1'].includes(url.hostname));

async function check(browser, width) {
  const page = await browser.newPage({ viewport: { width, height: 900 } });
  page.setDefaultTimeout(12000);
  const errors = [];
  page.on('pageerror', error => errors.push(error.message));
  page.on('response', response => { if (response.status() >= 400) errors.push(response.url()); });
  async function verify(name) {
    if (process.env.SCREEN_DIR)
      await page.screenshot({ path: process.env.SCREEN_DIR + '/' + name + '-' + width + '.png' });
    assert.equal(await page.evaluate(() => document.documentElement.scrollWidth), width, name);
  }
  await page.goto(new URL('?view=experiments', url).href);
  await page.locator('#expChart svg').waitFor();
  await verify('dashboard');
  for (let i = 1; i <= 13; i++) {
    const key = "e" + String(i).padStart(2, "0");
    await page.click('[data-experiment="' + key + '"]');
    assert((await page.locator('#expRunsTbody tr').count()) > 0);
    assert((await page.locator('#expChart svg path').count()) > 4);
    if (await page.isVisible('#expFilter')) {
      for (const value of await page.locator('#expFilter option').evaluateAll(list => list.map(opt => opt.value)))
        {
          await page.selectOption('#expFilter', value);
          assert(await page.locator('#expRunsTbody tr').count() > 0);
          assert(!/NaN|undefined|Infinity/.test(await page.innerText('#expRunsTbody')));
          assert.equal(await page.evaluate(() => document.documentElement.scrollWidth), width, key);
        }
    }
  }
  await page.click('[data-experiment="e07"]');
  await page.click('[data-view-tab="duplicates"]');
  await page.locator('#dupFilters').waitFor();
  await page.waitForFunction(() => document.getElementById('dupActiveImg').naturalWidth > 0);
  await verify('clusters');
  const before = await page.getAttribute('#dupActiveImg', 'src');
  await page.click('#dupViewport');
  assert.notEqual(before, await page.getAttribute('#dupActiveImg', 'src'));
  const cluster = await page.inputValue('#dupCluster');
  await page.click('#dupNext');
  assert.notEqual(cluster, await page.inputValue('#dupCluster'));
  await page.click('#dupPrev');
  assert.equal(cluster, await page.inputValue('#dupCluster'));
  await page.check('#dupErrors');
  assert.match(await page.textContent('#dupPairLabel'), /误匹配/);
  await page.uncheck('#dupErrors');
  if (await page.isVisible('#dupMethod')) {
    await page.selectOption('#dupMethod', 'geometry');
    await page.waitForFunction(() => document.getElementById('dupActiveImg').naturalWidth > 0 &&
      document.getElementById('dupActiveImg').src.includes('/geometry/'));
    assert.match(await page.textContent('#dupMatch'), /至少/);
    await page.check('#dupErrors');
    assert.match(await page.textContent('#dupPairLabel'), /误匹配/);
    await page.selectOption('#dupAttack', 'control_crop');
    assert.match(await page.textContent('#dupPairsList'), /没有符合/);
    await page.uncheck('#dupErrors');
    await verify('geometry');
    await page.selectOption('#dupMethod', 'union');
    assert(!await page.isChecked('#dupErrors'));
  }
  await page.selectOption('#dupAttack', 'strong');
  assert.match(await page.textContent('#dupVariantType'), /强变换/);
  await page.click('[data-view-tab="experiments"]');
  await page.locator('#expChart svg').waitFor();
  await verify('pr');
  assert.deepEqual(errors, []);
  await page.close();
  console.log('PASS', width);
}

(async () => {
  const browser = await chromium.launch({ executablePath: process.env.BROWSER_EXECUTABLE });
  try {
    for (const width of [1366, 390, 320]) await check(browser, width);
  } finally {
    await browser.close();
  }
})().catch(err => { console.error(err); process.exitCode = 1; });
