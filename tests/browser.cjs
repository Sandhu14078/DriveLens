// Optional Chromium workflow check. Requires playwright-core and installed Chrome or Edge.
const { chromium } = require('playwright-core');
const assert = require('node:assert/strict');
const path = require('node:path');
const { pathToFileURL } = require('node:url');
const { execFileSync } = require('node:child_process');

async function test(page) {
  const root = path.resolve(__dirname, '..');
  const errors = [];
  page.on('pageerror', (e) => errors.push(e.message));
  await page.goto(pathToFileURL(path.join(root, 'index.html')).href);
  page.setDefaultTimeout(5000);
  const text = (id) => page.locator('#' + id).innerText();
  const visible = (id) => page.locator('#' + id).isVisible();
  const money = (s) => Number(s.replace(/[^0-9.]/g, ''));
  const capture = async (name) => {
    if (process.env.SCREEN_DIR)
      await page.screenshot({ path: path.join(process.env.SCREEN_DIR, name + '.png'), fullPage: true });
  };
  const scenarios = await page.evaluate(() => {
    const rows = [...data.cases];
    for (const [key, edges] of Object.entries(cuts)) {
      for (const edge of edges) for (const v of [edge, edge + 1]) rows.push({ ...rows[1], [key]: v });
    }
    for (const [key, values] of Object.entries(data.fields)) {
      for (const v of values) rows.push({ ...rows[0], [key]: v });
    }
    return rows.map((p) => ({ p, ...predict(p) }));
  });
  const python =
    process.env.PYTHON ||
    path.join(root, '.venv', process.platform === 'win32' ? 'Scripts/python.exe' : 'bin/python');
  const command =
    'import json,sys,pandas as pd; from drivelens.predict import score; print(score(pd.DataFrame(json.load(sys.stdin)), tuned=True).filter(regex=" annual EUR$").to_json(orient="values",double_precision=15))';
  const appOnly = process.argv.includes('--app-only');
  const predictWithPython = (rows) =>
    JSON.parse(
      execFileSync(python, ['-c', command], {
        input: JSON.stringify(rows),
        cwd: root,
        encoding: 'utf8',
      }),
    );
  for (const { prices } of scenarios) {
    assert.equal(prices.length, 4);
    assert.ok(prices.every((x) => Number.isFinite(x) && x > 0));
  }
  if (!appOnly) {
    const expected = predictWithPython(scenarios.map((row) => row.p));
    scenarios.forEach(({ prices }, i) =>
      prices.forEach((price, j) => {
        assert.ok(
          Math.abs(price - expected[i][j]) < 0.005,
          'Python mismatch at row ' + i + ', model ' + j,
        );
      }),
    );
    console.log('Python parity on', scenarios.length, 'profiles and all four pricing models');
  }
  // The driver interface has its own labels and shortcuts but must use the same model.
  const checkPersonal = async () => {
    const s = await page.evaluate(() => ({ p: asPolicy(personal), view: estimate(personal) }));
    const expected = appOnly ? s.view.annual : predictWithPython([s.p])[0][0];
    assert.ok(Math.abs(money(await text('cost')) - expected * s.p.Exposure) < 0.0051);
    assert.ok(Math.abs(money(await text('monthValue')) - expected / 12) < 0.0051);
    assert.equal(await text('probability'), (s.view.probability * 100).toFixed(2) + '%');
  };
  assert.ok(await visible('estimator'));
  await checkPersonal();
  assert.equal(money(await text('cost')), 905.31);
  await capture('estimator');
  await page.click('#help');
  assert.ok(await visible('popup'));
  await page.keyboard.press('Escape');
  await page.click('#saveBtn');
  await page.click('#saveBtn');
  assert.equal(await text('countSaved'), '1');
  await page.fill('#age', '17');
  assert.equal(await text('cost'), '—');
  assert.ok(await page.isDisabled('#detailsBtn'));
  await page.fill('#age', '44');
  await page.click('[data-key="months"][data-value="6"]');
  await page.click('#customScore');
  await page.fill('#rating', '62');
  await page.click('#nextStep');
  await page.fill('#carAge', '6');
  await page.click('[data-value="Diesel"]');
  await page.selectOption('#power', '10');
  await page.click('#nextStep');
  await page.selectOption('#region', 'R11');
  await page.selectOption('#areaType', 'F');
  await checkPersonal();
  await page.selectOption('#region', 'R94');
  assert.equal(await page.inputValue('#areaType'), 'C');
  await page.click('#nextStep');
  assert.ok((await text('popupBody')).includes('Training adjustment'));
  if (process.env.SCREEN_DIR)
    await page.pdf({
      path: path.join(process.env.SCREEN_DIR, 'estimate.pdf'),
      format: 'A4',
      margin: { top: '15mm', bottom: '15mm', left: '15mm', right: '15mm' },
    });
  await page.click('#popSave');
  assert.equal(await page.locator('#savedList .panel').count(), 2);
  assert.equal(await page.locator('#savedList .panel').first().locator('.changed').count(), 0);
  assert.ok((await page.locator('#savedList .panel').last().locator('.changed').count()) > 0);
  await capture('compare');
  await page.locator('#savedList .panel').last().getByText('Edit a copy', { exact: true }).click();
  assert.equal(await page.inputValue('#rating'), '62');
  await page.click('#defaults');
  const liveValue = await text('cost');
  await page.click('#assumptions button');
  assert.equal(await page.inputValue('#preset'), 'personal');
  assert.ok(!(await visible('reveal')));
  assert.ok((await text('term')).startsWith(liveValue));
  await page.click('#compareTab');
  await page.locator('#savedList .panel').first().getByText('Remove').click();
  assert.equal(await text('countSaved'), '1');
  assert.equal(await page.locator('#savedList .changed').count(), 0);
  await page.click('#editMore');
  await page.click('[data-key="months"][data-value="12"]');
  await page.click('#saveBtn');
  await page.click('[data-key="months"][data-value="3"]');
  await page.click('#saveBtn');
  await page.fill('#age', '39');
  await page.click('#detailsBtn');
  await page.click('#popSave');
  assert.equal(await text('countSaved'), '3');
  assert.ok((await text('compareStatus')).includes('Remove one'));
  assert.equal(await page.locator('#savedList .changed').count(), 2);
  await capture('three');
  await page.click('#home');
  await page.click('#startOver');
  await page.click('#guidedDemo');
  assert.ok(await visible('guide'));
  await page.click('#finish');
  await page.click('#labTab');

  for (const i of [0, 2, 1]) {
    await page.selectOption('#preset', String(i));
    assert.equal(money(await text('annual')), Number(scenarios[i].prices[0].toFixed(2)));
    assert.ok(!(await visible('observed')));
    await page.click('#reveal');
    assert.ok(await visible('observed'));
    assert.ok((await text('observed')).includes(i === 1 ? '9,742.00' : '0.00'));
  }
  await capture('policy');
  const before = money(await text('annual'));
  await page.fill('#BonusMalus', '100');
  for (const id of ['output', 'reveal', 'observed']) assert.ok(!(await visible(id)));
  await page.click('.primary');
  const after = money(await text('annual'));
  assert.equal(before, 191.68);
  assert.equal(after, 925.61);
  assert.ok(!(await visible('reveal')));
  assert.equal(await page.locator('#observed').textContent(), '');
  await page.fill('#Exposure', '0.5');
  await page.click('.primary');
  assert.equal(money(await text('annual')), after);
  assert.ok(Math.abs(money((await text('term')).split(' expected')[0]) - after / 2) < 0.011);
  assert.equal(await page.locator('#factors tr').count(), 2);
  assert.ok(
    await page.evaluate(
      () =>
        Math.abs(
          predict(inputs()).prices[0] / predict(data.cases[1]).prices[0] -
            ((predict(inputs()).frequency / predict(data.cases[1]).frequency) *
              predict(inputs()).severity) /
              predict(data.cases[1]).severity,
        ) < 1e-9,
    ),
  );
  await capture('edit');
  await page.click('#toBands');
  assert.equal(await page.locator('#rows tr').count(), 6);
  assert.equal(await page.locator('#intervals tr').count(), 3);
  assert.equal(await page.locator('#groups tr.active').count(), 1);
  await capture('bands');
  for (const [model, groups] of [
    ['Portfolio mean', 1],
    ['Linear regression', 9],
    ['Direct Tweedie', 10],
    ['XGBoost x Gamma', 10],
    ['CV XGBoost x Gamma', 10],
    ['Poisson x Gamma', 10],
  ]) {
    await page.selectOption('#bandModel', model);
    assert.equal(await page.locator('#groups tr').count(), groups);
    assert.equal(await page.locator('#plot .bar').count(), 2 * groups);
  }
  await page.click('#study');
  assert.equal(await page.locator('#cv tr').count(), 12);
  assert.equal(await page.locator('#counts tr').count(), 2);
  assert.equal(await page.locator('#amounts tr').count(), 3);
  assert.ok((await text('tail')).includes('38.0%'));
  await page.click('#toScores');
  assert.ok(await visible('validation'));
  await page.click('#sim');
  await page.fill('#DrivAge', '17');
  await page.click('.primary');
  assert.ok(!(await visible('output')));
  await page.click('#reset');
  assert.equal(money(await text('annual')), before);
  assert.ok(await visible('reveal'));
  await page.click('#demo');
  await page.click('#next');
  assert.ok((await text('prompt')).includes('9,742.00'));
  await page.click('#next');
  assert.ok(!(await text('prompt')).includes('9,742.00'));
  assert.ok(!(await visible('observed')));
  assert.equal(money(await text('annual')), after);
  await page.click('#next');
  assert.equal(await page.inputValue('#Exposure'), '0.5');
  await page.click('#next');
  assert.ok(await visible('sampling'));
  assert.ok((await text('sampling')).includes('Group 10'));
  await page.click('#sim');
  await page.click('#reset');
  await page.setViewportSize({ width: 375, height: 812 });
  for (const id of ['sim', 'valid', 'study']) {
    await page.click('#' + id);
    assert.ok(
      await page.evaluate(() => document.documentElement.scrollWidth <= innerWidth),
      id + ' overflows',
    );
    await capture('mobile-' + id);
  }
  for (const id of ['estTab', 'compareTab', 'labTab']) {
    await page.click('#' + id);
    assert.ok(
      await page.evaluate(() => document.documentElement.scrollWidth <= innerWidth),
      id + ' overflows',
    );
    await capture('mobile-' + id);
  }
  await page.click('#estTab');
  await page.click('#mobileTotal');
  await page.click('#detailsBtn');
  assert.ok(await visible('popup'));
  await page.keyboard.press('Escape');
  await page.reload();
  assert.ok(!(await visible('countSaved')));
  assert.deepEqual(errors, []);
  console.log('Preset, reveal, edit, term, validation, calibration, reset and mobile checks passed.');
}

(async () => {
  const browser = await chromium.launch({
    channel: process.env.BROWSER_CHANNEL || 'chrome',
    headless: true,
  });
  try {
    await test(await browser.newPage({ viewport: { width: 1280, height: 900 }, offline: true }));
  } finally {
    await browser.close();
  }
})().catch((e) => {
  console.error(e);
  process.exitCode = 1;
});
