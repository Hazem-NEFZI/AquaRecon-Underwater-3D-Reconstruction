// Headless browser check of AquaRecon.html (optional; needs Node.js and Playwright with Chromium).
//   npm install playwright && npx playwright install chromium
//   node tests/viewer_check.js AquaRecon.html [screenshot-folder]
// Exercises every run, geometry layer and colour mode, the camera toggle, reset, distance
// measurement and the phone-width layout, and fails on any browser console error.
const { chromium } = require('playwright');
const assert = require('assert');
const path = require('path');

(async () => {
  const file = path.resolve(process.argv[2] || 'AquaRecon.html');
  const shots = process.argv[3];
  const browser = await chromium.launch();
  const page = await browser.newPage({ viewport: { width: 1400, height: 1000 } });
  const errors = [];
  page.on('console', m => { if (m.type() === 'error') errors.push(m.text()); });
  page.on('pageerror', e => errors.push(String(e)));
  await page.goto('file://' + file);
  await page.waitForFunction(() => window.Plotly && document.querySelector('#plot .main-svg'), null, { timeout: 120000 });
  const keys = await page.evaluate(() => Object.keys(DATA));
  assert(keys.length > 0, 'viewer contains no runs');
  let combos = 0;
  for (const key of keys) {
    const [scene, variant] = key.split('/');
    for (const layer of ['dense', 'sparse', 'ai_posed', 'ai_images']) {
      const available = await page.evaluate(([k, l]) => Boolean(DATA[k][l]), [key, layer]);
      for (const color of ['rgb', 'error', 'angle', 'track']) {
        await page.selectOption('#scene', scene);
        await page.selectOption('#variant', variant);
        await page.selectOption('#layer', layer);
        await page.selectOption('#color', color);
        const s = await page.evaluate(() => {
          const t = document.getElementById('plot').data[0];
          return { layer: document.getElementById('layer').value, n: t.x.length,
                   numeric: Array.isArray(t.marker.color) && typeof t.marker.color[0] === 'number' };
        });
        const shown = layer !== 'sparse' && !available ? 'sparse' : layer;
        assert.strictEqual(s.layer, shown, `${key}: layer ${layer} not handled`);
        assert(s.n > 0, `${key}/${layer}: empty cloud`);
        assert.strictEqual(s.numeric, shown === 'sparse' && color !== 'rgb', `${key}/${layer}/${color}: wrong colouring`);
        combos++;
      }
    }
  }
  await page.selectOption('#layer', 'sparse');
  await page.selectOption('#color', 'rgb');
  const before = await page.evaluate(() => document.getElementById('plot').data.length);
  await page.click('#cams');
  const after = await page.evaluate(() => document.getElementById('plot').data.length);
  assert(after > before, 'camera toggle did not add traces');
  await page.click('#reset');
  const measured = await page.evaluate(() => {
    const gd = document.getElementById('plot');
    const t = gd.data[0];
    const pt = i => ({ curveNumber: 0, x: t.x[i], y: t.y[i], z: t.z[i] });
    gd.emit('plotly_click', { points: [pt(0)] });
    gd.emit('plotly_click', { points: [pt(1)] });
    return document.getElementById('measurement').textContent;
  });
  assert(/^Separation: \d+\.\d{4} arbitrary units$/.test(measured), `measurement: ${measured}`);
  const rows = await page.evaluate(() => document.querySelectorAll('#benchmark tr').length);
  assert.strictEqual(rows, keys.length, 'benchmark table rows');
  if (shots) await page.screenshot({ path: path.join(shots, 'viewer_desktop.png'), fullPage: true });
  await page.setViewportSize({ width: 390, height: 844 });
  await page.waitForTimeout(300);
  const overflow = await page.evaluate(() => document.documentElement.scrollWidth - window.innerWidth);
  assert(overflow <= 0, `horizontal overflow at phone width: ${overflow}px`);
  if (shots) await page.screenshot({ path: path.join(shots, 'viewer_phone.png') });
  assert.deepStrictEqual(errors, [], 'browser console errors');
  console.log(`PASS: ${keys.length} runs, ${combos} layer/colour combinations, camera toggle, reset, ` +
              `measurement, benchmark table and phone layout; no console errors.`);
  await browser.close();
})().catch(e => { console.error('FAIL:', e.message); process.exit(1); });
