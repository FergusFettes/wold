// node check.mjs: tests the model embedded in index.html.
import fs from 'node:fs';
import assert from 'node:assert/strict';
const html = fs.readFileSync(new URL('./index.html', import.meta.url), 'utf8');
const Hill = new Function(html.match(/<script id="model">([\s\S]*?)<\/script>/)[1] + ';return Hill')();
const p = Hill.P, k1 = Hill.lateRate(p), names = ['near', 'far'], xs = [p.nearX, p.farX];

// Independent answer: eigenfunction series with the cos^2 pulse projected in closed form.
function series(centre, t) {
  let V = 0;
  for (let m = 0; m < 400; m++) {
    const q = (m + .5) * Math.PI / p.L, a = q * p.half;
    const proj = Math.sin(q * centre) * Math.sin(a) / a / (1 - (a / Math.PI) ** 2);
    V += 2 * p.V0 / (p.L * q) * proj * Math.exp(-Hill.D(p) * q * q * t);
  }
  return V;
}
const sims = xs.map(x => Hill.run(p, Hill.pulse(p, x, 200)));
sims.forEach((s, i) => {
  const bal = Math.max(...s.V.map((v, j) => Math.abs(v + s.cum[j] - p.V0))) / p.V0;
  assert(bal < 1e-10); console.log(names[i], 'max water balance error, fraction of total', bal.toExponential(1));
  assert(s.h.every(h => h.every(v => v > -1e-9)));
});
console.log('late rate /day', k1.toFixed(5));

const n = 200, sine = Float64Array.from({length: n}, (_, i) => 0.1 * Math.sin(Math.PI * (i + .5) / (2 * n)));
const m = Hill.run(p, sine), got = -Math.log(m.V[200] / m.V[0]) / 10;
assert(Math.abs(got / k1 - 1) < 1e-4); console.log('sine mode decay /day', got.toFixed(6), 'exact', k1.toFixed(6));

for (const [i, x] of xs.entries()) {
  const exact = p.V0 - series(x, 1); let prev;
  for (const c of [50, 100, 200, 400]) {
    const e = Math.abs(Hill.run(p, Hill.pulse(p, x, c), {days: 1, dt: 2 / c, every: 1}).cum.at(-1) - exact);
    console.log(names[i], 'cells', c, 'day-1 error L/m', (e * 1000).toExponential(2), prev ? 'order ' + Math.log2(prev / e).toFixed(2) : '');
    if (prev) assert(e < prev / 3); prev = e;
  }
  const e = Math.abs(sims[i].cum[20] - exact); assert(e < 1e-5);
  console.log(names[i], 'day-1 exact L/m', (exact * 1000).toFixed(3), 'page grid', (sims[i].cum[20] * 1000).toFixed(3));
}
console.log('one store day-1 L/m', (1000 * Hill.oneStore(p, p.V0, 1)).toFixed(3));
for (const w of [5, 10, 12, 15, 20, 25, 30]) console.log('two stores, near zone', w, 'm:', sims.map(s => {
  const a = Hill.nearVolume(p, s.h[0], w); return (1000 * Hill.twoStore(p, a, s.V[0] - a, w, 1).cum[100]).toFixed(2);
}).join(' / '));
for (const t of [0, 1, 2, 5, 10, 15, 20, 30]) console.log('day', t, 'next 24 h true/one/two(15 m):', sims.map(s => {
  const j = t * 20, a = Hill.nearVolume(p, s.h[j], 15);
  return [s.cum[j + 20] - s.cum[j], Hill.oneStore(p, s.V[j], 1), Hill.twoStore(p, a, s.V[j] - a, 15, 1).cum[100]].map(v => (v * 1000).toFixed(2)).join('/');
}).join('   '), ' Q/V over late rate', sims.map(s => (s.Q[t * 20] / s.V[t * 20] / k1).toFixed(3)).join(' '));
console.log('all checks passed');
