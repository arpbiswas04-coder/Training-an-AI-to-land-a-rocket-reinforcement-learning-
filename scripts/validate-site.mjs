// Deployment check: only built-in Node modules; no install or build dependencies.
import { readFile, stat } from 'node:fs/promises';
import assert from 'node:assert/strict';
import path from 'node:path';
import { fileURLToPath } from 'node:url';
const root = fileURLToPath(new URL('../frontend/', import.meta.url));
const manifest = JSON.parse(await readFile(path.join(root, 'data/manifest.json'), 'utf8'));
assert.equal(manifest.schema, 1);
assert.ok(manifest.episodes.length > 0);
for (const name of ['index.html', 'styles.css', 'app.js', 'icon.svg']) assert.ok((await stat(path.join(root, name))).size > 0);
for (const episode of manifest.episodes) {
  for (const field of ['video', 'poster', 'telemetry']) {
    const target = path.resolve(root, episode[field]);
    assert.ok(target.startsWith(root), 'Asset must be inside frontend');
    assert.ok((await stat(target)).size > 0);
  }
  const samples = JSON.parse(await readFile(path.join(root, episode.telemetry), 'utf8'));
  assert.equal(samples.length, episode.steps + 1);
  assert.ok(Math.abs(samples.at(-1).total - episode.reward) < 0.001);
  assert.ok(samples.every(s => s.obs.length === 8 && s.obs.every(Number.isFinite)));
  assert.ok(samples.slice(1).every(s => [0,1,2,3].includes(s.action)));
}
const scores = manifest.episodes.map(e => e.reward);
assert.ok(Math.abs(scores.reduce((a,b)=>a+b,0)/scores.length - manifest.evaluation.mean) < 0.01);
console.log(`Validated ${scores.length} real flight recordings, telemetry, and frontend assets. Ready to deploy.`);
