import assert from 'node:assert/strict';
import { test } from 'node:test';
import { findBores } from '../src/faceted-bores.js';

function wallStrip() {
  const n = 32;
  const ring = Array.from({ length: n }, (_, i) => [Math.cos(i * 2 * Math.PI / n), Math.sin(i * 2 * Math.PI / n)]);
  const points = [0, 2].flatMap(z => ring.map(([x, y]) => [x, y, z]));
  const rims = [0, n].map(offset => ({ normal: [0, 0, 1], loops: [ring.map((_, i) => i + offset)] }));
  const walls = ring.flatMap(([x, y], a) => {
    const b = (a + 1) % n;
    const normal = [-x, -y, 0];
    return a % 2 ? [{ normal, loops: [[a, b, n + b, n + a]] }]
      : [{ normal, loops: [[a, b, n + b]] }, { normal, loops: [[a, n + b, n + a]] }];
  });
  return { points, faces: [...rims, ...walls] };
}

test('bore recognition requires the entire inward-facing wall between matching rings', () => {
  const { points, faces } = wallStrip();
  const [bore] = findBores(points, faces, 1);
  assert.equal(bore.height, 2);
  assert.ok(Math.abs(bore.radius - 1) < 0.00002);
  assert.equal(bore.walls, faces.length - 2);
  assert.deepEqual(findBores(points, faces.slice(0, -1), 1), []);
  assert.deepEqual(findBores(points, faces, -1), []);
});

test('misaligned rim vertices cannot be replaced by a cylindrical wall', () => {
  const { points, faces } = wallStrip();
  points.at(-1)[0] += 1e-6;
  assert.deepEqual(findBores(points, faces, 1), []);
});
