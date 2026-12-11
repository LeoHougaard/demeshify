import assert from 'node:assert/strict';
import { test } from 'node:test';
import { circle, profileSegments } from '../src/prism-profile.js';

test('co-circular wall and bevel edges stay straight in either winding', () => {
  const rim = Array.from({ length: 48 }, (_, i) => {
    const angle = (i + (i % 2) * 0.4) * Math.PI / 24;
    return [Math.cos(angle), Math.sin(angle)];
  });
  for (const loop of [rim, rim.toReversed(), [...rim.slice(1), rim[0]]]) {
    assert.equal(circle(loop, 1e-6), null);
    const segments = profileSegments(loop, 1e-6);
    assert.equal(segments.length, loop.length);
    assert.ok(segments.every(segment => !segment.mid));
  }
});

test('a circular rim with one uneven sample still fits as a circle', () => {
  const rim = Array.from({ length: 48 }, (_, i) => {
    const angle = (i === 1 ? 1.4 : i) * Math.PI / 24;
    return [Math.cos(angle), Math.sin(angle)];
  });
  assert.ok(Math.abs(circle(rim, 1e-6).radius - 1) < 1e-10);
});
