import assert from 'node:assert/strict';
import { test } from 'node:test';
import { indexSolid, splitSeparatedBodies } from '../src/mesh-bodies.js';
import { recognizePolyhedron } from '../src/polyhedron.js';

// A tapered, capped polygon exercises both planar faces and coarse round walls.
function taperedPolygon(ring) {
  const bottom = ring.map(([x, y]) => [x, y, 0]);
  const top = ring.map(([x, y]) => [0.75 * x, 0.75 * y, 3]);
  const faces = [];
  for (let i = 1; i < ring.length - 1; i++) {
    faces.push([bottom[0], bottom[i + 1], bottom[i]], [top[0], top[i], top[i + 1]]);
  }
  for (let i = 0; i < ring.length; i++) {
    const j = (i + 1) % ring.length;
    faces.push([bottom[i], bottom[j], top[j]], [bottom[i], top[j], top[i]]);
  }
  return { coordinates: Float64Array.from(faces.flat(2)), min: [-1, -1, 0] };
}

test('recovers a closed tapered block as six support planes', () => {
  const mesh = taperedPolygon([[-1, -1], [1, -1], [1, 1], [-1, 1]]);
  assert.deepEqual(recognizePolyhedron(mesh)?.planarTopology, { faces: 6, vertices: 8, edges: 12 });
  assert.equal(recognizePolyhedron({ ...mesh, coordinates: mesh.coordinates.subarray(9) }), null);
});

test('leaves coarsely and finely sampled curved walls to the curved-surface fitter', () => {
  for (const count of [5, 6, 8, 12, 64]) {
    const ring = Array.from({ length: count }, (_, i) => {
      const angle = 2 * Math.PI * i / count;
      return [Math.cos(angle), Math.sin(angle)];
    });
    assert.equal(recognizePolyhedron(taperedPolygon(ring)), null);
  }
});

test('exact vertex indexing separates bodies and preserves small cracks', () => {
  const { coordinates, min } = taperedPolygon([[-1, -1], [1, -1], [1, 1], [-1, 1]]);
  const translated = coordinates.map((value, i) => i % 3 === 0 ? value + 3 : value);
  const bodies = splitSeparatedBodies({
    coordinates: Float64Array.from([...coordinates, ...translated]), diagonal: 8, factor: 1,
  });
  assert.deepEqual(bodies.map(body => body.coordinates), [coordinates, translated]);

  coordinates[0] += 1e-12;
  assert.equal(indexSolid({ coordinates, min }), null);
});
