import { indexSolid } from './mesh-bodies.js';
import { mergePlanar } from './merge-planar.js';

const dot = (a, b) => a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
const difference = (a, b) => a.map((x, i) => x - b[i]);

// A sequence of shallow turns around a boundary can describe a sampled arc,
// even when every panel of its extrusion consists of two coplanar triangles.
function hasRoundedBoundary(loop, points, normal) {
  const turns = loop.map((vertex, i) => {
    const a = points[loop[(i + loop.length - 1) % loop.length]];
    const b = points[vertex], c = points[loop[(i + 1) % loop.length]];
    const u = difference(b, a), v = difference(c, b);
    const cross = [u[1] * v[2] - u[2] * v[1], u[2] * v[0] - u[0] * v[2], u[0] * v[1] - u[1] * v[0]];
    return Math.atan2(dot(normal, cross), dot(u, v));
  });
  for (let i = 0; i < turns.length; i++) {
    const a = turns[i], b = turns[(i + 1) % turns.length], c = turns[(i + 2) % turns.length];
    if (a * b <= 0) continue;
    if (Math.max(Math.abs(a), Math.abs(b)) <= Math.PI / 4 + 1e-6) return true;
    if (b * c > 0 && Math.max(Math.abs(a), Math.abs(b), Math.abs(c)) < Math.PI / 2 - 1e-6) return true;
  }
  return false;
}

export function recognizePolyhedron(mesh) {
  if (mesh.coordinates.length / 9 > 2000) return null;
  // Detect a gently bending strip as soon as two adjacent triangles establish it.
  const indexed = indexSolid(mesh, (a, b) => {
    const alignment = dot(a, b);
    return alignment >= 1 - 2e-8 || alignment < Math.cos(Math.PI / 12);
  });
  if (!indexed || indexed.volume <= 0) return null;
  const { points, triangles, normals, volume } = indexed;
  const regions = mergePlanar(points, triangles, normals);
  const edges = new Map(), vertices = new Set();
  const shallowNeighbors = new Set();
  for (const region of regions) {
    const [loop] = region.loops;
    // Every output face must have a verified multi-triangle support plane.
    if (region.origin === undefined || region.loops.length !== 1 || loop.length < 4
        || hasRoundedBoundary(loop, points, region.normal)) return null;
    for (let i = 0; i < loop.length; i++) {
      const a = loop[i], b = loop[(i + 1) % loop.length];
      vertices.add(a);
      const key = a < b ? `${a}:${b}` : `${b}:${a}`;
      const previous = edges.get(key);
      if (!previous) {
        edges.set(key, region);
        continue;
      }
      const alignment = dot(previous.normal, region.normal);
      if (alignment >= Math.cos(Math.PI / 6)) {
        // Leave even a short band of smooth panels to the curved-surface fitter.
        if (shallowNeighbors.has(previous) || shallowNeighbors.has(region)) return null;
        shallowNeighbors.add(previous);
        shallowNeighbors.add(region);
      }
    }
  }
  return { mesh, points, regions, volume, maxVolumeErrorPercent: 0.001, maxDeviation: 2e-5,
    planarTopology: { faces: regions.length, vertices: vertices.size, edges: edges.size } };
}

export function constructPolyhedron(kernel, { points, regions }) {
  const faces = regions.map(({ loops: [loop], normal, origin }) => {
    // STL float rounding can move opposite corners of a plane a few microns apart.
    const vertices = loop.map(id => {
      const p = points[id];
      const distance = dot(difference(p, points[origin]), normal);
      return { x: p[0] - distance * normal[0], y: p[1] - distance * normal[1],
        z: p[2] - distance * normal[2] };
    });
    const edges = vertices.map((a, i) => kernel.makeLineEdge(a, vertices[(i + 1) % vertices.length]));
    return kernel.makeFace(kernel.makeWire(edges));
  });
  return kernel.sewAndSolidify(faces, 1e-5);
}
