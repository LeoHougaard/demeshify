// Preserve exact STL coordinate equality without formatting every vertex as a string.
function vertexIndex() {
  const byX = new Map();
  return (x, y, z, value) => {
    let byY = byX.get(x);
    if (!byY) {
      byY = new Map();
      byX.set(x, byY);
    }
    let byZ = byY.get(y);
    if (!byZ) {
      byZ = new Map();
      byY.set(y, byZ);
    }
    const previous = byZ.get(z);
    if (previous !== undefined) return previous;
    byZ.set(z, value);
    return value;
  };
}

// Only disjoint bounds prove that independent shells cannot intersect or form a cavity.
export function splitSeparatedBodies(mesh) {
  const { coordinates, diagonal } = mesh;
  const parents = Int32Array.from({ length: coordinates.length / 9 }, (_, index) => index);
  function root(index) {
    while (index !== parents[index]) {
      parents[index] = parents[parents[index]];
      index = parents[index];
    }
    return index;
  }

  const incident = vertexIndex();
  for (let i = 0; i < coordinates.length; i += 3) {
    const triangle = Math.floor(i / 9);
    const previous = incident(coordinates[i], coordinates[i + 1], coordinates[i + 2], triangle);
    if (previous !== triangle) parents[root(triangle)] = root(previous);
  }
  const groups = new Map();
  for (let triangle = 0; triangle < parents.length; triangle++) {
    const id = root(triangle);
    if (!groups.has(id)) groups.set(id, []);
    groups.get(id).push(triangle);
    if (groups.size > 32) return null;
  }
  if (groups.size === 1) return [mesh];

  const margin = Math.max(1e-7, diagonal * 1e-8);
  const bodies = [];
  for (const triangles of groups.values()) {
    const part = new Float64Array(triangles.length * 9);
    const min = [Infinity, Infinity, Infinity], max = [-Infinity, -Infinity, -Infinity];
    triangles.forEach((triangle, index) => {
      const vertices = coordinates.subarray(triangle * 9, triangle * 9 + 9);
      part.set(vertices, index * 9);
      for (let i = 0; i < 9; i++) {
        const axis = i % 3;
        min[axis] = Math.min(min[axis], vertices[i]);
        max[axis] = Math.max(max[axis], vertices[i]);
      }
    });
    const overlaps = bodies.some(body => !min.some((value, axis) =>
      value - body.max[axis] > margin || body.min[axis] - max[axis] > margin));
    if (overlaps) return null;
    bodies.push({ coordinates: part, min, max, factor: mesh.factor,
      diagonal: Math.hypot(...max.map((value, axis) => value - min[axis])) });
  }
  return bodies;
}

const subtract = (a, b) => a.map((value, i) => value - b[i]);
const dot = (a, b) => a.reduce((sum, value, i) => sum + value * b[i], 0);
const cross = (a, b) => [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]];

export function indexSolid(mesh, acceptsJoint) {
  const triangles = [], points = [], normals = [], edges = new Map();
  const vertexId = vertexIndex();
  let volume = 0, area = 0;
  for (let offset = 0; offset < mesh.coordinates.length; offset += 9) {
    const vertices = [0, 3, 6].map(i => Array.from(mesh.coordinates.subarray(offset + i, offset + i + 3)));
    const normal = cross(subtract(vertices[1], vertices[0]), subtract(vertices[2], vertices[0]));
    const length = Math.hypot(...normal);
    if (!length) return null;
    normals.push(normal.map(value => value / length));
    area += length / 2;
    volume += dot(subtract(vertices[0], mesh.min), normal) / 6;
    const triangle = vertices.map(point => {
      const id = vertexId(point[0], point[1], point[2], points.length);
      if (id === points.length) points.push(point);
      return id;
    });
    for (let i = 0; i < 3; i++) {
      const a = triangle[i], b = triangle[(i + 1) % 3];
      const key = a < b ? `${a}:${b}` : `${b}:${a}`;
      // An unmatched directed edge stores its incident triangle (one-based, signed).
      const incident = edges.get(key);
      if (incident === undefined) {
        edges.set(key, (a < b ? 1 : -1) * (triangles.length + 1));
      } else {
        if (incident === 0 || (incident > 0) === (a < b)) return null;
        if (acceptsJoint && !acceptsJoint(normals[Math.abs(incident) - 1], normals[triangles.length])) return null;
        edges.set(key, 0);
      }
    }
    triangles.push(triangle);
  }
  if (!Math.abs(volume) || 2 * edges.size !== 3 * triangles.length) return null;

  return { points, triangles, normals, volume, area, edgeCount: edges.size };
}
