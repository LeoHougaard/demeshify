import { BooleanOp } from 'occt-wasm';
import { circle, readStl } from './prism-profile.js';
import { meshAgreement } from './mesh-agreement.js';
import { sampleSolidEdges } from './step-edges.js';

const faceKey = vertices => [...vertices].sort((a, b) => a - b).join(',');
const epsilon = 1e-5;

// The two rim polygons must bound a complete strip of rectangular panels.
// A panel may have kept its STL diagonal during planar recovery.
function boreBetween(points, panels, lower, upper, sign) {
  const { axis, center, loop } = lower;
  const x = (axis + 1) % 3, y = (axis + 2) % 3;
  const xy = id => [points[id][x], points[id][y]].join(',');
  const opposite = new Map(upper.loop.map(v => [xy(v), v]));
  const walls = [];
  let twiceArea = 0, perimeter = 0, radius = 0;
  for (let i = 0; i < loop.length; i++) {
    const a = loop[i], b = loop[(i + 1) % loop.length];
    const c = opposite.get(xy(b)), d = opposite.get(xy(a));
    if (c === undefined || d === undefined) return null;
    const quad = panels.get(faceKey([a, b, c, d]));
    let strip = quad ? [quad] : [panels.get(faceKey([a, b, c])), panels.get(faceKey([a, c, d]))];
    if (strip.includes(undefined)) strip = [panels.get(faceKey([a, b, d])), panels.get(faceKey([b, c, d]))];
    const px = points[a][x] - center[0], py = points[a][y] - center[1];
    if (strip.some(face => !face || sign * (px * face.normal[x] + py * face.normal[y]) >= 0)) return null;
    walls.push(...strip);
    twiceArea += px * (points[b][y] - center[1]) - py * (points[b][x] - center[0]);
    radius = Math.max(radius, Math.hypot(px, py));
    perimeter += Math.hypot(points[b][x] - points[a][x], points[b][y] - points[a][y]);
  }
  // Cut just past all polygon vertices to avoid tangent slivers.
  radius += epsilon;
  const origin = [...points[loop[0]]];
  origin[x] = center[0];
  origin[y] = center[1];
  const height = upper.z - lower.z;
  const annulus = Math.PI * radius ** 2 - Math.abs(twiceArea) / 2;
  return {
    axis, origin, height, radius, walls: walls.length, planes: walls.filter(f => f.origin !== undefined).length,
    removedVolume: height * annulus,
    areaChange: height * (2 * Math.PI * radius - perimeter) + annulus * (lower.capSign + upper.capSign),
  };
}

export function findBores(points, regions, sign) {
  const rims = [], panels = new Map();
  for (const face of regions) {
    const [outer] = face.loops;
    if (face.loops.length === 1 && outer.length <= 4) panels.set(faceKey(outer), face);
    const axis = face.normal.findIndex(n => Math.abs(n) > 1 - 1e-12);
    if (axis < 0) continue;
    const x = (axis + 1) % 3, y = (axis + 2) % 3;
    for (const loop of face.loops) {
      const z = points[loop[0]][axis];
      if (loop.length < 12 || !loop.every(v => points[v][axis] === z)) continue;
      const fit = circle(loop.map(v => [points[v][x], points[v][y]]), epsilon);
      if (fit && fit.deviation < 0.02) rims.push({ ...fit, axis, z, loop, capSign: loop === outer ? 1 : -1 });
    }
  }
  const bores = [];
  for (const lower of rims) {
    for (const upper of rims) {
      if (upper.axis !== lower.axis || upper.z <= lower.z || upper.loop.length !== lower.loop.length
          || Math.abs(upper.radius - lower.radius) > epsilon * 4
          || Math.hypot(...lower.center.map((v, i) => v - upper.center[i])) > epsilon * 4) continue;
      const bore = boreBetween(points, panels, lower, upper, sign);
      if (bore) bores.push(bore);
    }
  }
  return bores;
}

function cutter(kernel, { axis, radius, height, origin }) {
  let tool = kernel.makeCylinder(radius, height);
  if (axis !== 2) tool = kernel.rotate(tool, {
    point: { x: 0, y: 0, z: 0 }, direction: axis === 0 ? { x: 0, y: 1, z: 0 } : { x: -1, y: 0, z: 0 },
  }, Math.PI / 2);
  return kernel.translate(tool, ...origin);
}

function eulerCharacteristic(kernel, shape) {
  const count = kind => kernel.subShapeCount(shape, kind);
  // A trimmed planar face contributes one disk minus its inner loops.
  return count('vertex') - count('edge') + 2 * count('face') - count('wire');
}

export function recoverBores(kernel, merged, body, mesh) {
  const { bores } = body;
  // Merge the coplanar ledge left where a polygonal counterbore meets its shoulder.
  const tools = bores.map(bore => cutter(kernel, bore));
  const { result: cut } = kernel.booleanOp(BooleanOp.Cut, [merged], tools, { simplifyAngularTolerance: 1e-10 });
  const step = kernel.exportStep(cut);
  const reopened = kernel.importStep(step);
  if (!kernel.isValid(reopened) || kernel.subShapeCount(reopened, 'solid') !== 1
      || kernel.subShapeCount(reopened, 'shell') !== 1
      || eulerCharacteristic(kernel, reopened) !== eulerCharacteristic(kernel, merged)) return null;
  const faces = kernel.getSubShapes(reopened, 'face');
  const expected = body.faces - bores.reduce((sum, b) => sum + b.walls - 1, 0);
  const remainingFacets = body.faces - body.planar - bores.reduce((sum, b) => sum + b.walls - b.planes, 0);
  // Simplification can also join adjacent source planes. Credit only a lower
  // bound on recovered planes, keeping the other source facets in the report.
  const planarCount = faces.length - bores.length - remainingFacets;
  if (planarCount < 0 || faces.length > expected
      || faces.filter(f => kernel.surfaceType(f) === 'cylinder').length !== bores.length) return null;
  const volume = kernel.getVolume(reopened);
  const expectedVolume = body.volume - bores.reduce((sum, b) => sum + b.removedVolume, 0);
  const expectedArea = body.area + bores.reduce((sum, b) => sum + b.areaChange, 0);
  const areaError = Math.abs(kernel.getSurfaceArea(reopened) / expectedArea - 1);
  const volumeError = 100 * Math.abs(volume / body.volume - 1);
  if (!Number.isFinite(volumeError + areaError) || volumeError > 0.1 || areaError > 1e-5
      || Math.abs(volume - expectedVolume) > body.volume * 1e-7) return null;

  const tolerance = Math.min(0.02, mesh.diagonal * 0.0001);
  const preview = kernel.exportStl(reopened, tolerance);
  const sampled = readStl(preview.buffer.slice(preview.byteOffset, preview.byteOffset + preview.byteLength), 'mm');
  const agreement = sampled && meshAgreement(mesh.coordinates, sampled.coordinates, Math.max(0.12, mesh.diagonal * 0.003) / 2);
  if (!agreement) return null;
  return { step, preview, stepEdges: sampleSolidEdges(kernel, reopened, tolerance), agreement, volumeError,
    faceCount: faces.length, cylinderCount: bores.length,
    planarCount,
    vertices: kernel.subShapeCount(reopened, 'vertex'), edges: kernel.subShapeCount(reopened, 'edge') };
}
