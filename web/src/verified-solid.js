import { meshAgreement } from './mesh-agreement.js';
import { readStl } from './prism-profile.js';
import { sampleSolidEdges } from './step-edges.js';

export async function buildVerifiedSolid(proposal, job, started, implementation, construct) {
  const { getKernel } = await import('./prism-step.js');
  const kernel = await getKernel();
  const checkpoint = kernel.checkpoint();
  try {
    const solid = construct(kernel, proposal);
    if (!solid || !kernel.isValid(solid) || !(proposal.volume > 0)) return null;
    const step = kernel.exportStep(solid);
    const reopened = kernel.importStep(step);
    if (!kernel.isValid(reopened) || kernel.subShapeCount(reopened, 'solid') !== 1
        || kernel.subShapeCount(reopened, 'shell') !== 1) return null;
    const volumeError = 100 * Math.abs(kernel.getVolume(reopened) / proposal.volume - 1);
    if (!Number.isFinite(volumeError) || volumeError > (proposal.maxVolumeErrorPercent ?? 2)) return null;

    const { mesh } = proposal;
    const tolerance = Math.min(0.02, mesh.diagonal * 0.0001);
    const preview = kernel.exportStl(reopened, tolerance);
    const sampled = readStl(preview.buffer.slice(preview.byteOffset, preview.byteOffset + preview.byteLength), 'mm');
    const limit = proposal.maxDeviation ?? Math.max(0.12, 0.003 * mesh.diagonal) / 2;
    const agreement = sampled && meshAgreement(mesh.coordinates, sampled.coordinates, limit);
    if (!agreement) return null;
    const counts = {};
    for (const face of kernel.getSubShapes(reopened, 'face')) {
      const kind = kernel.surfaceType(face);
      if (kind !== 'plane' && kind !== 'cone' && kind !== 'cylinder') return null;
      const perimeter = kernel.getLength(face);
      const width = 2 * kernel.getSurfaceArea(face) / perimeter;
      if (width < Math.min(0.025, mesh.diagonal * 0.00015) && width * 400 < perimeter) return null;
      counts[kind] = (counts[kind] || 0) + 1;
    }
    const faces = kernel.subShapeCount(reopened, 'face');
    const edges = kernel.subShapeCount(reopened, 'edge');
    const vertices = kernel.subShapeCount(reopened, 'vertex');
    const expected = proposal.planarTopology;
    if (expected && (kernel.getShapeType(reopened) !== 'solid' || faces !== expected.faces || counts.plane !== faces
        || vertices !== expected.vertices || edges !== expected.edges)) return null;
    const stepEdges = sampleSolidEdges(kernel, reopened, tolerance);
    const report = {
      id: job.id, engine: 'surface_brep', implementation, status: 'complete',
      mesh: { file_name: job.filename, unit_scale: mesh.factor, watertight: true,
        triangle_count: mesh.coordinates.length / 9 },
      surface: { closed: true, solid_count: 1, free_edge_count: 0, brep_face_count: faces,
        recognized_surface_count: faces, surface_counts: counts, faceted_fallback: false,
        topology_vertex_count: vertices, topology_edge_count: edges,
        adjacency_count: edges },
      score: { chamfer_p95_mm: agreement.p95, chamfer_max_mm: agreement.max, local_max_mm: agreement.max,
        volume_error_percent: volumeError, volume_comparable: true, valid_brep: true, valid_solid: true,
        component_count_match: true, step_geometry_verified: true },
      warnings: [], elapsed_seconds: (performance.now() - started) / 1000,
    };
    const text = new TextEncoder();
    return { report, files: {
      'reconstruction.step': text.encode(step), 'reconstruction.stl': preview,
      'report.json': text.encode(JSON.stringify(report, null, 2)),
      'surface_graph.json': text.encode(JSON.stringify({
        surface_counts: counts, visualization: { step_edges: stepEdges },
      })),
    } };
  } finally {
    kernel.releaseSince(checkpoint);
  }
}
