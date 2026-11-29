// Closed STEP solids have two distinct faces along a visible topological edge.
// A periodic surface's seam belongs to just one face.
export function sampleSolidEdges(kernel, solid, deflection) {
  const seen = new Set(), curves = [];
  try {
    for (const face of kernel.getSubShapes(solid, 'face')) {
      // Walk each face once. Looking up the neighbors of every edge in the
      // entire solid is expensive when thousands of source facets remain.
      const { points, edgeGroups } = kernel.wireframe(face, { deflection, source: 'triangulation' });
      const local = new Set();
      for (let i = 0; i < edgeGroups.length; i += 3) {
        const [start, length, edge] = edgeGroups.subarray(i, i + 3);
        if (local.has(edge) || length < 6) continue;
        local.add(edge);
        if (seen.has(edge)) {
          const curve = [];
          for (let j = start; j < start + length; j += 3) {
            curve.push([points[j], points[j + 1], points[j + 2]]);
          }
          curves.push(curve);
        }
        seen.add(edge);
      }
    }
    return curves;
  } catch {
    // An unavailable overlay must not affect the verified STEP download.
    return [];
  }
}
