# Dense and very large models

Dense inputs used to fail slowly. When recognition left a dense region
unfitted, the full-resolution build kept one B-rep face per source triangle.
OCCT sewing, shell healing (`ShapeFix_Shell::FixFaceOrientation`), BRepCheck
and STEP exchange are superlinear in face count, so these runs usually hit the
one-hour analytic deadline. Then the verified simplified faceted recovery ran,
which takes about a minute on its own. Noise and organic shapes reached the
same deadline through other paths: quadratic Python scans during detection,
and projection onto enormous intersection curves.

## What changed

1. **Facet budget.** For inputs above 30,000 triangles, `build_surface_brep`
   raises `DenseFacetingAbort` before keeping more than 30,000 source
   triangles as individual facets. Residual regions are checked before any
   facet is built; planar regions are checked after the attempt to merge them
   into one face. Detection raises the same exception when the smooth-component
   split shows fragmentation: more than 2,000 surfaces averaging fewer than 30
   triangles each. Smaller inputs and the browser build never receive a
   budget.
2. **Working-mesh proposals.** After an abort, the model is fitted to
   simplified copies at 15,000 and then 60,000 triangles. Each size tries
   `cluster_simplify` first, then `point_cloud_utils` decimation. Clustering
   places each cell's vertex at the quadric minimum of its triangles' planes,
   and merges only vertices joined inside the cell, so planar faces stay flat
   and sharp edges and corners stay exact. Edge-collapse decimation rounds them
   off, and recognition then degrades. A proposal stops at its first retained
   facet, because a faceted proposal can never pass. It is accepted only as a
   complete, closed, non-faceted solid whose STEP passes the unchanged
   acceptance gates against the full-resolution input.
3. **Fast failure.** If no proposal is accepted, the analytic worker exits
   with code 3. The parent then runs the verified simplified faceted recovery
   with a specific reason.
4. **Exact algorithmic fixes.** These apply to every model:
   - Per-region neighbour lists now filter only the region's adjacency rows,
     in the original order.
   - `_smooth_components` works on the selected faces only, with identical
     groups and ordering.
   - Patch adjacency vectorizes its bounding-box test and skips polyline
     segments that are provably beyond the matching distance.
5. **Intersection curve guard.** `GeomAPI_IntSS` curves with more than 10,000
   poles are not used as trims; one organic test model produced a curve with
   71,465 poles.

## Measurements

The measurements are end to end through `reconstruct_surfaces`: the isolated
worker plus recovery, as the API runs it. They were taken on a 2-core Linux
workspace, one case at a time. "Upstream" is `ec0c3e3`. Capped runs were
stopped and produced no result.

| Input | Triangles | Upstream | Now | Result now |
| --- | ---: | ---: | ---: | --- |
| Subdivided pocketed block | 114,688 | 9 s | 6 s | complete, 11 faces |
| Subdivided flange | 153,600 | 17 s | 10 s | complete, 12 faces |
| Subdivided pocketed block | 458,752 | 18 s | 13 s | complete, 11 faces |
| Subdivided pocketed block | 1,835,008 | 51 s | 48 s | complete, 11 faces |
| Dense torus | 540,000 | 45 s | 43 s | complete, 1 face |
| 36-flange assembly | 345,600 | 86 s | 78 s | complete, 432 faces |
| 60,000-section cylinder | 240,000 | over 20 min (capped) | 102 s | complete, 3 faces |
| Flange with 5 µm noise | 153,600 | over 20 min (capped) | 89 s | verified faceted, 12,000 faces |
| Organic blob | 81,920 | over 20 min (capped) | 267 s | verified faceted, 12,000 faces |

Each capped upstream case was still inside its analytic attempt after 20
minutes, so it would have run until the one-hour deadline before recovering a
faceted model. The dense cylinder previously ended as a faceted fallback; it
now converts to a complete CAD solid with planar ends and one cylinder.

Equivalence:
- The 30-case CadQuery regression corpus (up to 16,000 triangles) is still
  byte-identical to `ec0c3e3`: STEP data, preview STL, surface graph and
  report.
- Neighbour lists, smooth components and near-polyline tests were also
  compared directly against the previous implementations on random selections
  of corpus and dense meshes, and were identical.
- The test suite passes.

## Limits

Noisy scans are still not recognized: 5 µm of noise on a 60 mm flange
fragments recognition at any resolution. They now reach the verified faceted
recovery in about a minute and a half instead of the deadline. A model
accepted from a working mesh has its surfaces fitted to simplified vertices;
the full-resolution gates bound its deviation, and the report says it was
proposed from a simplification.
