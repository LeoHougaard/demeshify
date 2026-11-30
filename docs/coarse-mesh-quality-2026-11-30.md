# Coarse meshes and fillet edge cases, 2026-11-30

## Why

STL files in the wild are often tessellated far more coarsely than the
graded corpus. To measure that, the same 83 graded CadQuery parts were
exported again at an angular tolerance of 0.3 rad instead of 0.1. That gives
about one seventh of the triangles; a 3 mm corner sphere then has only a few
triangles per quadrant.

## What was wrong

- **Sphere inliers were scored by triangle centroids.** Cylinders, cones and
  tori are scored by every node of a triangle, but spheres used the centroid.
  A coarse triangle's centroid lies inside the sphere by its chord sagitta,
  several times the tolerance even when every node is on the surface, so
  coarse corner spheres never collected enough inliers.
- **The peel's minimum region area was scaled to the whole part.** Small
  corner blends on a large or thin part fell below it and were never peeled.
- **Peel regions stopped short on coarse meshes.** A cone fitted to part of a
  chamfer could reject the rest of its own fan, leaving leftovers that were
  not exactly planar, so coverage failed.
- **The blend probe rejected coarse chamfer bands.** A coarse chamfer band can
  offer only one probe that fits a cone.
- **Walls beside a fillet were grown together with it.** A flat wall and the
  fillet that rounds its edge are tangent, so they could become one extrusion
  with a line-and-arc profile, and the fillet could be split into pieces.
- **Small freeform slivers survived** where a fillet meets a plane
  tangentially.
- **Preview meshing beside tangent edges** produced slivers with nanometre
  edges that collapse when written as float32, which failed otherwise valid
  solids.

## What changed

All detection changes are in `app/surface_graph.py`; the preview retry is in
`app/surface_brep.py` and `app/step_preview.py`.

1. **Sphere inliers by nodes.** A small triangle whose nodes all lie on a
   sphere is scored by its nodes; its centroid may lie deeper only by its own
   sagitta. Large triangles, and spheres larger than half the part's diagonal
   (which can fit a flat face at every node), keep the centroid test.
2. **Lower peel area floor.** The peel's minimum region area is now 5% of the
   global minimum or 0.05% of the region, whichever is larger. Every region
   still needs 12 triangles, and the peel is still adopted only at 95%
   coverage.
3. **Leftover absorption with refits.** After the peel, a leftover triangle
   joins an adjacent region whose fit accepts it. A region that grew is
   refitted on all its faces, and the refit is kept only if it still accepts
   every one of them. This repeats until nothing changes.
4. **Probe accepts one cone hit.** Freeform lofts never produced a cone hit in
   measurement.
5. **Fillet strips released from extrusions.** An extrusion whose faces all
   fit adjacent cylinders or cones joins them. Otherwise, when the faces
   coplanar with its largest face pass the plane gate and hold most of its
   area, and every other face fits an adjacent cylinder or cone, those faces
   move and the wall becomes a plane. Passes repeat, because one release can
   connect the next.
6. **Coaxial cylinder pieces merged.** The smaller piece joins the larger when
   every node of it lies within a quarter of the tolerance on the larger
   piece's cylinder. The larger piece's cylinder is kept exactly: refitting
   the union, even with its axis snapped into the adjacent planes, broke
   tangent trims.
7. **Freeform slivers absorbed.** A freeform patch of at most 32 triangles is
   absorbed when every triangle fits an adjacent cylinder or plane.
8. **Peel fit cache.** Fits are cached by their exact face set within one
   peel, which cannot change any result. The fine rounded box's detection went
   from about 50 to 4 seconds.
9. **Preview retries.** After the established preview and the STEP round-trip
   retry, the preview is retried without surface deflection control at 1, 0.8
   and 1.25 times the deflection. Each attempt must still be a complete
   tessellation; models whose first preview succeeds are unaffected.

A staged peel (cylinders and spheres before cones and tori) was tried for
speed and reverted: on fine meshes a sphere can fit part of a chamfer cone
locally and win.

## Results

Each cell is complete conversions / exact face-type matches with the source
B-rep. "Complete" is the strict status: a fitted, non-faceted solid that
passes every geometry gate. "Fillets PR" is the previous branch in this stack.

| Family | Parts | Fine: upstream | Fine: fillets PR | Fine: this | Coarse: upstream | Coarse: fillets PR | Coarse: this |
|---|---|---|---|---|---|---|---|
| bracket_fillet | 12 | 12 / 12 | 12 / 12 | 12 / 12 | 12 / 9 | 12 / 9 | 12 / 9 |
| chamfer | 12 | 12 / 11 | 12 / 11 | 12 / 11 | 12 / 10 | 12 / 10 | 12 / 10 |
| extrude | 12 | 12 / 12 | 12 / 12 | 12 / 12 | 12 / 12 | 12 / 12 | 12 / 12 |
| fillet | 12 | 7 / 3 | 10 / 6 | 12 / 12 | 6 / 3 | 7 / 4 | 12 / 10 |
| fillet_chamfer | 11 | 0 / 0 | 8 / 7 | 8 / 7 | 5 / 4 | 5 / 4 | 8 / 7 |
| multi | 12 | 12 / 10 | 12 / 10 | 12 / 10 | 12 / 10 | 12 / 10 | 12 / 10 |
| revolve | 12 | 11 / 11 | 11 / 11 | 11 / 11 | 10 / 10 | 11 / 11 | 11 / 11 |
| **All** | 83 | **66 / 59** | **77 / 69** | **79 / 75** | **69 / 58** | **71 / 60** | **79 / 69** |

No part lost complete status against the fillets PR on either corpus.

On the 30-case regression corpus, every STEP, preview, surface graph and
report is byte-identical to the fillets PR except `rounded_box__coarse`,
which changes from a faceted best effort to complete. The fine rounded box
takes about 32 seconds instead of 52; the coarse one about 44 instead of 12,
because it now builds the analytic solid instead of falling back.

## Still open

- `fillet_chamfer_04` to `_06` (fine) and `_05`, `_11` (coarse): a chamfer
  applied across a filleted corner leaves B-spline faces in the source; the
  peel correctly leaves them freeform, and their trims still fail.
- `fillet_chamfer_01` (coarse) times out: its chamfer cones were already
  split into small cylinders and extrusions before the peel, and the leftover
  freeform strip (50 by 0.7 mm) takes about 200 seconds for OCCT to mesh.
- `revolve_03` (fine) and `revolve_01` (coarse) are unchanged.
- Tangent plane/cylinder trims remain sensitive to nanometre changes in the
  fitted cylinder. Giving them an exact shared line, as tangent
  sphere/cylinder trims now have, did not by itself fix the cases tried and
  was left out.
