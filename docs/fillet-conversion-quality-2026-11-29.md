# Fillet and chamfer conversion quality, 2026-11-29

## What was wrong

Filleted parts were the main source of faceted or best-effort output.

- **All-edge rounded boxes and fillet networks.** Every blend in a network
  meets its neighbours tangentially, so the whole network (edge cylinders and
  corner spheres) was one smooth freeform region. The local primitive extractor
  stopped after four regions, so the network stayed freeform and the part fell
  back to faceted output.
- **Fillet plus chamfer plates.** The chamfer band around a rounded corner is
  four cones joined by flat strips. The band also survived as one freeform
  region, and the peel did not try cones at all.
- **Sphere/cylinder junctions.** Where a corner sphere meets a fillet cylinder
  of the same radius, the surfaces are tangent along a circle. Each surface fits
  the other's triangles within tolerance near that circle, so region growing
  left a meandering boundary. Surface intersection of tangent supports is
  ill-conditioned, so those trims became approximate B-splines with tolerances
  up to about 2 mm, and some sphere faces could not be meshed.
- **Flat walls beside fillets.** A side wall tangent to a vertical fillet could
  be grown as a cylinder of radius 600 to 900 mm that also absorbed the
  fillet's first sliver triangles. The nearly flat cylinder made the trim with
  the real fillet ill-conditioned.

## What changed

All changes are in `app/surface_graph.py` (detection) and
`app/surface_brep.py` (B-rep build).

1. **Blend-network peel.** A freeform region of at least 40 triangles is
   decomposed into cylinders, cones, spheres and tori with up to 64 regions.
   The result is adopted only when primitives plus exactly planar leftovers
   claim at least 95% of the region's area. A partial peel of a genuine
   freeform is discarded, so true freeform surfaces are unchanged. Regions the
   peel finds that are exactly planar are treated as planar leftovers.
2. **Probe before the peel.** The full peel is expensive, so a probe first fits
   8 small neighbourhoods. Cylinders and spheres are tried on every probe, and
   cones on at most 4. The peel runs only if at least 2 probes fit. Measured
   blend networks fit 3 to 8 probes and freeform lofts at most 1. The probe
   uses the peel's own first-pass fit, so it decides only whether the peel runs,
   never what it finds.
3. **Tangent ownership settle.** At the end of detection, triangles on the
   wrong side of the junction plane of a tangent sphere/cylinder pair move to
   the support they actually lie on, so the mesh boundary follows the exact
   circle. The cylinder's side is chosen by triangle area, not count, because
   the misowned triangles are small and numerous.
4. **Exact tangent trims and corners.** A tangent sphere/cylinder pair gets
   its exact shared circle as the trim curve, ahead of the surface
   intersection. A corner where one sphere meets tangent cylinders or planes
   is placed at its exact analytic position. Sphere patches that fit within a
   hemisphere are parameterised away from the seam and the poles.
5. **Split cones rejoined.** At the end of detection, two adjacent cone
   pieces merge, and a cylinder merges together with its adjacent cone pieces
   when there are at least two. Either merge needs one cone fit that covers
   every face of the union.
6. **Flat walls released from huge cylinders.** A cylinder whose radius is
   more than 20 times the square root of its area, whose coplanar faces carry
   at least 95% of its area and pass the plane promotion gate, and whose other
   faces each fit an adjacent cylinder, becomes a plane. Its sliver faces move
   to that adjacent cylinder.

## Results

Graded corpus: 83 CadQuery parts in 7 families, with reference face types from
the source B-rep. "Complete" is the strict status: a fitted, non-faceted solid
that passes every geometry gate.

| Family | Parts | Complete before | Complete after | Exact face types before | Exact face types after |
|---|---|---|---|---|---|
| bracket_fillet | 12 | 12 | 12 | 12 | 12 |
| chamfer | 12 | 12 | 12 | 11 | 11 |
| extrude | 12 | 12 | 12 | 12 | 12 |
| fillet | 12 | 7 | 10 | 3 | 6 |
| fillet_chamfer | 11 | 0 | 8 | 0 | 7 |
| multi | 12 | 12 | 12 | 10 | 10 |
| revolve | 12 | 11 | 11 | 11 | 11 |
| **All** | 83 | 66 | 77 | 59 | 69 |

No part lost complete status. "Exact face types" means the output's multiset
of face types equals the source B-rep's.

On the 30-case regression corpus, every output is byte-identical to the
previous release except `rounded_box__fine`, which changed from best effort to
complete, with lower maximum deviation. The corpus total is 237 seconds,
against 233 seconds before. The blend probe adds about 1 second to freeform
lofts, and the rounded box takes about 20 seconds longer because it now
builds the full analytic solid.

## Still open

- `fillet_04` and `fillet_10` (rounded boxes and plates with small fillet
  radii) and `fillet_chamfer_04` to `_06` still fall back to faceted output.
  Where a chamfer is applied across a filleted corner, the source has B-spline
  faces that no primitive fits, and the peel correctly leaves them freeform;
  the build then fails on their trims.
- `revolve_03` is unchanged.
- OCCT's tessellation of the same shape varies from process to process. The
  graded corpus uses fixed STL files, and the new tests were checked on every
  tessellation variant observed.
