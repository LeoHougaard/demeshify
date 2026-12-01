# Many chamfers and awkward lofts, 2026-11-30

## The stress corpus

`make_stress.py` (bench tooling, not in this repository) builds 39 CadQuery
parts in 13 families of three, exported at angular tolerance 0.1 and again at
0.3:

- many chamfers: boxes with every edge chamfered, grids of chamfered holes,
  countersunk plates, 5- to 12-sided prisms with every edge chamfered,
  chamfered star prisms, stepped parts with every edge chamfered, and fillet
  and chamfer mixes;
- awkward lofts: rectangle-to-circle, twisted polygon, three-section, offset
  ellipse-to-circle, spline sweeps, and a loft unioned onto a chamfered base.

## What was wrong

- **Chamfered polygon prisms.** Walls and chamfer strips meet at 180/n
  degrees, 15 to 36 degrees. Under the smooth-region threshold they joined
  one region that was fitted as an extrusion, left freeform, or even fitted as
  a sphere: the chamfer vertices of a regular polygon lie on two concentric
  circles, and so on one sphere.
- **ASCII STL rounding.** An ASCII writer can print one vertex in two ways that
  parse a unit in the last place apart. The exact vertex merge left those as
  open edges, so a perfect countersunk plate failed volume comparison.
- **Lofts shredded into one-triangle planes.** Any single triangle is exactly
  planar, so the final plane promotion turned lone loft triangles into planes,
  leaving dozens of fragments.
- **Lofted tubes and annuli could not be fitted.** The boundary fill needs one
  closed boundary, but a loft's side is a tube with two loops, and a small flat
  island inside a loft surface leaves an annulus.
- **Fitted freeform surfaces bulged between node rows.** Loft tessellations
  have long, thin triangles, so nodes lie in widely spaced rows. A thin-plate
  height field through them overshoots between the rows, the plate fill bows
  away from the mesh, and validation at the nodes alone missed both.

## What changed

1. **Faceted regions become planes.** A smooth region, or an analytic fit, is
   split into its coplanar charts when every chart passes the plane gate,
   every crease is at least 8 degrees, and every crease separates charts whose
   areas differ at least twofold. Tessellation strips of one curved surface
   have nearly equal areas.
2. **Rounding gaps closed at load.** Only when the exactly merged mesh is open,
   vertices closer than a billionth of the part's size merge, and only if no
   triangle collapses, no edge becomes non-manifold and fewer edges stay open.
3. **Lone triangles need sharp creases.** A one-triangle leftover becomes a
   plane only if it meets every neighbour at 30 degrees or more.
4. **Freeform fragments merge and small flat islands fold back.** Adjacent
   freeform fragments that meet under 30 degrees join; a planar patch of at
   most eight triangles enclosed by one freeform region at creases under 8
   degrees joins it.
5. **Disk charts.** A freeform region with several boundary loops is cut along
   shortest mesh-edge paths, four per extra loop, into charts with one loop
   each.
6. **Least-squares height surfaces.** Freeform charts are first fitted as a
   cubic least-squares height spline over their principal plane, with knots at
   data quantiles and samples inside every triangle as well as at its nodes.
   The spline maps exactly onto an OCCT B-spline surface. Candidates are judged
   by vertical deviation at nodes and triangle interiors, an upper bound on the
   true distance, and the first that meets both limits is used; the plate fill
   remains the fallback. If the finished build's largest vertex tolerance
   exceeds 1% of the part's size, the part is rebuilt without these fits,
   because OCCT meshing becomes extremely slow with tolerances that large.
7. **The blend peel gives up early.** One cone-like hit in the probe started
   up to 64 rounds of peeling, which the coverage check then rejected. Regions
   come largest first, so the peel now stops as soon as the claimed area plus
   the remaining rounds at the latest region's size cannot reach 95%.
8. **Meshing next to retained facets.** Where a curved face borders facets
   that stay in the B-rep, its edges there are straight mesh chords whose
   tolerance is their sag. OCCT's surface deflection control cannot bring
   triangles at such an edge within a deflection smaller than that sag, and
   refines for minutes or hours. Preview and verification meshing now mesh
   these faces without that control first, then mesh everything else as
   before. A face qualifies when it is curved and shares a straight edge, with
   tolerance above twice the deflection, with a three-edge straight-sided
   face. Tolerance alone is not enough: the disk-chart cuts of a complete loft
   are also straight edges a little above that tolerance. A preview that
   leaves any face empty falls through to the existing retries instead of
   failing.

## Results

Complete conversions per family, out of three parts each, before (the
coarse-mesh branch, PR #34) and after:

| Family | Fine before | Fine after | Coarse before | Coarse after |
| --- | --- | --- | --- | --- |
| Boxes, every edge chamfered | 3 | 3 | 3 | 3 |
| Chamfer and fillet mixes | 2 | 2 | 0 | 0 |
| Countersunk plates | 2 | 3 | 1 | 2 |
| Grids of chamfered holes | 2 | 2 | 2 | 2 |
| Polygon prisms, every edge chamfered | 0 | 3 | 0 | 3 |
| Star prisms, chamfered | 3 | 3 | 3 | 3 |
| Stepped parts, chamfered | 3 | 3 | 3 | 3 |
| Lofts, offset ellipse to circle | 0 | 2 | 0 | 0 |
| Lofts, rectangle to circle | 0 | 1 | 0 | 0 |
| Lofts, twisted polygon | 1 | 1 | 0 | 0 |
| Lofts, three sections | 0 | 0 | 0 | 0 |
| Lofts on a chamfered base | 0 | 0 | 0 | 0 |
| Spline sweeps | 0 | 0 | 0 | 0 |
| **All 39** | **16** | **23** | **12** | **16** |

No part that converted completely before converts less well now, on the
stress corpus or on the 83 graded parts, which stay at 79 complete on both
the fine and the coarse export. The 30-case speed corpus produces identical
output.

The coarse spline sweep `sweep_spline_01` took 31 minutes before the meshing
fix and takes 13 seconds after it. The coarse stress corpus took 17 minutes
in total, against 44 minutes before the peel and meshing fixes, and the
graded coarse `fillet_chamfer_01` went from 17 to 13 minutes.

## Still open

- **Spline sweeps, multi-section lofts, lofts on a base and coarse lofts**
  stay faceted. Their freeform charts either fail the fit limits or sew with
  gaps beyond the gate.
- **Faceted sweeps are slower than on PR #34.** On #34 the analytic worker
  crashed natively on these within seconds and fell straight back to the
  source mesh. Now it survives and builds a mostly faceted B-rep, so the
  coarse sweeps take 13 to 110 seconds instead of 11 to 16, and the fine
  `sweep_spline_02` takes about 27 minutes instead of 9. The result is a
  faceted fallback either way.
- **`hole_grid_chamfer_00`**: one hole cylinder gets an invalid seam wire, and
  the bore fallback takes several minutes.
- **`revolved_knob__coarse`**: the plate fill can crash natively; the worker
  isolates it and the part falls back to facets, as before.
