# Changelog

## Unreleased

- Heavily chamfered parts and awkward lofts convert better. On a 39-part
  stress corpus (see [stress-shapes](docs/stress-shapes-2026-11-30.md)),
  chamfered polygon prisms, countersunk plates and several lofts now convert
  to exact surfaces.
  - Smooth regions or analytic fits that are really several planes, such as a
    chamfered polygon prism, are split into those planes.
  - ASCII STL vertices that differ only by decimal rounding are merged when
    that seals an otherwise open mesh.
  - Smooth lofts are no longer shredded into one-triangle planes; freeform
    fragments merge, small flat islands fold back, and tubes and annuli are cut
    into single-boundary charts.
  - Freeform charts are fitted as least-squares height splines sampled inside
    every triangle, falling back to the previous fits; a build whose new fits
    leave large sewing gaps is redone without them.
  - The blend peel stops as soon as the coverage it needs is out of reach, so
    lofts that look like a cone to the probe no longer run all 64 peel rounds.
    Detection on a finely tessellated lofted tube went from about 80 seconds
    to 26.
  - Preview and verification meshing no longer stalls on curved faces that
    meet retained facets along mesh chords. Those faces are meshed without
    surface deflection control first, and a preview that leaves a face empty
    falls through to the existing retries. A coarse spline sweep that took
    over 30 minutes now takes 13 seconds.
- Coarsely tessellated parts and more fillet edge cases now convert to exact
  CAD surfaces. On the same 83 graded parts exported at about one seventh of
  the triangles, complete conversions went from 71 to 79, and on the fine
  export from 77 to 79, with every filleted part complete. See
  [coarse-mesh-quality](docs/coarse-mesh-quality-2026-11-30.md).
  - Sphere inliers are scored by their nodes like the other kinds, so coarse
    corner spheres are recognised; the peel's area floor no longer hides small
    corner blends; peeled regions absorb and refit their leftover triangles.
  - Walls grown together with the fillet beside them are split back into a
    plane and the fillet, split fillet pieces are merged, and small freeform
    slivers that adjacent surfaces explain are absorbed.
  - The blend peel caches its fits, which makes filleted parts much faster,
    and the preview is retried without surface deflection control when
    tangent edges produce float32 slivers.
- Filleted and chamfered parts now convert to exact CAD surfaces much more
  often. See [fillet-conversion-quality](docs/fillet-conversion-quality-2026-11-29.md).
  - Blend networks (edge fillets meeting corner spheres, chamfer bands of cones
    and flat strips) that used to survive as one freeform region are peeled
    into cylinders, cones, spheres and tori. The peel is adopted only when
    primitives and exactly planar leftovers cover at least 95% of the region,
    and a cheap probe skips it on genuine freeform surfaces.
  - Tangent sphere/cylinder junctions get their exact shared circle as the
    trim and exact corner vertices, and triangles misowned across the junction
    move to the right surface. Rounded boxes no longer produce B-spline trims
    with millimetre tolerances or unmeshable corner faces.
  - Flat walls misfitted as huge-radius cylinders become planes, and a chamfer
    cone split between a locally fitting cylinder and cone pieces is merged
    back into one cone.

- Made very large and dense inputs finish in minutes instead of running into
  the one-hour analytic deadline. See
  [dense-model-performance](docs/dense-model-performance-2026-11-29.md).
  - Above 30,000 triangles, the full-resolution build stops before keeping more
    than 30,000 source triangles as individual B-rep facets, and detection
    stops as soon as recognition fragments into thousands of tiny surfaces.
    OCCT sewing and healing of such shells was superlinear and rarely finished.
  - The model is then proposed from simplified working meshes (15,000 and then
    60,000 triangles). The new quadric-placed vertex clustering keeps planar
    faces flat and sharp edges sharp; edge-collapse decimation is the second
    choice. A proposal is accepted only as a complete fitted solid that passes
    the unchanged gates against the full-resolution input. Otherwise the
    verified simplified faceted recovery runs immediately.
  - Per-region neighbour lists, smooth components and patch-adjacency matching
    no longer rescan the whole mesh or every patch pair; their results are
    identical. Intersection curves above 10,000 poles are no longer used as
    trims, because projecting onto them stalled for hours.
  - Inputs with 30,000 triangles or fewer, and the browser build, never use
    the facet budget or working meshes. On the 30-case regression corpus every
    STEP, preview, surface graph and report is still byte-identical.
- Made conversions faster without changing any output. On a 30-case CadQuery
  corpus, API conversions went from 348.6 to about 136 seconds in total, with
  byte-identical STEP files, preview STLs, surface graphs and reports. Small
  parts went from about 6.5 seconds to 0.2–1 second.
  - The API server keeps one pre-imported geometry worker ready on Linux and
    macOS (`STL_TO_STEP_WARM_WORKER=0` disables it). On Linux the isolated
    analytic worker is forked from that warm process instead of starting a new
    interpreter, but only while the process is single-threaded and has written
    no STEP file, because OCCT numbers STEP products per process
    (`STL_TO_STEP_FORK_WORKER=0` disables it). Workers skip native module
    teardown on exit.
  - Cavity detection keeps trimesh's ray-parity `contains` test unchanged and
    culls candidate triangles in projection along the shared ray direction.
  - Closed-shell nesting builds one solid classifier per parent, face checks
    run BRepCheck once instead of twice, and verification reuses the export
    round trip's parse and validity of an unchanged STEP file.
- Made dense STEP verification probes spatially deterministic and independent of
  STL vertex/face ordering, so capped local sampling cannot skip entire localized
  bosses or bores merely because of index ordering.
- Honored through-hole and through-all feature edits, applied round-hole local
  finishes in runtime and generated CadQuery, and stopped calling best-effort
  revisions verified. Failed edits now roll every published artifact back together.
- Required fresh grading for cached passing evaluations, fresh conversion and
  grading for multiresolution cached successes, and content-bound feature-history
  resume records. Editable cache JSON can no longer fabricate accepted outcomes.
- Exposed background validation errors, made failed reports accessible in the
  browser, terminated worker process trees on cancellation and shutdown, merged
  only exactly equal STL vertices, and fixed the ACL protocol tests on non-Windows.

- Raised the analytic worker deadline to one hour for all mesh sizes. Surface
  conversions have a 64-minute total deadline to allow for faceted recovery.
  Feature-based conversions and edits have a one-hour total deadline.
- Filter relevant mesh adjacency rows before chart and residual-neighbor scans,
  preserving their order and ownership while avoiding repeated Python walks
  through every edge of dense models.
- Constrain unusually long extrusion-profile spans with additional chord anchors,
  retaining original nodes and fitting tolerances to prevent between-node spline bowing.
- Recover sparse closed planar models from their shared source topology when
  fitted boundaries fail, merging coplanar triangles into connected plane faces.
  Final STEP validity, geometry, volume and component checks remain required.
- Resolve exact collinear boundary subdivisions exposed by zero-area STL cleanup,
  retaining the original vertices, surface area, volume and triangle provenance.
  Confirm collinearity exactly on stored coordinates despite subtraction cancellation.
  Actual openings and non-manifold edges remain unaccepted.
- Verify all STEP transfer roots and reject geometry outside the delivered solids,
  including stray edges and vertices. Corpus topology metrics also include every root.
- Preserve enclosed STL cavities and islands when normalizing mesh orientation and
  assembling analytic or faceted STEP solids. Verification now checks both shell
  and solid counts, so nested positive-volume bodies cannot pass as a hollow part.
- Fit enclosed shells independently before joining them into hollow solids,
  retaining analytic curved cavities and using each shell's own fitting scale.
- Reject NaN and infinite STL vertices before mesh processing can alter them,
  while keeping cleanup overlays tied to original input triangle numbers.

- Exposed STL export units and output dimensions before conversion, with a
  metre-unit suggestion for tiny imports and clearer upload connection errors.
- Recovered small tangent cylinders using smaller local fitting samples and
  fixed cone fitting when the estimated apex lies far outside the mesh.
- Added conical-bore recovery for thin layered parts, including countersinks at
  both ends. The existing STEP geometry and curved-surface checks still apply.
- Recovered spherical caps with a circular rim when ordinary face trimming
  fails, retaining the sphere as an analytic CAD surface.
- Completed the September 18 evaluation of 556 distinct STL files. The original
  500 retain 497 geometry passes and improve to 383 strict CAD passes. On 56
  additional files, verified non-faceted results improve from 13 to 19, with
  strict CAD recovery increasing from 5 to 7 of 36 reference-backed cases.
  No previous pass is lost. See the [additional-design report](docs/design-evaluation-2026-09-18.md).
- Added constant-section and layered-extrusion recovery with checks that retain
  recognized curved surfaces. Corrected shallow cylinder fits that absorbed flat
  walls beside small fillets.
- Added adaptive simplification for dense faceted fallbacks. Geometry checks use
  the original input, and the browser distinguishes verified facets from recovered
  CAD surfaces.
- Kept conversion progress running until the supervising worker saves its final
  result. Saved-run pages resume polling while a conversion is active.
- Added local hostname and browser-origin checks and shared queue limits for
  background conversions, synchronous conversions, and feature edits.
- Corrected repository links and the minimum supported Node.js version.
- Completed a reproducible 500-file release evaluation: 497 geometry passes
  (99.4%) and 382 strict CAD passes (76.4%), up from 461 and 335 respectively.
  No previous geometry or CAD pass was lost. Three malformed inputs remain
  unverified; near-100% CAD recovery remains unmet. See the
  [release report](docs/release-report.md) and its per-file results.

## 0.1.0 beta candidate - 2026-08-19

- Renamed the project to STL to STEP Converter.
- Removed the unused language-model integration, prompt controls, and related
  configuration. Both reconstruction modes now use local geometry only.
- Added one-command Windows, macOS, Linux, and private Codespaces startup.
- Added bounded background conversion, child-worker progress, atomic reports,
  stricter request validation, opaque run IDs, and browser security headers.
- Fixed failed jobs being shown as complete and non-millimetre fallback previews
  being exported at the wrong scale.
- Added mobile layout, keyboard-accessible controls, invalid-file recovery,
  polling retries, saved-run links, and a built-in sample conversion.
- Added CI, security and contribution guidance, public beta limits, and tests for
  the asynchronous conversion and download flow.

This is a source release candidate. The Git tag and GitHub release should be
created after the CI workflow passes on the release commit.
