# Changelog

## 1.21.1

- Correct acquisition precision, analytic-BVH closed-solid boundary ownership and parallel-landmark projection. The experimental projected-intersection backend retains exact-edge limitations.
- Historical development verification: 342 tests passed, 5 skipped and 10 subtests; not a new public-snapshot test run.

## 1.21.0

- Bounded joint technical validation of the host/plugin pair with pyDpVision 1.89.2. DetectorImage is intentionally skipped in ATMDL; use NPZ for detector-result persistence. These checks do not establish clinical or general radiometric validity.

## 1.20.0

- Define additive primary transport and source-local material windows; do not infer exclusive material occupancy, deduplicate anatomy, or normalize source weights. Prefer Siddon for piecewise-constant voxel attenuation fields.

## 1.19.0

- Preserve occurrence-index identity through capture, statistics, cache and per-source exports; correct generic source-local midpoint quadrature and shared package validation.

## 1.18.1

- Improve projected mesh raster performance and progress reporting, preserve display windows and support independent new result images.

## 1.18.0

- Correct shared mesh crossing and shell rules, including signed solid intervals, endpoint ownership and geometric-face oblique shell paths. Invalid topology is outside the supported solid contract.

## 1.17.0

- Correct centered half-open voxel support, Siddon and sampled-field integration, per-volume contribution isolation and work statistics. Very short sampled intervals and cubic coefficient memory remain bounded limitations.

## 1.16.0

- Correct cone-beam detector endpoint clipping.

## 1.15.0–1.11.0

- Diagnostic and validation milestones covering device integration, simplified physics, numerical accuracy, performance and headless workflows; these audits did not by themselves establish deployment or clinical readiness.

## 0.10.0

- Added shared native voxel storage for `int16`, `uint16`, and `float32`
  volumetric X-ray sources, removing redundant full-volume adapter copies while
  preserving projection values and source-array writability.
- Documented the source stability contract: volume data, geometry, metadata,
  and projection parameters remain unchanged during a projection and may
  change between projections. Newly constructed adapters use current source
  state; detached snapshot semantics are not required.
- Preserved float32 interpolation and percentile-statistics semantics,
  Siddon traversal behavior, and fallback conversion for float64 and other
  dtypes. Numerical regression and synthetic performance measurements showed
  matching projection output hashes and lower adapter construction time and
  memory consumption. Cubic interpolation and active percentile estimation can
  still require substantial temporary memory.
- Historical validation included 64 focused native-storage tests and the
  combined VirtRTG/VolumeToCAD suites (263 passed, 6 skipped, 10 subtests).

## 0.9.0

- Avoided full-volume statistics estimation when scalar preprocessing is absent or inactive and refresh active preprocessing statistics when retained Siddon sources observe configuration changes.
- Preserved the existing conversion path and projection semantics. Historical validation included 8 focused tests and the combined VirtRTG/VolumeToCAD suites (199 passed, 6 skipped, 10 subtests).

## 0.8.0

- Completed a diagnostic study of volumetric source
  preparation, memory use, and numerical fidelity. On the synthetic 512-cubed
  int16 workload, skipping statistics for inactive preprocessing measured
  approximately 8.36x faster source preparation and approximately 1 GiB lower
  sampled peak process memory. No production implementation or data contract
  changed in this diagnostic stage. These measurements were workload-specific,
  not general performance guarantees.

## 0.7.0

- Adopted Apache License 2.0 for version 0.7.0 and later; preserved the original MIT copyright and permission notice.

- Applied simulator phantom poses to mesh and volumetric anatomy under the
  uniquely selected `VirtualXRay`, using a dedicated transform frame that
  preserves each anatomy branch's local transform.
- Connected accepted protocol-v1 acquisition requests to local projection and
  creation or in-place refresh of the associated `DetectorImage`.
- Kept projection output local to the plugin; simulator generator values are
  validated but are not yet applied to projection physics.
- Disabled the extended source-to-detector helper line in the `VirtualXRay`
  gizmo.
- Manually checked phantom positioning and local acquisition in the GUI;
  automated tests were not run for this version and end-to-end verification
  remains incomplete. Browser-requested parallel projection is incompatible
  with automatically enabled physical collimation. The protocol acknowledgement
  does not report projection completion.

## 0.6.4

- Integrated `XRayTube` as the N=1 cone-beam focal source and `XRayCollimator`
  as the owner of the vectorized ideal rectangular exposure mask.
- Preserved geometry-only projector compatibility and existing projection
  results; all 79 internal reference arrays matched exactly. The reference
  data used for the 0.6.2–0.6.4 comparisons are not distributed with this
  publication snapshot.

## 0.6.3

- Added an ideal `XRayDetector` response component for total intensity-mode
  output, preserving the existing signal array without copying.
- Kept integral outputs and per-source diagnostics outside detector response;
  projection geometry, legacy physics conversion, capture behavior, GUI, and
  serialization remain unchanged.
- Verified exact equivalence across all 79 frozen original and supplementary
  reference arrays; no reference data was regenerated.

## 0.6.2

- Extracted prepared-ray primary attenuation integration into `XRayTransportModel`, preserving the existing sampling, Siddon, and mesh integration backends and legacy projection outputs.
- Verified exact equivalence across all 79 frozen original and supplementary reference arrays; no reference data was regenerated.

## 0.6.1

- Added transient `FocalSpotSamples`, `XRayTube`, and `XRayCollimator` configuration snapshots while keeping `VirtualXRay` as the geometry and serialization authority.
- Adapted the ideal angular collimator snapshot to the existing projection geometry without changing ray generation, exposure-mask, or projection kernels.
- Added regression coverage for snapshot consistency, point-source configuration, collimator-only roll, and parallel-mode compatibility.

## 0.6.0

- Defined the physical-model architecture for the 0.6.x refactoring,
  including explicit boundaries for acquisition
  configuration, transport, detector response, diagnostics, and presentation.
- Documented preservation requirements for existing research workflows and legacy `integral`/`intensity` output semantics.
- Architecture planning only; no new simulation functionality was introduced at this stage.

## 0.5.2

- Added standalone rectangular collimation controls for field size, reference distance, horizontal and vertical beam steering, and beam roll.
- Added explicit alignment of the beam frame to the detector, with zero-relative-angle reset.
- Kept angle edits stable across repeated changes, projection, ordinary GUI refreshes, and properties-panel recreation; external geometry replacement and scene loading rebase the controls explicitly.
- Preserved the effective rolled and steered beam frame in scenes while keeping relative angle controls session-only.
- Manually verified standalone collimation controls, H/V steering, beam roll, and projection behavior.

## 0.5.1

- Added opt-in physical rectangular collimation for cone-beam projections, controlled by `VirtualXRay.physical_collimation_enabled`; directional beam geometry alone remains descriptive unless enabled.
- Generated an acquisition-specific exposure mask from the independent directional beam frame and skip attenuation integration for rays outside the field.
- Preserved unexposed-pixel primary-signal semantics through physics conversion, projection caching, DetectorImage presentation, and the active NPZ package workflow.
- Persisted directional beam geometry and collimation mode in scene files, preserving compatibility with legacy scenes and NPZ packages without masks.
- Kept parallel-beam projection unrestricted; enabled physical collimation in parallel mode is rejected explicitly.

## 0.5.0

- Added optional `RectangularBeamGeometry` to represent the tube-derived beam axis, rectangular field orientation, collimator width and height, and 1000 mm field reference distance.
- Mapped beam positions and directions from browser station frame S into the `VirtualXRay` reference frame R using the accepted rigid-transform conventions.
- Populated and validated beam geometry through the existing Device Adapter path, including rollback on failed geometry rebuilds.
- Preserved protocol v1 and existing projection behavior; the beam geometry does not mask or suppress generated projection rays.

## 0.4.0

- Added an optional browser Device Server, controlled from the virtRTG plugin menu and disabled by default.
- Integrated the protocol-v1 Device Adapter and geometry mapper into the plugin.
- Added synchronization of source and detector geometry to the uniquely selected `VirtualXRay`, with geometry validation and rollback on rebuild failure.
- Routed accepted geometry updates to the scene through queued Qt signals.
- Added automatic server cleanup on plugin unload and application shutdown.
- Added separate menu status indicators for server lifecycle and geometry synchronization.
