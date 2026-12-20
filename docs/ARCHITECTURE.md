# Architecture and data flow

This description records the implemented projection architecture, including the supported volumetric and mesh projection behavior in version 1.21.1.

## Scene and acquisition configuration

The host workspace owns anatomical objects and their transforms. `VirtualXRay` is the authoritative scene object for acquisition configuration, source discovery, geometry and serialization. Mesh and volumetric descendants become projection sample sources; motion-frame selection can change their effective transforms.

Detector geometry is described in the local reference frame of `VirtualXRay`: position, orientation, dimensions and spacing. The reference-to-world transform is applied during projection. Geometry presets are stored in `presets/xray_geometry_presets.json`. All distances in the projection geometry are in millimeters.

`XRayTube` and `XRayCollimator` are runtime configuration components built from the scene object. The cone-beam focal source is a single point (N=1), not a finite-spot distribution. The collimator defines an independent rectangular angular field, with steering and roll. When physical collimation is enabled, detector pixels outside the field are excluded from attenuation integration. Parallel projection is supported without physical rectangular collimation.

## Projection pipeline

```text
VirtualXRay + scene objects and transforms
  -> acquisition configuration / source discovery
  -> detector pixel centers, rays, clipping and exposure mask
  -> XRayTransportModel + volume / mesh sample sources
  -> total and per-source primary line integrals
  -> simplified physics conversion (integral or intensity)
  -> ideal XRayDetector (total intensity only)
  -> XRayProjectionCapture / VirtualXRay cache
  -> DetectorImage: presentation, transfer curve, masks and overlays
```

`xrayProjection.py` coordinates ray setup, clipping, physics conversion and capture. `XRayTransportModel` integrates prepared rays against the sources in `xraySource.py`; sampled-volume, Siddon-style, analytic BVH mesh, and detector-space projected mesh paths are retained. The transport result includes total and per-source primary integrals and optional timing/work statistics, including the effective mesh backend and any singularity fallback reason.

Primary attenuation is represented by line integrals. Intensity mode uses a simplified Beer–Lambert-type mapping with configurable terms; integral output also retains legacy conversion semantics. For direct attenuation comparisons, use the explicit line-integral capture layer. `XRayDetector.record()` is an identity operation that returns total intensity without a new copy. It does not simulate calibrated fluence, detector electronics, noise or blur. Per-source diagnostics and integral output are not passed through that detector component.

The `VirtualXRay` cache stores projection results and annotations. `DetectorImage` is a separate host workspace object for inspecting numerical data and applying presentation. Changes to its window, tone curve or presentation mode do not change the underlying attenuation integration. Exposure fusion combines presentation variants of one signal, not separate acquisitions.

## Volumetric storage and source lifetime

Volumetric sources share the host's native `int16`, `uint16` and `float32` arrays without an additional full-volume adapter copy. Other dtypes retain the established float32 conversion path. The source adapter does not mutate voxels or change the source array's writable flag. Interpolated samples and active preprocessing retain float32 scalar semantics; cubic prefiltering and active percentile estimation can still allocate substantial temporary arrays.

Absent or inactive scalar preprocessing does not estimate full-volume statistics. Active preprocessing statistics are refreshed when the configuration changes, including in retained Siddon sources. Construct a new adapter after source edits when updated statistics are required.

The source data, geometry, metadata and projection parameters must remain stable for the duration of a projection. Changes between projections are allowed; newly constructed adapters use current source state. The adapter is not a detached snapshot, and this contract does not introduce locking, mutation tracking, copy-on-write or persistent adapter caching.

## Regular-grid support and Siddon integration

Volumetric X-ray sources require an explicit orthogonal `RegularGridGeometry` (G1); a fitted affine from slice-stack classification and unsupported geometry are not substituted. The composed intrinsic and scene affine maps integer XYZ indices to sample centers while arrays remain ZYX. Siddon assigns each voxel the half-open cell `[k - 0.5, k + 0.5)`, clips each source's ray against its own full cell support in index space, and integrates physical world-millimeter chord lengths across half-integer boundary planes. The world AABB is only a conservative broad phase. Siddon is independent of `step_mm`.

Nearest reconstruction assigns centered cells by comparing coordinates against the exact half-integer faces; this preserves half-open positive-side ownership even for representable points immediately adjacent to a face. Siddon uses the same ownership rule for parallel rays. Linear reconstruction retains trilinear interpolation. Cubic reconstruction retains the historical SciPy order-3 B-spline prefilter with `mode='constant'`; changing that mode changes reconstructed values inside the sample-center domain. Linear and cubic coordinates inside physical support are edge-extended by clamping interpolation coordinates to the first or last sample center, including the outer half cells. Scalar queries outside support return the configured fill after scalar preprocessing, scale and bias. Physical attenuation is forced to zero outside support after scalar-to-attenuation conversion and source attenuation multiplication.

Sampled volumetric transport clips each source independently, divides each positive ray chord into source-local segments no longer than `step_mm`, samples at each segment midpoint and weights the last partial segment by its actual length. Generic sampled adapters use the same source-local midpoint rule: adapters can provide `clip_ray_intervals`, while other adapters use their `bounds_world()` AABB intersected with the prepared detector interval. Every valid positive interval receives at least one segment; zero-length intervals are inactive. This makes quadrature phase independent of scene bounds and other sources. The Siddon backend remains a direct centered-cell integral. Sampling is a midpoint approximation and is not expected to equal Siddon for nonconstant fields at finite step size.

For each capture, the zero-based position of an adapter occurrence in the input source list is its identity. Repeated adapters, repeated anatomical objects, and repeated labels remain separate additive contributions. Capture layers, statistics, cache payloads and exported per-source images retain that occurrence index. Package imports reject duplicate same-stage layers, conflicting labels/types for one index, and cache payloads with duplicate indices because those records cannot be attributed unambiguously.

### Accepted material composition contract

Primary attenuation transport is additive across enabled source occurrences. Each occurrence contributes its own mapped attenuation field and line integral; the total is their sum. Source configurations and attenuation coefficients must be physically meaningful for the intended application. The simulator does not infer exclusive material occupancy, deduplicate overlapping sources, apply material priorities, or normalize source weights. Material windows configure a source's scalar-to-attenuation mapping and are not automatically normalized material fractions.

Phantom preparation is responsible for resolving exclusive material occupancy and duplicate anatomical representations. Visualization-only or redundant sources can be excluded with the existing source-enable setting. When the intended voxel attenuation model is piecewise constant, Siddon is the recommended backend for exact cell-chord integration. Nearest, linear and cubic volume reconstruction define different sampled fields; a volume and a geometrically aligned mesh are equivalent only when their represented attenuation fields and ray model agree. In particular, interpolation can differ from a sharp mesh at subvoxel boundaries. Detector-space projection agreement alone does not establish spatial registration.

Mesh shell mode remains a thin-surface approximation, not a finite-thickness replacing material. Automated phantom preparation, spatial conflict diagnostics, runtime material replacement for moving embedded objects and advanced material-basis composition are deferred. This contract does not establish calibrated spectra, detector response, dose, clinical accuracy or general physical validity.

### Mesh transport

Mesh crossing tolerances are independent of `step_mm`. Float64 hit distances are clustered only at a scale-aware roundoff tolerance; the implementation cannot recover detail already lost when source vertices were stored as float32. Coplanar duplicate triangle hits are reduced to one crossing. For shells, ambiguous noncoplanar coincidences select the most transverse face, with triangle index breaking ties. For solids, clusters with coherent transverse face signs preserve a single crossing, including crossings through shared vertices and non-coplanar edges. Mixed-sign clusters or vertex contacts with tangent/mixed incident-face signs are treated as tangencies or unresolved topology and do not define material intervals. The face-normal coincidence tolerance accounts for float32 normal storage; these deterministic policies are not a general symbolic perturbation or mesh-repair rule.

In solid mode, signed geometric crossings form complete interior intervals before clipping to the physical half-ray and depth interval. A leading exit without a preceding entry remains uncertain and contributes no inferred material. Point-only AABB contacts remain broad-phase candidates for discrete shell crossings, but do not define positive-length solid support. Mesh surface ownership uses explicit source-to-detector/depth limits, separately from scene AABB candidate intervals. For cone-beam meshes, the detector endpoint is parameterized by the float64 intersection of the actual ray direction with the detector plane; this keeps endpoint ownership consistent with float64 triangle parameters despite separately rounded float32 Euclidean distances. Broad-phase mesh candidates are dispatched separately from physically clipped volume rays, and volumetric integration retains its accepted 1.17.0 support and quadrature inputs. Legacy generic sampled adapters retain their positive-length requirement even when a shell causes a point-only mesh candidate to be considered.

Both mesh backends share the thin-shell normal-thickness approximation `thickness / max(abs(dot(face_normal, ray_direction)), 0.08)`. Shell crossings use the closed physical interval, including both endpoints. Projected shell path-length diagnostics include `thickness` and are stored in millimetres; when analytic comparison is enabled, the analytic path map is exported separately. The legacy configured minimum incidence cosine rejects shell hits in both backends, but never filters solid crossings. This replaces the earlier constant effective BVH path per crossing; oblique BVH outputs can change. Projected outputs can also change where interpolated vertex normals previously affected gain. The model approximates a surface and does not represent a finite-thickness shell volume. Projected rasterization and the stack cache use the runtime focal point. A controlled BVH fallback is used if the mesh intersects the projection singularity plane or the focal point lies inside the mesh bounds; these reasons are exposed in per-source diagnostics.

The transport processes volume rays in batches of at most 4096 and does not retain detector-sized start/end interval arrays per volume source. For a sampled cubic source, SciPy's historical constant-mode spline coefficients are prepared at most once on first use in a projection, reused across that source's ray batches, and released when the projection returns. The float64 coefficient array is full-volume temporary storage; no persistent source cache is kept. In the configured SciPy 1.17.1, constant mode requires no prefilter padding, unlike nearest mode's 12-sample padding on every side. Backend progress callbacks remain below 1.0; the transport coordinator reports 1.0 once after all source integrals are accumulated, including for an empty capture. Duplicate support clipping and detector-sized output maps remain performance considerations; broad refactoring is deferred.

An empty volumetric source has no physical AABB. A projector scene with no nonempty source support reports no scene bounds and traces no source rays; it does not create a point-sized box at the world origin. Exposed pixels retain the configured no-attenuation output (zero line integral or unit intensity), while collimator-excluded pixels remain unexposed. Adding an empty volume does not change nonempty source contributions.

Each `VolumetricXRaySource` snapshots the immutable host geometry and its composed affine when the adapter is constructed. Replacing geometry on the host volume does not mutate an existing adapter; construct a new adapter to use the replacement geometry.

## Persistence and reproducibility

`sceneFormat.py` writes plugin scene XML (format version 2) and registers ATMDL support through the host parser. Source meshes and volumes are linked to external data. The XML loader can create missing-source placeholders; inspect the scene after reload and do not treat a placeholder as valid anatomy. The XML representation is not a self-contained archive of the original data or a substitute for exporting complete projection packages.

ATMDL persists the `VirtualXRay` configuration and supported child objects but skips `DetectorImage` itself. Use NPZ for detector data. A detector package may retain multiple numeric layers, exposure mask, annotations, presentation parameters and metadata. Single-array files do not preserve that full context. PNG captures the display representation.

For a reproducible experiment, retain the original anatomy, transforms, projection geometry, material mapping, output mode, integration settings, relevant software revisions and numerical results. Use the same display settings only when comparing visual appearance.

## Browser Device Link

`device_link/server.py` runs an optional asyncio WebSocket server on a dedicated thread, disabled until started. Its default endpoint is `ws://127.0.0.1:8765`. The current protocol is `virtualrtg.device`, version 1.

- `device_adapter.py` validates messages and maintains state per connection.
- `virtualrtg_geometry.py` maps station frame S to the local reference frame R, using millimeter projection coordinates. The host world transform is not applied a second time.
- `integration.py` uses queued Qt signals to apply geometry and run acquisition on the GUI thread. Geometry updates target exactly one selected `VirtualXRay`. Phantom pose is applied through a dedicated child transform, retaining anatomy-local transforms.
- `pluginMain.py` creates or refreshes the corresponding workspace detector image and reports lifecycle and geometry/acquisition status.

Accepted `device.pose` and `state.update` messages update geometry; an accepted `acquisition.request` schedules a projection locally. The acknowledgement is sent before GUI execution and is not a guarantee of success. The acquisition uses the currently selected scene and previously applied geometry, not an isolated per-client scene snapshot. It temporarily sets projection mode and enables physical collimation, then restores those settings.

### Current boundaries

The default cone-beam acquisition path was manually checked. Although the request parser accepts a `parallel` projection parameter, execution enables physical collimation and the projector rejects that combination. Use cone-beam requests in this snapshot. Generator values (kVp, mA, exposure time and mAs) are validated but are not connected to projection physics; the table pose is not applied.

The browser receives protocol responses, not detector pixels or a final acquisition-completion response. The local listener has no authentication or TLS configuration in this implementation. Connection-local protocol state does not imply isolated scene state: clients share the selected host object. Do not expose it directly to an untrusted network or use it as a multi-user educational backend. Projections run on the GUI thread and may block it during computation.

## Extension boundaries

The modular tube, collimator, transport and detector interfaces provide places to extend the model. Finite focal spots, more realistic spectral/transport effects, calibrated detector response, asynchronous acquisition and multi-user result delivery are not implemented by these interfaces alone. Such changes require explicit numerical and integration validation.
