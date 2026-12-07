# Architecture and data flow

This description applies to virtRTG 0.10.0 and distinguishes implemented features from extension points.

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

`xrayProjection.py` coordinates ray setup, clipping, physics conversion and capture. `XRayTransportModel` integrates prepared rays against the sources in `xraySource.py`; the existing sampled-volume, Siddon-style and mesh backends are retained. The transport result includes total and per-source primary integrals and optional timing/work statistics.

Primary attenuation is represented by line integrals. Intensity mode uses a simplified Beer–Lambert-type mapping with configurable terms; integral output also retains legacy conversion semantics. For direct attenuation comparisons, use the explicit line-integral capture layer. `XRayDetector.record()` is an identity operation that returns total intensity without a new copy. It does not simulate calibrated fluence, detector electronics, noise or blur. Per-source diagnostics and integral output are not passed through that detector component.

The `VirtualXRay` cache stores projection results and annotations. `DetectorImage` is a separate host workspace object for inspecting numerical data and applying presentation. Changes to its window, tone curve or presentation mode do not change the underlying attenuation integration. Exposure fusion combines presentation variants of one signal, not separate acquisitions.

## Volumetric storage and source lifetime

Volumetric sources share the host's native `int16`, `uint16` and `float32` arrays without an additional full-volume adapter copy. Other dtypes retain the established float32 conversion path. The source adapter does not mutate voxels or change the source array's writable flag. Interpolated sampling and active preprocessing statistics retain float32 semantics; cubic prefiltering and active percentile estimation can still allocate substantial temporary arrays.

Absent or inactive scalar preprocessing does not estimate full-volume statistics. Active preprocessing statistics are refreshed when the configuration changes, including in retained Siddon sources. Construct a new adapter after source edits when updated statistics are required.

The source data, geometry, metadata and projection parameters must remain stable for the duration of a projection. Changes between projections are allowed; newly constructed adapters use current source state. The adapter is not a detached snapshot, and this contract does not introduce locking, mutation tracking, copy-on-write or persistent adapter caching.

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
