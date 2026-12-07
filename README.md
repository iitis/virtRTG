# virtRTG

virtRTG is a Python plugin for [pyDpVision](https://github.com/pojdulos/pyDpVision) that generates synthetic X-ray projection images from transformation-aware anatomical scenes. It is intended for research, methodological experiments, and simulation-based education, not clinical diagnosis or calibrated radiographic exposure prediction.

## Concept

A single scene may combine CT/CBCT volumes, segmented structures, surface meshes, dental scans, landmarks, and motion objects. Geometry and anatomy are independently transformable. Projection images can therefore be generated for alternative anatomical configurations under the same imaging geometry without first resampling all data into a single volume.

## Capabilities

- Cone-beam and parallel-beam geometry, configurable detector dimensions and pixel spacing, depth clipping, quality profiles, and geometry presets.
- Volumetric sampling and Siddon-style voxel traversal; analytic ray–triangle and experimental detector-space mesh backends.
- Native `int16`, `uint16` and `float32` voxel storage shared with the host without an additional full-volume adapter copy. Other dtypes retain the float32 conversion path; inactive preprocessing avoids full-volume statistics estimation.
- Configurable scalar-to-attenuation mapping, primary line integrals and simplified Beer–Lambert intensity conversion; optional material response and distance-related terms.
- Independent rectangular beam orientation and field size, steering and roll; optional physical collimation for cone-beam projections.
- Transformation-aware source discovery, motion-frame selection, per-source projection diagnostics, and projected landmarks and annotations.
- Separate `DetectorImage` workspace objects with raw, digital, and film-like presentation modes, windowing, transfer curves, optional local contrast enhancement, and experimental exposure fusion.
- Scene import/export, ATMDL integration, numeric projection packages, and local WebSocket device integration.

## Installation

This version is a host plugin, not a standalone application or pip-installable distribution. Use a compatible pyDpVision checkout. From its root, place this repository in `plugins/virtRTG` (preserve the directory name and capitalization), for example:

```sh
git clone https://github.com/iitis/virtRTG.git plugins/virtRTG
python -m pip install -r plugins/virtRTG/requirements.txt
```

If that directory already exists, use the existing plugin checkout instead of cloning over it. Install the host's own dependencies first and use its Python environment. The plugin requirements include NumPy, SciPy, OpenCV, pydicom, PyOpenGL, PyQt5 and websockets. A minimum compatible host revision has not been established for this snapshot; use a host providing the required scene objects, parser extensions and plugin interfaces.

Start the host from its root:

```sh
python main.py
```

Load virtRTG using the host's plugin mechanism if it is not already loaded.

## Typical workflow

1. Load a volume or mesh and create a projection object with **Create RTG** in the virtRTG plugin menu.
2. Arrange anatomical objects under the `VirtualXRay` subtree, with transforms as needed.
3. Select `VirtualXRay` and configure the detector, source geometry, projection mode, sampling, physics and optional collimation.
4. Choose **Run simulation**. The resulting `DetectorImage` is created or refreshed in the workspace.
5. Select the image or use **Open detector** to inspect it. Adjust presentation without repeating the attenuation integration.
6. Export numerical data for quantitative analysis or use **Save PNG** to save the displayed image.

Keep source voxel data, geometry, metadata and projection parameters stable during each projection. They may change between projections; newly built adapters use the current data and configuration.

For comparable experiments, retain the geometry, material mapping, projection mode, sampling settings and anatomical transforms. Use numerical line-integral or detector-signal data rather than independently windowed display images when comparing values.

## Saving and exchanging data

| Format | Purpose and limitations |
| --- | --- |
| `.vxrscene.xml` | Plugin scene description: geometry, supported subtree objects and configuration. Anatomical source data are referenced by file links, not embedded; keep the referenced files available. |
| ATMDL | Host scene integration for `VirtualXRay` and its settings. Standalone `DetectorImage` objects are intentionally skipped by this exporter. |
| `.npz` | Detector projection package, including available composited and per-source layers, presentation settings, annotations and exposure mask. |
| `.npy`, `.txt`, `.csv`, `.tsv` | Individual numeric 2D arrays. These do not replace the richer projection package or scene description. |
| PNG | Display image with presentation applied, not the original floating-point signal. |

Use **Import RTG** for a plugin scene description and **Import Projection** for an existing detector array or package. Scene export/import is also available from the `VirtualXRay` context menu.

## Browser device integration

The optional **Start Device Server** action starts a local WebSocket listener at `ws://127.0.0.1:8765`. It is disabled by default. A compatible client using protocol `virtualrtg.device` version 1 can update source, detector, beam and phantom geometry and request an acquisition.

Exactly one `VirtualXRay` must be selected. The working acquisition path is cone-beam projection; the result remains in pyDpVision. An accepted protocol response acknowledges a request, not completion of a projection. Browser-requested parallel projection is currently incompatible with the automatically enabled physical collimation. Generator settings are validated but do not alter the projection physics; table pose is not applied. The service is intended for local, trusted use, without authentication or multi-user scene isolation.

Use **Stop Device Server** to close the listener. See [architecture and device integration](docs/ARCHITECTURE.md) for details.

## Architecture

| Module | Responsibility |
| --- | --- |
| `pluginMain.py` | Host lifecycle, menus, workspace integration and scene actions |
| `virtualXRay.py` | Acquisition configuration, scene traversal, transforms, projection orchestration and cache |
| `xray/xrayProjection.py` | Geometry, rays, clipping, simplified physics conversion, projector and capture |
| `xray/xrayComponents.py` | Point focal source and ideal rectangular collimator |
| `xray/xrayTransport.py`, `xray/xraySource.py` | Primary attenuation transport and volume/mesh integration |
| `xray/xrayDetector.py` | Ideal identity detector response for total intensity output |
| `detectorImage.py`, `xray/xrayPresentation.py` | Detector data, presentation, layers and image packages |
| `xray/xrayAnnotationOverlay.py`, `gui/` | Projected annotations, property panels and detector viewer |
| `sceneFormat.py` | Plugin XML and ATMDL serialization |
| `device_link/` | Protocol validation, coordinate mapping, WebSocket server and Qt bridge |

See [architecture](docs/ARCHITECTURE.md), [presentation-layer documentation (Polish)](docs/PRESENTATION_LAYER_PL.md) and [algorithmic attribution](docs/THIRD_PARTY_ATTRIBUTION.md).

## Testing and scientific limitations

The repository includes numerical regression tests, scene and projection-package round trips, Qt property-panel checks, and device-link tests. Run them in a compatible host checkout as described in [tests/README.md](tests/README.md). Synthetic demos and performance helpers are in `benchmark.py`.

This snapshot represents version 0.10.0. The volumetric preparation and storage changes were checked with numerical regression and synthetic performance measurements. The earlier device-driven acquisition (0.7.0) was manually checked only; automated verification of the full browser-to-plugin path remains incomplete. See [CHANGELOG.md](CHANGELOG.md).

The model is deliberately simplified: it does not provide calibrated photon counts, realistic focal-spot blur, scatter or detector noise. Material mappings and some mesh backends are experimental. Film-like presentation and exposure fusion are visualization operations, not additional physical exposures. No clinical validation is claimed.

## Related research

Pojda D., Domino K., Tarnawski M., Tomaka A.A.  
*Transformation-driven generation of comparable projection images from multimodal anatomical scenes.*

The manuscript describes the methodological foundations of the plugin. A formal bibliographic reference can be added when available.

## License

Version 0.7.0 and later are distributed under the [Apache License, Version 2.0](LICENSE) (SPDX: `Apache-2.0`). See [NOTICE](NOTICE) for copyright and licensing history and [third-party attribution](docs/THIRD_PARTY_ATTRIBUTION.md) for algorithmic references.

Previously distributed MIT-licensed versions remain available under their original terms. The [original MIT notice and license](docs/LEGACY_MIT_LICENSE.txt) are retained for historical code and applicable prior permissions. External dependencies retain their own licenses.
