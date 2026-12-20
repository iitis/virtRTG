# virtRTG tests

The tests cover numerical projection behavior, data interchange and selected Qt/device integration paths. They are plugin-local but currently rely on pyDpVision's package structure and several host classes. A standalone clone is not sufficient.

## Running the suite

Use a compatible pyDpVision checkout with this plugin at `plugins/virtRTG`. The tests import both host packages (from the checkout root) and plugin-local modules (from the plugin root). Set both import paths. On Windows, import Open3D before pytest so its native runtime initializes before Qt is loaded:

```powershell
python -m pip install -r plugins/virtRTG/requirements.txt
python -m pip install pytest
$env:PYTHONPATH = "plugins/virtRTG;."
.venv\Scripts\python.exe -c "import open3d; import pytest; raise SystemExit(pytest.main(['-q', 'plugins/virtRTG/tests']))"
```

The host dependencies must also be installed. The host checkout root is `.` and the plugin root is `plugins/virtRTG`. For Linux/macOS, set both paths using `PYTHONPATH=plugins/virtRTG:.`; use the compatible environment's Python executable and import `open3d` before invoking pytest. For a headless environment, try the Qt offscreen platform before starting pytest:

```powershell
$env:QT_QPA_PLATFORM = "offscreen"
$env:PYTHONPATH = "plugins/virtRTG;."
.venv\Scripts\python.exe -c "import open3d; import pytest; raise SystemExit(pytest.main(['-q', 'plugins/virtRTG/tests']))"
```

On Linux/macOS, the equivalent is:

```sh
QT_QPA_PLATFORM=offscreen PYTHONPATH=plugins/virtRTG:. python -c "import open3d; import pytest; raise SystemExit(pytest.main(['-q', 'plugins/virtRTG/tests']))"
```

Some device tests open local loopback sockets on temporary ports. An environment that disallows local listeners cannot run those tests normally. Offscreen Qt does not establish that the real OpenGL viewer works.

## Coverage

| Tests | Focus |
| --- | --- |
| `test_geometry.py`, `test_physics_model.py` | Geometry, clipping, scalar preprocessing and simplified physics |
| `test_projection_additional.py` | Projection and capture, quality, per-source diagnostics, masks, motion, detector packages and presentation |
| `test_source_helpers.py` | Export normalization, ray–triangle intersections and BVH consistency |
| `test_presentation.py`, `test_overlay_and_helpers.py` | Display transforms, annotations and helper functions |
| `test_volumetric_native_storage.py`, `test_volumetric_preprocessor.py` | Native array sharing, dtype conversion, source writability, interpolation, Siddon and preprocessing statistics |
| `test_projection_interpolated_quadrature_r01.py` | Centered support, nextafter nearest/Siddon ownership, historical cubic reconstruction, independent linear-field and high-order cubic integration references, nearest-to-Siddon convergence, mixed sampled/Siddon/mesh captures, generic interval midpoint edge cases, progress callbacks and exact sampled-volume work counts across batches |
| `test_xray_components.py`, `test_xray_transport.py` | Tube, collimator and transport component contracts |
| `test_collimation_controls.py` | Beam alignment, roll/steering, exposure masks, Qt controls and scene persistence |
| `test_scene_format.py`, `test_atmdl_integration.py` | Scene serialization, host parser registration, and round trips |
| `device_link/` | Protocol validation, coordinate mapping, WebSocket lifecycle and selected Qt bridge behavior |

For a focused check:

```sh
python -m pytest plugins/virtRTG/tests/unit/device_link -q
python -m pytest plugins/virtRTG/tests/unit/test_projection_additional.py -q
```

The deliberately skipped `test_source_skeleton.py` contains placeholders for future source-specific tests; a skip is not proof of correctness.

## Verification scope

The historical 0.6.x comparison with 79 frozen internal reference arrays is documented in the changelog. Those reference files and the original comparison harness are not distributed in this publication snapshot. The included unit tests are a separate set of checks.

The 1.21.1 accepted development baseline recorded 342 passed, 5 skipped and 10 subtests. The public suite excludes a private diagnostic-dependent test; these counts refer to the development baseline, not a fresh public-suite run.

The 0.10.0 development baseline recorded 64 focused native-storage tests and a combined VirtRTG/VolumeToCAD regression run of 263 passed, 6 skipped and 10 subtests. These are historical results from the compatible host environment, not a fresh run or a count of the standalone plugin suite. Synthetic performance results depend on hardware, input and sampling mode.

The 0.7.0 device-driven acquisition was checked manually, without a new automated test run at that stage. Later volume regressions do not establish end-to-end browser acquisition correctness.

Recommended desktop checks include creating a small anatomical scene, comparing repeated cone and parallel projections with collimation disabled where appropriate, checking rectangular masks and steering, exporting and reimporting a projection package, and verifying scene reload with source files present. For browser integration, check pose updates, cone-beam acquisition, selection errors, and server shutdown. The browser does not receive image data in this version.

No test result in this document is a claim of clinical or radiometric validation.
