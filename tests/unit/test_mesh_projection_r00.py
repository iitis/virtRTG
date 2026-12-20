"""Independent checks for mesh crossing reduction in VirtRTG 1.18.0."""

from dataclasses import replace

import numpy as np
from dpVision import Mesh, Volumetric
from dpVision.volumeGeometry import RegularGridGeometry
from plugins.virtRTG.xray.xraySource import (
    MeshXRaySource,
    XRaySampleSource,
    _clip_solid_intervals,
    _merge_surface_crossings,
    _solid_intervals_from_crossings,
    _vertex_ambiguous_crossing_mask,
)
from plugins.virtRTG.xray.xrayProjection import (
	RectangularBeamGeometry, XRayPhysicsModel, XRayProjectionConfig,
	XRayProjectionGeometry, XRayProjector,
)
from plugins.virtRTG.xray.xrayComponents import FocalSpotSamples, XRayTube
from plugins.virtRTG.xray.xraySource import VolumetricXRaySource
from plugins.virtRTG.xray.xrayTransport import XRayTransportModel
from plugins.virtRTG.xray import xraySource as mesh_source_module


class _UnitPhysics:
    def scalar_to_mu(self, values):
        return np.ones_like(values, dtype=np.float64)


def test_vertex_classifier_converts_only_inspected_triangle_and_incident_normals():
	"""Per-ray vertex checks must not cast full mesh arrays to float64."""
	class ArrayAccessSpy:
		def __init__(self, value):
			self.value = value
			self.full_array_conversions = 0

		def __len__(self):
			return len(self.value)

		def __getitem__(self, item):
			return self.value[item]

		def __array__(self, dtype=None, copy=None):
			self.full_array_conversions += 1
			return np.asarray(self.value, dtype=dtype)

	triangles = ArrayAccessSpy(np.asarray([[[0, 0, 0], [1, 0, 0], [0, 1, 0]]], dtype=np.float32))
	normals = ArrayAccessSpy(np.asarray([[0, 0, 1]], dtype=np.float32))
	mask = _vertex_ambiguous_crossing_mask(
		[-1, 0, 0], [1, 0, 0], [1.0], [0], triangles,
		np.asarray([[0, 1, 2]], dtype=np.int32), np.asarray([0, 1, 2, 3]),
		np.asarray([0, 0, 0]), normals,
	)
	assert mask.tolist() == [True]
	assert triangles.full_array_conversions == 0
	assert normals.full_array_conversions == 0


def _box():
    mesh = Mesh()
    vertices = [
        (-1, -1, -1), (1, -1, -1), (1, 1, -1), (-1, 1, -1),
        (-1, -1, 1), (1, -1, 1), (1, 1, 1), (-1, 1, 1),
    ]
    for vertex in vertices:
        mesh.addVertex(*vertex)
    # Keep the independent 3-D slab fixture explicit across host Vertex APIs.
    mesh.m_vertices = np.asarray(vertices, dtype=np.float32)
    for face in (
        (0, 2, 1), (0, 3, 2), (4, 5, 6), (4, 6, 7),
        (0, 1, 5), (0, 5, 4), (3, 7, 6), (3, 6, 2),
        (0, 4, 7), (0, 7, 3), (1, 2, 6), (1, 6, 5),
    ):
        mesh.addFace(list(face))
    return mesh


def _scaled_e2_box_source(*, triangles=None, vertex_order=None):
	"""Build the preserved E2G08 closed box using the accepted mesh adapters."""
	mesh = _box()
	if triangles is not None:
		mesh.m_faces = np.asarray(triangles, dtype=np.int32)
	if vertex_order is not None:
		vertex_order = np.asarray(vertex_order, dtype=np.int32)
		inverse_order = np.empty_like(vertex_order)
		inverse_order[vertex_order] = np.arange(len(vertex_order), dtype=np.int32)
		mesh.m_vertices = mesh.m_vertices[vertex_order]
		mesh.m_faces = inverse_order[mesh.m_faces]
	transform = np.eye(4, dtype=np.float64)
	transform[:3, :3] = np.diag([4.0, 3.0, 2.5])
	transform[:3, 3] = [18.0, 16.0, 0.0]
	return MeshXRaySource(
		mesh,
		global_transform=transform,
		mode="solid",
		backend="analytic_bvh",
		scalar_value=1.0,
		attenuation_multiplier=0.08,
	)


def _integrate_mesh_lines(source, origins, directions, *, starts=None, ends=None, ownership_starts=None, ownership_ends=None):
	"""Call the production mesh adapter with finite world-space ray intervals."""
	origins = np.asarray(origins, dtype=np.float64)
	directions = np.asarray(directions, dtype=np.float64)
	count = len(origins)
	values, _ = source.ray_integral_world(
		origins,
		directions,
		np.zeros(count, dtype=np.float64) if starts is None else np.asarray(starts, dtype=np.float64),
		np.full(count, 20.0, dtype=np.float64) if ends is None else np.asarray(ends, dtype=np.float64),
		_UnitPhysics(),
		0.25,
		ownership_t_starts=ownership_starts,
		ownership_t_ends=ownership_ends,
	)
	return values


def _l_prism():
	"""Build a concave L-shaped prism with a closed, consistently oriented surface."""
	mesh = Mesh()
	polygon = np.asarray(
		[[0.0, 0.0], [2.0, 0.0], [2.0, 1.0], [1.0, 1.0], [1.0, 2.0], [0.0, 2.0]],
		dtype=np.float32,
	)
	vertices = np.asarray(
		[[x, y, z] for z in (-1.0, 1.0) for x, y in polygon],
		dtype=np.float32,
	)
	for vertex in vertices:
		mesh.addVertex(*vertex)
	mesh.m_vertices = vertices
	faces = []
	for index in range(1, len(polygon) - 1):
		faces.append((0, index + 1, index))
		faces.append((len(polygon), len(polygon) + index, len(polygon) + index + 1))
	for index in range(len(polygon)):
		next_index = (index + 1) % len(polygon)
		low_a, low_b = index, next_index
		high_a, high_b = len(polygon) + index, len(polygon) + next_index
		faces.extend(((low_a, low_b, high_b), (low_a, high_b, high_a)))
	for face in faces:
		mesh.addFace(list(face))
	return mesh


def _integrate_box(start, end, *, origin=(0, 0, 0), direction=(1, 0, 0), step=0.25):
    source = MeshXRaySource(_box(), mode="solid", backend="analytic_bvh", scalar_value=1.0)
    values, _ = source.ray_integral_world(
        np.asarray([origin], dtype=np.float32), np.asarray([direction], dtype=np.float32),
        np.asarray([start], dtype=np.float64), np.asarray([end], dtype=np.float64),
        _UnitPhysics(), step,
    )
    return float(values[0])


def _plane_mesh():
    mesh = Mesh()
    vertices = [(-500, -500, 0), (500, -500, 0), (500, 500, 0), (-500, 500, 0)]
    for vertex in vertices:
        mesh.addVertex(*vertex)
    mesh.m_vertices = np.asarray(vertices, dtype=np.float32)
    mesh.addFace([0, 1, 2])
    mesh.addFace([0, 2, 3])
    return mesh


def _integrate_plane(backend, angle_degrees=0.0, incidence_threshold=0.0, vertex_normal=None):
    mesh = _plane_mesh()
    mesh.xray_projected_min_abs_cos = float(incidence_threshold)
    if vertex_normal is not None:
        mesh.m_vnormals = np.repeat(np.asarray(vertex_normal, dtype=np.float32)[None, :], 4, axis=0)
    source = MeshXRaySource(
        mesh, mode="shell", shell_thickness_mm=0.1,
        backend=backend, scalar_value=1.0,
    )
    theta = np.deg2rad(angle_degrees)
    direction = np.asarray([np.sin(theta), 0.0, np.cos(theta)], dtype=np.float32)
    geometry = XRayProjectionGeometry(
        detector_origin_ref=[0, 0, 5], detector_u_ref=[1, 0, 0],
        detector_v_ref=[0, 1, 0], detector_shape_hw=[1, 1],
        source_position_ref=[10 * np.tan(np.deg2rad(angle_degrees)), 0, -5],
    )
    origins = np.asarray([[0, 0, -5]], dtype=np.float32)
    directions = np.asarray([direction], dtype=np.float32)
    # Analytic backend is the independent angle oracle. For projected mode,
    # use a one-pixel central cone ray to exercise the detector raster stack.
    if backend == "projected_intersection_list":
        origins[:] = geometry.source_position_ref
        directions[:] = np.asarray([0, 0, 5], dtype=np.float32) - origins
        directions /= np.linalg.norm(directions, axis=1, keepdims=True)
    values, _ = source._ray_integral_mesh_intervals(
        origins, directions, np.asarray([0.0]), np.asarray([1000.0]),
        _UnitPhysics(), geometry if backend == "projected_intersection_list" else None,
        None, np.asarray([0], dtype=np.int32) if backend == "projected_intersection_list" else None,
        (1, 1) if backend == "projected_intersection_list" else None, None, (0.0, 1.0),
    )
    return float(values[0]), source


def test_closed_box_uses_complete_interior_before_physical_clipping():
    """Interior-origin and fully interior windows match independent slab lengths."""
    assert _integrate_box(0.0, 5.0) == 1.0
    assert _integrate_box(-0.25, 0.25) == 0.5
    assert _integrate_box(-3.0, -1.5) == 0.0
    assert _integrate_box(0.0, 5.0, origin=(-2, 0, 0)) == 2.0
    assert _integrate_box(0.0, 5.0, origin=(-0.5, 0, 0)) == 1.5
    diagonal = np.asarray([1.0, 0.37, 0.22], dtype=np.float64)
    diagonal /= np.linalg.norm(diagonal)
    np.testing.assert_allclose(_integrate_box(-10.0, 10.0, direction=diagonal),
                               2.0 / np.max(np.abs(diagonal)), rtol=2e-7, atol=1e-8)


def test_step_profile_does_not_enter_mesh_interval_reduction():
    """The geometric reduction depends only on float64 crossings and physical bounds."""
    values = [_integrate_box(0.0, 10.0, step=step) for step in (0.01, 0.25, 1000.0)]
    assert values == [1.0, 1.0, 1.0]


def test_thin_closed_solid_surfaces_remain_distinct_at_every_step_profile():
    """A 0.1 mm analytic slab survives the former quarter-step merge threshold."""
    mesh = _box()
    mesh.m_vertices[:, 2] *= 0.05
    outputs = []
    for step in (0.01, 1.0, 10.0):
        source = MeshXRaySource(mesh, mode="solid", backend="analytic_bvh", scalar_value=1.0)
        result, _ = source.ray_integral_world(
            np.asarray([[0, 0, -1]], dtype=np.float32), np.asarray([[0, 0, 1]], dtype=np.float32),
            np.asarray([0.0]), np.asarray([2.0]), _UnitPhysics(), step,
        )
        outputs.append(float(result[0]))
    np.testing.assert_allclose(outputs, [0.1, 0.1, 0.1], rtol=2e-6, atol=1e-8)


def test_shell_crossings_retain_resolvable_nearby_surfaces():
    """Distinct parallel surfaces closer than the former march tolerance survive."""
    normals = np.asarray([[0, 0, -1], [0, 0, 1], [0, 0, -1]], dtype=np.float64)
    t, tri = _merge_surface_crossings(
        np.asarray([2.0, 2.00001, 4.0]), np.asarray([0, 1, 2]), normals,
        np.asarray([0, 0, 1]),
    )
    np.testing.assert_allclose(t, [2.0, 2.00001, 4.0], rtol=0, atol=1e-12)
    assert len(tri) == 3


def test_shared_coplanar_crossings_reduce_once_and_shell_rule_uses_face_normals():
    """One coplanar crossing is retained and shell gain follows the capped formula."""
    normals = np.asarray([[0, 0, 1], [0, 0, 1]], dtype=np.float64)
    t, tri = _merge_surface_crossings([1.0, 1.0], [1, 0], normals, [0, 0, 1])
    assert t.tolist() == [1.0]
    assert tri.tolist() == [0]
    interval = _clip_solid_intervals(np.asarray([[-2.0, 3.0]]), 0.5, 1.5)
    np.testing.assert_allclose(interval, [[0.5, 1.5]], rtol=0, atol=0)


def test_solid_reduction_does_not_turn_an_uncertain_leading_exit_into_material():
    """An isolated outward crossing cannot imply an unbounded interior interval."""
    intervals = _solid_intervals_from_crossings([2.0], [1.0])
    assert intervals.shape == (0, 2)


def test_shell_normal_thickness_uses_geometric_face_normals_and_grazing_floor():
    """Analytic BVH uses the approved angular model at representative angles."""
    for angle in (0, 60, 85, 89):
        value, _ = _integrate_plane("analytic_bvh", angle)
        expected = 0.1 / max(abs(np.cos(np.deg2rad(angle))), 0.08)
        np.testing.assert_allclose(value, expected, rtol=2e-6, atol=1e-8)
    projected_60, _ = _integrate_plane("projected_intersection_list", 60)
    np.testing.assert_allclose(projected_60, 0.2, rtol=2e-6, atol=1e-8)
    with_wrong_vertices, _ = _integrate_plane("analytic_bvh", 60, vertex_normal=[0, 1, 0])
    np.testing.assert_allclose(with_wrong_vertices, 0.2, rtol=2e-6, atol=1e-8)


def test_planar_shell_projected_backend_runs_and_cache_tracks_runtime_focal_point():
    """An isolated plane remains projectable and cache geometry includes focal position."""
    value, source = _integrate_plane("projected_intersection_list")
    np.testing.assert_allclose(value, 0.1, rtol=1e-6, atol=1e-8)
    geometry = XRayProjectionGeometry(
        detector_origin_ref=[0, 0, 5], detector_u_ref=[1, 0, 0],
        detector_v_ref=[0, 1, 0], detector_shape_hw=[1, 1],
        source_position_ref=[0, 0, -5],
    )
    moved = XRayProjectionGeometry(
        detector_origin_ref=[0, 0, 5], detector_u_ref=[1, 0, 0],
        detector_v_ref=[0, 1, 0], detector_shape_hw=[1, 1],
        source_position_ref=[1, 0, -5],
    )
    assert source._projected_stack_cache_key(geometry, None) != source._projected_stack_cache_key(moved, None)


def test_isolated_planar_shell_is_present_in_raw_capture_without_volume_support():
    """The real projector retains a point AABB candidate for a discrete shell crossing."""
    source = MeshXRaySource(
        _plane_mesh(), mode="shell", shell_thickness_mm=0.1,
        backend="projected_intersection_list", scalar_value=1.0,
    )
    geometry = XRayProjectionGeometry(
        detector_origin_ref=[0, 0, 5], detector_u_ref=[1, 0, 0],
        detector_v_ref=[0, 1, 0], detector_shape_hw=[1, 1],
        source_position_ref=[0, 0, -5],
    )
    physics = XRayPhysicsModel()
    expected = 0.1 * float(physics.scalar_to_mu(np.asarray([1.0], dtype=np.float32))[0])
    capture = XRayProjector([source]).project(geometry, physics, return_stats=True)
    np.testing.assert_allclose(capture.line_integral_image, [[expected]], rtol=2e-6, atol=1e-8)
    assert capture.exposure_mask[0, 0]
    stat = capture.stats.per_source_stats[0]
    assert stat["effective_backend"] == "projected_intersection_list"
    assert stat["fallback_reason"] is None


def test_ordinary_projected_solid_capture_uses_raster_backend_without_fallback():
    """The projected solid path remains active away from focal-plane singularities."""
    source = MeshXRaySource(
        _box(), mode="solid", backend="projected_intersection_list", scalar_value=1.0,
    )
    geometry = XRayProjectionGeometry(
        detector_origin_ref=[0, 0, 5], detector_u_ref=[1, 0, 0],
        detector_v_ref=[0, 1, 0], detector_shape_hw=[1, 1],
        source_position_ref=[0, 0, -5],
    )
    physics = XRayPhysicsModel()
    expected = 2.0 * float(physics.scalar_to_mu(np.asarray([1.0], dtype=np.float32))[0])
    capture = XRayProjector([source]).project(geometry, physics, return_stats=True)
    np.testing.assert_allclose(capture.line_integral_image, [[expected]], rtol=2e-6, atol=1e-8)
    stat = capture.stats.per_source_stats[0]
    assert stat["effective_backend"] == "projected_intersection_list"
    assert stat["fallback_reason"] is None


def test_projected_rasterizer_returns_typed_empty_arrays_for_every_empty_branch():
	"""Every empty raster outcome has the declared int32/float64/int32 dtypes."""
	source = object.__new__(MeshXRaySource)
	context = {
		"detector_shape_hw": (2, 2),
		"detector_origin_world": np.asarray([0, 0, 0], dtype=np.float32),
		"detector_u_world": np.asarray([1, 0, 0], dtype=np.float32),
		"detector_v_world": np.asarray([0, 1, 0], dtype=np.float32),
		"projection_mode": "cone",
		"source_world": np.asarray([0, 0, -1], dtype=np.float32),
	}
	tri_uv = np.asarray([[[-1, -1], [1, -1], [0, 1]]], dtype=np.float32)
	tri_world = np.asarray([[[-1, -1, -2], [1, -1, -2], [0, 1, -2]]], dtype=np.float32)
	cases = [
		(np.asarray([], dtype=np.int32), np.empty((0, 3, 2), dtype=np.float32), tri_world, 0, 0),
		(np.asarray([0], dtype=np.int32), np.asarray([[[0.1, 0.1], [0.2, 0.1], [0.1, 0.2]]], dtype=np.float32), tri_world, 0, 0),
		(np.asarray([0], dtype=np.int32), np.zeros((1, 3, 2), dtype=np.float32), tri_world, 1, 0),
		(np.asarray([0], dtype=np.int32), tri_uv, tri_world, 4, 1),
	]
	for vis_idx, uv, tri_world, expected_candidates, expected_inside in cases:
		source._triangles_world = tri_world
		pixels, parameters, triangles = source._vectorized_rasterize(vis_idx, uv, context)
		assert pixels.dtype == np.int32 and pixels.size == 0
		assert parameters.dtype == np.float64 and parameters.size == 0
		assert triangles.dtype == np.int32 and triangles.size == 0
		assert source._last_raster_counts["raster_candidates"] == expected_candidates
		assert source._last_raster_counts["inside_candidates"] == expected_inside


def test_projected_capture_with_only_off_detector_mesh_returns_zero_contribution():
	"""A true off-detector mesh capture does not fail on an empty raster stack."""
	mesh = _plane_mesh()
	mesh.m_vertices[:, 0] += 1000.0
	source = MeshXRaySource(
		mesh, mode="shell", shell_thickness_mm=0.1,
		backend="projected_intersection_list", scalar_value=1.0,
	)
	geometry = XRayProjectionGeometry(
		detector_origin_ref=[0, 0, 5], detector_u_ref=[1, 0, 0],
		detector_v_ref=[0, 1, 0], detector_shape_hw=[1, 1],
		source_position_ref=[0, 0, -5],
	)
	progress = []
	capture = XRayProjector([source]).project(
		geometry, XRayPhysicsModel(), return_stats=True, progress_callback=progress.append,
	)
	assert capture.source_projections[0].line_integral_image[0, 0] == 0.0
	assert progress[-1] == 1.0
	assert all(left <= right for left, right in zip(progress, progress[1:]))


def test_projected_mixed_visible_and_off_detector_mesh_keeps_visible_contribution():
	"""An empty mesh stack contributes zero while the visible mesh remains intact."""
	visible = MeshXRaySource(
		_plane_mesh(), mode="shell", shell_thickness_mm=0.1,
		backend="projected_intersection_list", scalar_value=1.0,
	)
	off_detector_mesh = _plane_mesh()
	off_detector_mesh.m_vertices[:, 0] += 1000.0
	off_detector = MeshXRaySource(
		off_detector_mesh, mode="shell", shell_thickness_mm=0.1,
		backend="projected_intersection_list", scalar_value=1.0,
	)
	geometry = XRayProjectionGeometry(
		detector_origin_ref=[0, 0, 5], detector_u_ref=[1, 0, 0],
		detector_v_ref=[0, 1, 0], detector_shape_hw=[1, 1],
		source_position_ref=[0, 0, -5],
	)
	physics = XRayPhysicsModel()
	visible_only = XRayProjector([visible]).project(geometry, physics)
	combined = XRayProjector([visible, off_detector]).project(geometry, physics, return_stats=True)
	assert visible_only.line_integral_image[0, 0] > 0.0
	assert combined.source_projections[1].line_integral_image[0, 0] == 0.0
	assert combined.line_integral_image[0, 0] == visible_only.line_integral_image[0, 0]


def test_projected_debug_maps_use_the_corrected_shell_reduction(tmp_path):
    """The active projected diagnostics export corrected angular path data."""
    mesh = _plane_mesh()
    mesh.label = "mesh"
    mesh.xray_debug_export_dir = str(tmp_path)
    mesh.xray_debug_compare_analytic = True
    source = MeshXRaySource(
        mesh, mode="shell", shell_thickness_mm=0.1,
        backend="projected_intersection_list", scalar_value=1.0,
    )
    geometry = XRayProjectionGeometry(
        detector_origin_ref=[0, 0, 5], detector_u_ref=[1, 0, 0],
        detector_v_ref=[0, 1, 0], detector_shape_hw=[1, 1],
        source_position_ref=[0, 0, -5],
    )
    source.ray_integral_world(
        np.asarray([[0, 0, -5]], dtype=np.float32), np.asarray([[0, 0, 1]], dtype=np.float32),
        np.asarray([0.0]), np.asarray([10.0]), _UnitPhysics(), 1.0,
        geometry=geometry, hit_ray_indices=np.asarray([0]), detector_shape_hw=(1, 1),
    )
    names = {path.name for path in tmp_path.glob("*.png")}
    assert "mesh_projected_intersection_list_shell_projected_path_length.png" in names
    assert "mesh_projected_intersection_list_shell_analytic_merged_hit_count.png" in names


def test_runtime_tube_focal_position_drives_projected_stack_and_cache_reuse():
    """Runtime focal overrides and stack cache keys follow actual projector rays."""
    source = MeshXRaySource(
        _plane_mesh(), mode="shell", shell_thickness_mm=0.1,
        backend="projected_intersection_list", scalar_value=1.0,
    )
    geometry = XRayProjectionGeometry(
        detector_origin_ref=[0, 0, 5], detector_u_ref=[1, 0, 0],
        detector_v_ref=[0, 1, 0], detector_shape_hw=[1, 1],
        source_position_ref=[0, 0, -5],
    )
    physics = XRayPhysicsModel()
    projector = XRayProjector([source])
    for focal_x in (1.0, 2.0, 1.0):
        tube = XRayTube(FocalSpotSamples.point((focal_x, 0, -5), "virtual_xray_ref_mm"))
        projector.project_capture(XRayProjectionConfig(geometry, physics, tube_model=tube))
        runtime = XRayProjectionGeometry(
            detector_origin_ref=geometry.detector_origin_ref,
            detector_u_ref=geometry.detector_u_ref,
            detector_v_ref=geometry.detector_v_ref,
            detector_shape_hw=geometry.detector_shape_hw,
            source_position_ref=[focal_x, 0, -5],
        )
        assert source._projected_stack_cache_key(runtime, None) in source._projected_stack_cache
    assert len(source._projected_stack_cache) == 2
    assert geometry.source_position_ref == [0, 0, -5]


def test_projected_singularity_fallback_is_bounded_and_reported():
    """A shell through the source plane uses BVH and records why."""
    mesh = _plane_mesh()
    mesh.m_vertices = mesh.m_vertices + np.asarray([0, 0, -5], dtype=np.float32)
    source = MeshXRaySource(
        mesh, mode="shell", backend="projected_intersection_list", scalar_value=1.0,
    )
    geometry = XRayProjectionGeometry(
        detector_origin_ref=[0, 0, 5], detector_u_ref=[1, 0, 0],
        detector_v_ref=[0, 1, 0], detector_shape_hw=[1, 1],
        source_position_ref=[0, 0, -5],
    )
    source.ray_integral_world(
        np.asarray([[0, 0, -5]], dtype=np.float32), np.asarray([[0, 0, 1]], dtype=np.float32),
        np.asarray([0.0]), np.asarray([10.0]), _UnitPhysics(), 1.0,
        geometry=geometry, hit_ray_indices=np.asarray([0]), detector_shape_hw=(1, 1),
    )
    assert source._last_integral_timing["effective_backend"] == "analytic_bvh"
    assert source._last_integral_timing["fallback_reason"] == "runtime focal point lies inside mesh bounds"


def test_configured_incidence_rejection_is_shared_by_both_shell_backends():
    """Legacy incidence threshold applies equally to BVH and projected shell paths."""
    analytic, _ = _integrate_plane("analytic_bvh", 60, incidence_threshold=0.9)
    projected, _ = _integrate_plane("projected_intersection_list", 60, incidence_threshold=0.9)
    assert analytic == 0.0
    assert projected == 0.0


def test_zero_attenuation_mesh_bounds_do_not_change_individual_mesh_integral():
    """Adding and reordering a zero-mu mesh preserves the raw contribution of A."""
    geometry = XRayProjectionGeometry(
        detector_origin_ref=[0, 0, 5], detector_u_ref=[1, 0, 0],
        detector_v_ref=[0, 1, 0], detector_shape_hw=[1, 1],
        source_position_ref=[0, 0, -5],
    )
    physics = XRayPhysicsModel()
    source_a = MeshXRaySource(_box(), mode="solid", scalar_value=1.0)
    zero_mesh = _box()
    translation = np.eye(4, dtype=np.float32)
    translation[2, 3] = 2.0
    source_b = MeshXRaySource(
        zero_mesh, global_transform=translation, mode="solid", scalar_value=-1000.0,
    )
    alone = XRayProjector([source_a]).project(geometry, physics)
    together = XRayProjector([source_a, source_b]).project(geometry, physics)
    reordered = XRayProjector([source_b, source_a]).project(geometry, physics)
    np.testing.assert_array_equal(alone.source_projections[0].line_integral_image,
                                  together.source_projections[0].line_integral_image)
    np.testing.assert_array_equal(alone.source_projections[0].line_integral_image,
                                  reordered.source_projections[1].line_integral_image)


def test_repeated_mesh_adapter_keeps_occurrence_contributions_and_statistics():
    """A repeated direct mesh adapter retains one result and stat per input slot."""
    geometry = XRayProjectionGeometry(
        detector_origin_ref=[0, 0, 5], detector_u_ref=[1, 0, 0],
        detector_v_ref=[0, 1, 0], detector_shape_hw=[1, 1],
        source_position_ref=[0, 0, -5],
    )
    source = MeshXRaySource(_box(), mode="solid", scalar_value=1.0)
    capture = XRayProjector([source, source]).project_capture(
        XRayProjectionConfig(geometry, XRayPhysicsModel()), return_stats=True,
    )
    assert [entry.source_index for entry in capture.source_projections] == [0, 1]
    np.testing.assert_array_equal(capture.source_projections[0].line_integral_image,
                                  capture.source_projections[1].line_integral_image)
    np.testing.assert_array_equal(capture.line_integral_image,
                                  capture.source_projections[0].line_integral_image + capture.source_projections[1].line_integral_image)
    assert [entry["source_index"] for entry in capture.stats.per_source_stats] == [0, 1]
    assert [entry["source_type"] for entry in capture.stats.per_source_stats] == ["MeshXRaySource"] * 2
    assert all(entry["effective_backend"] == "analytic_bvh" for entry in capture.stats.per_source_stats)


def test_mesh_zero_attenuation_occurrence_does_not_reuse_previous_diagnostics():
	"""A reused adapter's zero-mu return reports no prior integration work."""
	geometry = XRayProjectionGeometry(
		detector_origin_ref=[0, 0, 5], detector_u_ref=[1, 0, 0],
		detector_v_ref=[0, 1, 0], detector_shape_hw=[1, 1], source_position_ref=[0, 0, -5],
	)
	source = MeshXRaySource(_box(), mode="solid", scalar_value=1000.0)
	first = XRayProjector([source]).project_capture(
		XRayProjectionConfig(geometry, XRayPhysicsModel()), return_stats=True,
	)
	assert first.line_integral_image[0, 0] > 0.0
	assert first.stats.per_source_stats[0]["integration_s"] >= 0.0
	assert first.stats.per_source_stats[0]["bvh_build_s"] > 0.0
	second = XRayProjector([source]).project_capture(
		XRayProjectionConfig(geometry, XRayPhysicsModel(mu_water=0.0)), return_stats=True,
	)
	stat = second.stats.per_source_stats[0]
	assert second.line_integral_image[0, 0] == 0.0
	assert stat["effective_backend"] == "analytic_bvh"
	assert stat["fallback_reason"] is None
	assert stat["integration_s"] == 0.0
	assert stat["bvh_prepare_s"] == 0.0
	assert stat["bvh_build_s"] == 0.0
	assert stat["stack_build_s"] == 0.0
	assert stat["stack_uv_projection_s"] == 0.0
	assert stat["stack_rasterize_s"] == 0.0
	assert stat["stack_csr_s"] == 0.0
	assert stat["projected_stack_cache_hit"] is False
	assert source._bvh_nodes is not None


def test_unexecuted_mesh_occurrence_does_not_report_cached_backend_diagnostics():
    """An adapter skipped by candidate filtering must not leak its previous diagnostics."""
    source = MeshXRaySource(_box(), mode="solid", scalar_value=1.0)
    source._last_integral_timing = {
        "effective_backend": "stale-backend", "fallback_reason": "stale reason",
    }
    result = XRayTransportModel([source]).integrate(
        geometry=None, physics_model=XRayPhysicsModel(), reference_transform=np.eye(4),
        ray_origins=np.asarray([[0.0, 0.0, -2.0]], dtype=np.float32),
        ray_directions=np.asarray([[0.0, 0.0, 1.0]], dtype=np.float32),
        t_starts=np.asarray([0.0]), t_ends=np.asarray([10.0]),
        hit_mask=np.asarray([True]), hit_indices=np.asarray([0]),
        mesh_candidate_mask=np.asarray([False]), detector_shape_hw=(1, 1), step_mm=1.0,
    )
    stat = result.per_source_stats[0]
    assert stat["source_index"] == 0
    assert stat["work_count"] == 0
    assert "effective_backend" not in stat
    assert "fallback_reason" not in stat


def test_solid_crossing_detector_is_clipped_to_pre_detector_chord():
    """The detector endpoint clips a full solid chord without changing its entry."""
    geometry = XRayProjectionGeometry(
        detector_origin_ref=[0, 0, 0], detector_u_ref=[1, 0, 0],
        detector_v_ref=[0, 1, 0], detector_shape_hw=[1, 1],
        source_position_ref=[0, 0, -5],
    )
    physics = XRayPhysicsModel()
    expected = float(physics.scalar_to_mu(np.asarray([1.0], dtype=np.float32))[0])
    capture = XRayProjector([MeshXRaySource(_box(), scalar_value=1.0)]).project(geometry, physics)
    np.testing.assert_allclose(capture.line_integral_image, [[expected]], rtol=2e-6, atol=1e-8)


def test_solid_behind_detector_has_no_primary_integral():
    """A closed solid wholly behind the detector contributes no material."""
    mesh = _box()
    mesh.m_vertices[:, 2] += 4.0
    geometry = XRayProjectionGeometry(
        detector_origin_ref=[0, 0, 0], detector_u_ref=[1, 0, 0],
        detector_v_ref=[0, 1, 0], detector_shape_hw=[1, 1],
        source_position_ref=[0, 0, -5],
    )
    capture = XRayProjector([MeshXRaySource(mesh, scalar_value=1.0)]).project(
        geometry, XRayPhysicsModel(),
    )
    assert capture.line_integral_image[0, 0] == 0.0


def test_ray_and_planar_depth_windows_clip_mesh_chords_identically():
	"""Both depth-window forms clip actual solid intervals to a known one-mm chord."""
	physics = XRayPhysicsModel()
	expected = float(physics.scalar_to_mu(np.asarray([1.0], dtype=np.float32))[0])
	common = dict(
		detector_origin_ref=[0, 0, 5], detector_u_ref=[1, 0, 0],
		detector_v_ref=[0, 1, 0], detector_shape_hw=[1, 1],
		source_position_ref=[0, 0, -5], depth_window_mm=[4.5, 5.5],
	)
	geometries = [
		XRayProjectionGeometry(**common, depth_window_mode="ray"),
		XRayProjectionGeometry(**common, depth_window_mode="planar",
			depth_window_origin_ref=[0, 0, -5], depth_window_axis_ref=[0, 0, 1]),
	]
	for geometry in geometries:
		capture = XRayProjector([MeshXRaySource(_box(), scalar_value=1.0)]).project(geometry, physics)
		np.testing.assert_allclose(capture.line_integral_image, [[expected]], rtol=2e-6, atol=1e-8)


def test_planar_depth_window_rejects_parallel_mesh_rays_outside_slab():
	"""Parallel mesh rays outside a closed planar slab contribute no path."""
	physics = XRayPhysicsModel()
	backends = ("analytic_bvh", "projected_intersection_list")
	geometries = (
		XRayProjectionGeometry(
			detector_origin_ref=[0, 0, 5], detector_u_ref=[1, 0, 0],
			detector_v_ref=[0, 1, 0], detector_shape_hw=[1, 1],
			source_position_ref=[0, 0, -5], depth_window_mode="planar",
			depth_window_origin_ref=[0, 0, 0], depth_window_axis_ref=[1, 0, 0],
		),
		XRayProjectionGeometry(
			detector_origin_ref=[0, 0, -5], detector_u_ref=[1, 0, 0],
			detector_v_ref=[0, 1, 0], detector_shape_hw=[1, 1],
			ray_direction_ref=[0, 0, 1], depth_window_mode="planar",
			depth_window_origin_ref=[0, 0, 0], depth_window_axis_ref=[1, 0, 0],
		),
	)
	# A zero-valued depth coordinate lies on either boundary for the final
	# interval, and strictly inside the first two intervals.
	windows = (
		(2, 3, 0.0), (-3, -2, 0.0), (-1, 1, None),
		(0, 1, None), (-1, 0, None),
	)
	for backend in backends:
		for mode in ("solid", "shell"):
			for geometry in geometries:
				source = MeshXRaySource(
					_box(), mode=mode, shell_thickness_mm=0.1,
					backend=backend, scalar_value=1.0,
				)
				for depth_start, depth_end, expected_zero in windows:
					capture = XRayProjector([source]).project(
						replace(geometry, depth_window_mm=[depth_start, depth_end]), physics,
					)
					value = float(capture.line_integral_image[0, 0])
					if expected_zero is not None:
						assert value == expected_zero
					else:
						assert value > 0.0


def test_parallel_projection_keeps_forward_half_ray_semantics_for_inside_origin():
	"""A parallel ray starting at the box center integrates only its forward half."""
	geometry = XRayProjectionGeometry(
		detector_origin_ref=[0, 0, 0], detector_u_ref=[1, 0, 0],
		detector_v_ref=[0, 1, 0], detector_shape_hw=[1, 1],
		ray_direction_ref=[1, 0, 0],
	)
	physics = XRayPhysicsModel()
	expected = float(physics.scalar_to_mu(np.asarray([1.0], dtype=np.float32))[0])
	capture = XRayProjector([MeshXRaySource(_box(), scalar_value=1.0)]).project(geometry, physics)
	np.testing.assert_allclose(capture.line_integral_image, [[expected]], rtol=2e-6, atol=1e-8)


def test_common_rigid_reexpression_preserves_raw_solid_integral():
    """Rigidly transform both mesh and ray without changing the analytic chord."""
    transform = np.eye(4, dtype=np.float32)
    transform[:3, :3] = [[0, -1, 0], [1, 0, 0], [0, 0, 1]]
    transform[:3, 3] = [3, -4, 2]
    local_origin = np.asarray([-2, 0, 0, 1], dtype=np.float32)
    world_origin = (transform @ local_origin)[:3]
    source = MeshXRaySource(_box(), global_transform=transform, scalar_value=1.0)
    result, _ = source.ray_integral_world(
        world_origin[None, :], np.asarray([[0, 1, 0]], dtype=np.float32),
        np.asarray([0.0]), np.asarray([5.0]), _UnitPhysics(), 1.0,
    )
    assert float(result[0]) == 2.0


def test_disjoint_closed_components_form_separate_solid_intervals():
    """Two disjoint box components contribute the sum of their independent chords."""
    first = _box()
    second = _box()
    second.m_vertices = second.m_vertices + np.asarray([0, 0, 3], dtype=np.float32)
    combined = Mesh()
    combined.m_vertices = np.vstack([first.m_vertices, second.m_vertices])
    combined.m_faces = np.vstack([first.m_faces, second.m_faces + 8])
    source = MeshXRaySource(combined, scalar_value=1.0)
    result, _ = source.ray_integral_world(
        np.asarray([[0, 0, -2]], dtype=np.float32), np.asarray([[0, 0, 1]], dtype=np.float32),
        np.asarray([0.0]), np.asarray([10.0]), _UnitPhysics(), 1.0,
    )
    assert float(result[0]) == 4.0


def test_zero_length_tangency_does_not_create_solid_path():
	"""A positive-length ray coincident with the closed box edge belongs to it."""
	assert _integrate_box(0.0, 5.0, origin=(-2, 1, 1), direction=(1, 0, 0)) == 2.0


def test_isolated_uncertain_surface_crossing_does_not_create_solid_material():
	"""One open-triangle hit cannot be interpreted as an unbounded solid interval."""
	mesh = _plane_mesh()
	mesh.m_faces = mesh.m_faces[:1].copy()
	source = MeshXRaySource(mesh, mode="solid", backend="analytic_bvh", scalar_value=1.0)
	values, _ = source.ray_integral_world(
		np.asarray([[0, 0, -1]], dtype=np.float32), np.asarray([[0, 0, 1]], dtype=np.float32),
		np.asarray([0.0]), np.asarray([2.0]), _UnitPhysics(), 1.0,
	)
	assert values[0] == 0.0


def test_ambiguous_cluster_mask_has_one_entry_per_merged_crossing():
	"""Singleton, coplanar and unresolved clusters each receive an ambiguity flag."""
	normals = np.asarray([
		[0, 0, 1], [0, 0, 1], [0, 0, 1], [1, 0, 0], [0, 0, -1],
	], dtype=np.float32)
	t, tri, ambiguous = _merge_surface_crossings(
		[0.0, 1.0, 1.0, 2.0, 2.0], [0, 1, 2, 3, 4], normals, [0, 0, 1],
		return_ambiguous=True,
	)
	assert t.tolist() == [0.0, 1.0, 2.0]
	assert len(ambiguous) == len(t) == 3
	assert ambiguous.tolist() == [False, False, True]


def _review_plane_mesh():
	mesh = Mesh()
	vertices = [(-1, -1, 3), (2, -1, 3), (-1, 2, 3)]
	for vertex in vertices:
		mesh.addVertex(*vertex)
	mesh.m_vertices = np.asarray(vertices, dtype=np.float32)
	mesh.addFace([0, 1, 2])
	return mesh


def _review_multipixel_geometry():
	return XRayProjectionGeometry(
		detector_origin_ref=[-5, -5, 10], detector_u_ref=[1, 0, 0],
		detector_v_ref=[0, 1, 0], detector_shape_hw=[11, 11],
		source_position_ref=[0, 0, -5],
		beam_geometry=RectangularBeamGeometry(
			[0, 0, 1], [1, 0, 0], [0, 1, 0], 4.0, 4.0, 100.0,
		), collimation_enabled=True,
	)


def _independent_box_chord(pixel_x, pixel_y):
	direction = np.asarray([pixel_x, pixel_y, 15.0], dtype=np.float64)
	direction /= np.linalg.norm(direction)
	origin = np.asarray([0.0, 0.0, -5.0], dtype=np.float64)
	entry, exit = -np.inf, np.inf
	for axis, component in enumerate(direction):
		if abs(component) < 1e-14:
			continue
		first, second = (-1.0 - origin[axis]) / component, (1.0 - origin[axis]) / component
		entry = max(entry, min(first, second))
		exit = min(exit, max(first, second))
	return max(0.0, min(exit, np.linalg.norm([pixel_x, pixel_y, 15.0])) - max(entry, 0.0))


def test_projected_multipixel_mesh_paths_scatter_noncontiguous_pixels_correctly():
	"""Projected shell and solid values map to global pixels after exposure filtering."""
	geometry = _review_multipixel_geometry()
	physics = XRayPhysicsModel(output_mode="integral")
	mu = float(physics.scalar_to_mu(np.asarray([1.0], dtype=np.float32))[0])
	for mode in ("shell", "solid"):
		mesh = _review_plane_mesh() if mode == "shell" else _box()
		source = MeshXRaySource(
			mesh, mode=mode, shell_thickness_mm=0.1,
			backend="projected_intersection_list", scalar_value=1.0,
		)
		capture = XRayProjector([source]).project(geometry, physics, return_stats=True)
		expected = np.zeros((11, 11), dtype=np.float64)
		for row in range(11):
			for column in range(11):
				pixel_x, pixel_y = column - 5, row - 5
				if not capture.exposure_mask[row, column]:
					continue
				if mode == "solid":
					path = _independent_box_chord(pixel_x, pixel_y)
				else:
					point = np.asarray([pixel_x, pixel_y], dtype=np.float64) * (8.0 / 15.0)
					if point[0] < -1.0 or point[1] < -1.0 or point.sum() > 1.0:
						continue
					cosine = 15.0 / np.linalg.norm([pixel_x, pixel_y, 15.0])
					path = 0.1 / max(abs(cosine), 0.08)
				expected[row, column] = mu * path
		assert np.any(expected > 0.0)
		active_pixels = np.flatnonzero(capture.exposure_mask.reshape(-1))
		assert np.any(np.diff(active_pixels) > 1)
		assert capture.stats.per_source_stats[0]["effective_backend"] == "projected_intersection_list"
		assert capture.stats.per_source_stats[0]["fallback_reason"] is None
		np.testing.assert_allclose(capture.line_integral_image, expected, rtol=3e-6, atol=1e-8)


def test_ordinary_projected_thin_solid_and_angular_shell_captures_are_numeric():
	"""Ordinary raster execution matches thin-solid and oblique-shell references."""
	physics = XRayPhysicsModel(output_mode="integral")
	mu = float(physics.scalar_to_mu(np.asarray([1.0], dtype=np.float32))[0])
	thin_box = _box()
	thin_box.m_vertices[:, 2] *= 0.05
	thin_capture = XRayProjector([MeshXRaySource(
		thin_box, mode="solid", backend="projected_intersection_list", scalar_value=1.0,
	)]).project(XRayProjectionGeometry(
		detector_origin_ref=[0, 0, 5], detector_u_ref=[1, 0, 0], detector_v_ref=[0, 1, 0],
		detector_shape_hw=[1, 1], source_position_ref=[0, 0, -5],
	), physics, return_stats=True)
	np.testing.assert_allclose(thin_capture.line_integral_image, [[mu * 0.1]], rtol=2e-6, atol=1e-8)
	assert thin_capture.stats.per_source_stats[0]["effective_backend"] == "projected_intersection_list"
	assert thin_capture.stats.per_source_stats[0]["fallback_reason"] is None

	angular_geometry = XRayProjectionGeometry(
		detector_origin_ref=[0, 0, 5], detector_u_ref=[1, 0, 0], detector_v_ref=[0, 1, 0],
		detector_shape_hw=[1, 1], source_position_ref=[-10.0 * np.sqrt(3.0), 0, -5],
	)
	angular_capture = XRayProjector([MeshXRaySource(
		_plane_mesh(), mode="shell", shell_thickness_mm=0.1,
		backend="projected_intersection_list", scalar_value=1.0,
	)]).project(angular_geometry, physics, return_stats=True)
	np.testing.assert_allclose(angular_capture.line_integral_image, [[mu * 0.2]], rtol=2e-6, atol=1e-8)
	assert angular_capture.stats.per_source_stats[0]["effective_backend"] == "projected_intersection_list"
	assert angular_capture.stats.per_source_stats[0]["fallback_reason"] is None


def test_planar_shell_ownership_ignores_point_aabb_roundoff_and_zero_mu_extents():
	"""Physical ownership retains the reviewed oblique triangle hit for either backend."""
	mesh = _review_plane_mesh()
	geometry = XRayProjectionGeometry(
		detector_origin_ref=[1, 0, 10], detector_u_ref=[0, 1, 0],
		detector_v_ref=[1, 0, 0], detector_shape_hw=[1, 1],
		source_position_ref=[0, 0, 0],
	)
	physics = XRayPhysicsModel(output_mode="integral")
	mu = float(physics.scalar_to_mu(np.asarray([1.0], dtype=np.float32))[0])
	for backend in ("analytic_bvh", "projected_intersection_list"):
		source = MeshXRaySource(mesh, mode="shell", shell_thickness_mm=0.1,
			backend=backend, scalar_value=1.0)
		capture = XRayProjector([source]).project(geometry, physics, return_stats=True)
		assert capture.line_integral_image[0, 0] > 0.0
		direction = np.asarray([1.0, 0.0, 10.0], dtype=np.float64)
		direction /= np.linalg.norm(direction)
		mu = float(physics.scalar_to_mu(np.asarray([1.0], dtype=np.float32))[0])
		path = 0.1 / abs(float(direction[2]))
		np.testing.assert_allclose(capture.line_integral_image, [[mu * path]], rtol=2e-6, atol=1e-8)
		assert capture.stats.per_source_stats[0]["effective_backend"] == backend
		assert capture.stats.per_source_stats[0]["fallback_reason"] is None
		extent_transform = np.diag([10.0, 10.0, 10.0, 1.0]).astype(np.float32)
		extent_transform[2, 3] = 20.0
		zero_extent = MeshXRaySource(
			_box(), global_transform=extent_transform,
			mode="solid", scalar_value=-1000.0,
		)
		with_extent = XRayProjector([source, zero_extent]).project(geometry, physics)
		np.testing.assert_array_equal(
			with_extent.source_projections[0].line_integral_image,
			capture.source_projections[0].line_integral_image,
		)
		grid_geometry = XRayProjectionGeometry(
			detector_origin_ref=[-1, -1, 10], detector_u_ref=[1, 0, 0],
			detector_v_ref=[0, 1, 0], detector_shape_hw=[3, 3],
			source_position_ref=[0, 0, 0],
		)
		grid_capture = XRayProjector([source]).project(grid_geometry, physics, return_stats=True)
		grid_with_extent = XRayProjector([source, zero_extent]).project(grid_geometry, physics)
		assert grid_capture.stats.per_source_stats[0]["fallback_reason"] is None
		assert np.count_nonzero(grid_capture.line_integral_image) > 1
		directions = np.asarray([
			[column - 1, row - 1, 10.0] for row in range(3) for column in range(3)
		], dtype=np.float64)
		directions /= np.linalg.norm(directions, axis=1, keepdims=True)
		grid_expected = (mu * 0.1 / np.abs(directions[:, 2])).reshape(3, 3)
		np.testing.assert_allclose(grid_capture.line_integral_image, grid_expected, rtol=2e-6, atol=1e-8)
		np.testing.assert_array_equal(
			grid_with_extent.source_projections[0].line_integral_image,
			grid_capture.source_projections[0].line_integral_image,
		)


def test_vertex_and_non_coplanar_edge_crossings_keep_transverse_solid_chords():
	"""Coherent transverse vertex/edge events bound the independent box chord."""
	for direction, half_size, expected in (
		((1, 1, 1), 0.5, np.sqrt(3.0)), ((1, 1, 0), 1.0, 2.0 * np.sqrt(2.0)),
	):
		direction = np.asarray(direction, dtype=np.float64)
		direction /= np.linalg.norm(direction)
		mesh = _box()
		mesh.m_vertices *= half_size
		result = MeshXRaySource(mesh, mode="solid", scalar_value=1.0)
		values, _ = result.ray_integral_world(
			(-2.0 * direction)[None, :].astype(np.float32), direction[None, :].astype(np.float32),
			[0.0], [10.0], _UnitPhysics(), 1.0,
		)
		np.testing.assert_allclose(values, [expected], rtol=2e-6, atol=1e-8)


def test_internal_face_vertex_and_arbitrary_rigid_rotation_preserve_box_chord():
	"""Coplanar face fans and a non-axis-aligned rigid frame preserve sqrt(3)."""
	mesh = _box()
	center_index = len(mesh.m_vertices)
	mesh.m_vertices = np.vstack([mesh.m_vertices, [0.0, 0.0, -1.0]])
	faces = np.asarray(mesh.m_faces, dtype=np.int32)
	# Replace the two triangles on the bottom face with a four-triangle fan.
	faces = faces[2:]
	faces = np.vstack([faces, [[0, center_index, 1], [1, center_index, 2],
		[2, center_index, 3], [3, center_index, 0]]])
	mesh.m_faces = faces
	axis = np.asarray([1.0, 2.0, -0.5], dtype=np.float64)
	axis /= np.linalg.norm(axis)
	angle = np.deg2rad(37.0)
	K = np.asarray([[0, -axis[2], axis[1]], [axis[2], 0, -axis[0]], [-axis[1], axis[0], 0]])
	rotation = np.eye(3) + np.sin(angle) * K + (1.0 - np.cos(angle)) * (K @ K)
	transform = np.eye(4, dtype=np.float32)
	transform[:3, :3] = rotation.astype(np.float32)
	transform[:3, 3] = [3.0, -4.0, 2.0]
	direction = rotation @ np.asarray([1.0, 1.0, 1.0])
	direction /= np.linalg.norm(direction)
	origin = rotation @ np.asarray([-2.0, -2.0, -2.0]) + transform[:3, 3]
	mesh.m_vertices *= 0.5
	origin = rotation @ np.asarray([-1.0, -1.0, -1.0]) + transform[:3, 3]
	fan_source = MeshXRaySource(mesh, mode="solid", scalar_value=1.0)
	values, _ = fan_source.ray_integral_world(
		np.asarray([[0, 0, -2]], dtype=np.float32), np.asarray([[0, 0, 1]], dtype=np.float32),
		[0.0], [10.0], _UnitPhysics(), 1.0,
	)
	np.testing.assert_allclose(values, [1.0], rtol=2e-6, atol=1e-8)
	mesh = _box()
	mesh.m_vertices *= 0.5
	source = MeshXRaySource(mesh, global_transform=transform, mode="solid", scalar_value=1.0)
	values, _ = source.ray_integral_world(
		origin[None, :].astype(np.float32), direction[None, :].astype(np.float32),
		[0.0], [10.0], _UnitPhysics(), 1.0,
	)
	np.testing.assert_allclose(values, [np.sqrt(3.0)], rtol=3e-6, atol=1e-8)


def test_runtime_focal_override_matches_equivalent_explicit_geometry_numerically():
	"""Projector tube override produces the same raw shell field as explicit geometry."""
	mesh = _plane_mesh()
	physics = XRayPhysicsModel(output_mode="integral")
	geometry = XRayProjectionGeometry(
		detector_origin_ref=[-1, -1, 5], detector_u_ref=[1, 0, 0], detector_v_ref=[0, 1, 0],
		detector_shape_hw=[3, 3], source_position_ref=[0, 0, -5],
	)
	focal = np.asarray([1.5, -0.5, -5.0], dtype=np.float32)
	tube = XRayTube(FocalSpotSamples.point(focal, "virtual_xray_ref_mm"))
	actual = XRayProjector([MeshXRaySource(mesh, mode="shell", shell_thickness_mm=0.1,
		backend="projected_intersection_list", scalar_value=1.0)]).project_capture(
		XRayProjectionConfig(geometry, physics, tube_model=tube), return_stats=True,
	)
	explicit_geometry = XRayProjectionGeometry(
		detector_origin_ref=geometry.detector_origin_ref, detector_u_ref=geometry.detector_u_ref,
		detector_v_ref=geometry.detector_v_ref, detector_shape_hw=geometry.detector_shape_hw,
		source_position_ref=focal,
	)
	expected = XRayProjector([MeshXRaySource(mesh, mode="shell", shell_thickness_mm=0.1,
		backend="projected_intersection_list", scalar_value=1.0)]).project_capture(
		XRayProjectionConfig(explicit_geometry, physics), return_stats=True,
	)
	assert np.any(actual.line_integral_image > 0.0)
	assert actual.stats.per_source_stats[0]["effective_backend"] == "projected_intersection_list"
	np.testing.assert_allclose(actual.line_integral_image, expected.line_integral_image, rtol=1e-6, atol=1e-8)


def test_projected_fallback_reports_numeric_interior_origin_solid_chord():
	"""An interior source ray falls back and retains the remaining physical chord."""
	mesh = _box()
	geometry = XRayProjectionGeometry(
		detector_origin_ref=[0, 0, 2], detector_u_ref=[1, 0, 0], detector_v_ref=[0, 1, 0],
		detector_shape_hw=[1, 1], source_position_ref=[0, 0, 0],
	)
	physics = XRayPhysicsModel(output_mode="integral")
	source = MeshXRaySource(
		mesh, mode="solid", backend="projected_intersection_list", scalar_value=1.0,
	)
	progress = []
	capture = XRayProjector([source]).project(
		geometry, physics, return_stats=True, progress_callback=progress.append,
	)
	expected = float(physics.scalar_to_mu(np.asarray([1.0], dtype=np.float32))[0])
	np.testing.assert_allclose(capture.line_integral_image, [[expected]], rtol=2e-6, atol=1e-8)
	assert capture.stats.per_source_stats[0]["effective_backend"] == "analytic_bvh"
	assert capture.stats.per_source_stats[0]["fallback_reason"] == "runtime focal point lies inside mesh bounds"
	assert capture.stats.per_source_stats[0]["stack_build_s"] == 0.0
	assert capture.stats.per_source_stats[0]["projected_stack_cache_hit"] is False
	assert progress and all(a <= b for a, b in zip(progress, progress[1:]))
	assert progress[-1] == 1.0
	assert progress[-2] < 1.0


def test_ray_interval_with_both_endpoints_inside_solid_integrates_full_span():
	"""When both physical endpoints are internal, the selected chord is fully material."""
	assert _integrate_box(0.25, 0.75) == 0.5


def test_shell_physical_endpoint_is_inclusive_and_just_outside_is_rejected():
	"""A shell at the physical detector endpoint is owned; an outside hit is not."""
	mesh = _review_plane_mesh()
	source = MeshXRaySource(mesh, mode="shell", shell_thickness_mm=0.1, scalar_value=1.0)
	values, _ = source._ray_integral_mesh_intervals(
		[[0, 0, 0]], [[0, 0, 1]], [0.0], [5.0], _UnitPhysics(), None, None,
		None, None, None, (0.0, 1.0), [0.0], [3.0],
	)
	assert values[0] == np.float32(0.1)
	values, _ = source._ray_integral_mesh_intervals(
		[[0, 0, 0]], [[0, 0, 1]], [0.0], [5.0], _UnitPhysics(), None, None,
		None, None, None, (0.0, 1.0), [0.0], [2.999],
	)
	assert values[0] == 0.0
	physics = XRayPhysicsModel(output_mode="integral")
	endpoint_geometry = XRayProjectionGeometry(
		detector_origin_ref=[0, 0, 3], detector_u_ref=[1, 0, 0], detector_v_ref=[0, 1, 0],
		detector_shape_hw=[1, 1], source_position_ref=[0, 0, 0],
	)
	endpoint_capture = XRayProjector([source]).project(endpoint_geometry, physics, return_stats=True)
	assert endpoint_capture.line_integral_image[0, 0] > 0.0
	assert endpoint_capture.stats.per_source_stats[0]["fallback_reason"] is None
	short_geometry = XRayProjectionGeometry(
		detector_origin_ref=[0, 0, 2.999], detector_u_ref=[1, 0, 0], detector_v_ref=[0, 1, 0],
		detector_shape_hw=[1, 1], source_position_ref=[0, 0, 0],
	)
	short_capture = XRayProjector([source]).project(short_geometry, physics, return_stats=True)
	assert short_capture.line_integral_image[0, 0] == 0.0


def _oblique_endpoint_shell(z_value):
	mesh = Mesh()
	vertices = [(-10, -10, z_value), (10, -10, z_value), (0, 10, z_value)]
	for vertex in vertices:
		mesh.addVertex(*vertex)
	mesh.m_vertices = np.asarray(vertices, dtype=np.float32)
	mesh.addFace([0, 1, 2])
	return mesh


def test_oblique_mesh_shell_owns_detector_plane_endpoint_for_both_backends():
	"""Mesh endpoint ownership follows the detector plane, without extending volumes."""
	physics = XRayPhysicsModel(mu_air=0.0, mu_water=1.0, hounsfield_air=1.0, output_mode="integral")
	expected = 0.1 * np.sqrt(10.0) / 3.0
	endpoint_z = np.float32(3.0)
	just_before = np.nextafter(endpoint_z, np.float32(-np.inf))
	just_beyond = np.nextafter(endpoint_z, np.float32(np.inf))
	assert just_before < endpoint_z < just_beyond
	for backend in ("analytic_bvh", "projected_intersection_list"):
		geometry = XRayProjectionGeometry(
			detector_origin_ref=[1, 0, 3], detector_u_ref=[1, 0, 0], detector_v_ref=[0, 1, 0],
			detector_shape_hw=[1, 1], source_position_ref=[0, 0, 0],
		)
		shell = MeshXRaySource(
			_oblique_endpoint_shell(endpoint_z), mode="shell", shell_thickness_mm=0.1,
			backend=backend, scalar_value=0.0,
		)
		capture = XRayProjector([shell]).project(geometry, physics, return_stats=True)
		assert capture.stats.per_source_stats[0]["effective_backend"] == backend
		assert capture.line_integral_image[0, 0] > 0.0
		np.testing.assert_allclose(capture.line_integral_image[0, 0], expected, rtol=2e-6, atol=1e-8)

		before = XRayProjector([MeshXRaySource(
			_oblique_endpoint_shell(just_before), mode="shell", shell_thickness_mm=0.1,
			backend=backend, scalar_value=0.0,
		)]).project(geometry, physics, return_stats=True)
		beyond = XRayProjector([MeshXRaySource(
			_oblique_endpoint_shell(just_beyond), mode="shell", shell_thickness_mm=0.1,
			backend=backend, scalar_value=0.0,
		)]).project(geometry, physics, return_stats=True)
		assert before.line_integral_image[0, 0] > 0.0
		assert beyond.line_integral_image[0, 0] == 0.0

		extent_source = MeshXRaySource(
			_oblique_endpoint_shell(4.0), mode="shell", shell_thickness_mm=0.1,
			backend=backend, scalar_value=-1.0,
		)
		with_extent = XRayProjector([shell, extent_source]).project(geometry, physics, return_stats=True)
		assert with_extent.stats.per_source_stats[0]["effective_backend"] == backend
		np.testing.assert_allclose(with_extent.source_projections[0].line_integral_image,
			capture.source_projections[0].line_integral_image, rtol=0.0, atol=0.0)
		assert with_extent.source_projections[1].line_integral_image[0, 0] == 0.0

		planar_depth_geometry = XRayProjectionGeometry(
			detector_origin_ref=[1, 0, 3], detector_u_ref=[1, 0, 0], detector_v_ref=[0, 1, 0],
			detector_shape_hw=[1, 1], source_position_ref=[0, 0, 0],
			depth_window_mode="planar", depth_window_mm=[0, 3],
			depth_window_origin_ref=[0, 0, 0], depth_window_axis_ref=[0, 0, 1],
		)
		planar_capture = XRayProjector([shell]).project(planar_depth_geometry, physics, return_stats=True)
		assert planar_capture.line_integral_image[0, 0] > 0.0
		np.testing.assert_allclose(planar_capture.line_integral_image[0, 0], expected, rtol=2e-6, atol=1e-8)


class _PointSampleAdapter(XRaySampleSource):
	"""Minimal legacy sampled adapter used to exercise the generic marcher."""
	def bounds_world(self):
		return None

	def sample_attenuation_world(self, points_world, physics_model):
		return np.ones(len(points_world), dtype=np.float32)


def test_shell_point_candidates_do_not_make_sampled_adapters_add_a_full_step():
	"""Generic sampled adapters require positive-length intervals despite shell candidates."""
	shell = MeshXRaySource(_plane_mesh(), mode="shell", shell_thickness_mm=0.1, scalar_value=1.0)
	adapter = _PointSampleAdapter()
	geometry = XRayProjectionGeometry(
		detector_origin_ref=[0, 0, 5], detector_u_ref=[1, 0, 0], detector_v_ref=[0, 1, 0],
		detector_shape_hw=[1, 1], source_position_ref=[0, 0, -5],
	)
	capture = XRayProjector([shell, adapter]).project(
		geometry, XRayPhysicsModel(output_mode="integral"), return_stats=True,
	)
	assert capture.source_projections[0].line_integral_image[0, 0] > 0.0
	assert capture.source_projections[1].line_integral_image[0, 0] == 0.0


def test_shell_debug_path_length_maps_report_physical_thickness(monkeypatch, tmp_path):
	"""Primary and analytic shell path diagnostics are millimetres, not gain sums."""
	maps = {}
	def collect(image, filename, **_kwargs):
		maps[str(filename).replace("\\", "/").rsplit("/", 1)[-1]] = np.asarray(image).copy()
	monkeypatch.setattr(mesh_source_module, "save_projection_png", collect)
	mesh = _plane_mesh()
	mesh.label = "units"
	mesh.xray_debug_export_dir = str(tmp_path)
	mesh.xray_debug_compare_analytic = True
	source = MeshXRaySource(mesh, mode="shell", shell_thickness_mm=0.1,
		backend="projected_intersection_list", scalar_value=1.0)
	geometry = XRayProjectionGeometry(
		detector_origin_ref=[0, 0, 5], detector_u_ref=[1, 0, 0], detector_v_ref=[0, 1, 0],
		detector_shape_hw=[1, 1], source_position_ref=[0, 0, -5],
	)
	source.ray_integral_world(
		[[0, 0, -5]], [[0, 0, 1]], [0.0], [10.0], _UnitPhysics(), 1.0,
		geometry=geometry, hit_ray_indices=[0], detector_shape_hw=(1, 1),
	)
	assert maps["units_projected_intersection_list_shell_projected_path_length.png"][0, 0] == np.float32(0.1)
	assert maps["units_projected_intersection_list_shell_analytic_path_length.png"][0, 0] == np.float32(0.1)


def test_mesh_and_volumetric_sources_remain_isolated_and_additive():
	"""Actual host mesh and G1 volume adapters preserve per-source overlap contributions."""
	volume = Volumetric()
	volume.m_volume = np.ones((1, 1, 1), dtype=np.float32)
	volume.shape = volume.m_volume.shape
	volume.replace_geometry(RegularGridGeometry(volume.shape, [0, 0, 0], np.eye(3)))
	mesh_source = MeshXRaySource(
		_box(), mode="solid", backend="projected_intersection_list", scalar_value=1.0,
	)
	volume_source = VolumetricXRaySource(volume, volume_backend="siddon", fill_value=-1000.0)
	geometry = XRayProjectionGeometry(
		detector_origin_ref=[0, 0, 5], detector_u_ref=[1, 0, 0], detector_v_ref=[0, 1, 0],
		detector_shape_hw=[1, 1], source_position_ref=[0, 0, -5],
	)
	physics = XRayPhysicsModel(output_mode="integral")
	mesh_only = XRayProjector([mesh_source]).project(geometry, physics)
	volume_only = XRayProjector([volume_source]).project(geometry, physics)
	progress = []
	combined = XRayProjector([mesh_source, volume_source]).project(
		geometry, physics, progress_callback=progress.append,
	)
	reordered = XRayProjector([volume_source, mesh_source]).project(geometry, physics)
	mesh_value = mesh_only.source_projections[0].line_integral_image
	volume_value = volume_only.source_projections[0].line_integral_image
	assert mesh_value[0, 0] > 0.0 and volume_value[0, 0] > 0.0
	assert progress and all(a <= b for a, b in zip(progress, progress[1:]))
	assert progress[-1] == 1.0 and progress[-2] < 1.0
	np.testing.assert_allclose(combined.source_projections[0].line_integral_image, mesh_value, rtol=0, atol=0)
	np.testing.assert_allclose(combined.source_projections[1].line_integral_image, volume_value, rtol=0, atol=0)
	np.testing.assert_allclose(combined.line_integral_image, mesh_value + volume_value, rtol=2e-6, atol=1e-8)
	np.testing.assert_array_equal(reordered.source_projections[0].line_integral_image, volume_value)
	np.testing.assert_array_equal(reordered.source_projections[1].line_integral_image, mesh_value)


def test_mesh_progress_is_monotonic_bounded_and_cache_aware_for_both_modes_and_backends():
	"""Mesh preparation and ray integration report progress within the caller's range."""
	geometry = XRayProjectionGeometry(
		detector_origin_ref=[0, 0, 5], detector_u_ref=[1, 0, 0],
		detector_v_ref=[0, 1, 0], detector_shape_hw=[1, 1],
		source_position_ref=[0, 0, -5],
	)
	for mode in ("solid", "shell"):
		for backend in ("analytic_bvh", "projected_intersection_list"):
			source = MeshXRaySource(_box(), mode=mode, backend=backend, scalar_value=1.0)
			kwargs = dict(
				ray_origins=np.asarray([[0, 0, -5]], dtype=np.float32),
				ray_directions=np.asarray([[0, 0, 1]], dtype=np.float32),
				t_starts=np.asarray([0.0]), t_ends=np.asarray([10.0]),
				physics_model=_UnitPhysics(), step_mm=1.0,
				geometry=geometry, reference_transform=None,
				hit_ray_indices=np.asarray([0], dtype=np.int32), detector_shape_hw=(1, 1),
			)
			for _cache_state in ("cold", "warm"):
				progress = []
				source.ray_integral_world(
					progress_callback=progress.append, progress_fraction=(0.2, 0.8), **kwargs,
				)
				assert progress
				assert progress[0] >= 0.2 and progress[-1] == 0.8
				assert all(0.2 <= value <= 0.8 for value in progress)
				assert all(a <= b for a, b in zip(progress, progress[1:]))
			if backend == "projected_intersection_list":
				stack = next(iter(source._projected_stack_cache.values()))
				assert not hasattr(stack, "sample_shell_gain")
				assert source._last_stack_timing["cache_hit"] is True


def test_projected_raster_diagnostics_count_candidates_and_intersections():
	"""The projected stack records broad-phase and actual intersection counts."""
	_, source = _integrate_plane("projected_intersection_list")
	counts = source._last_stack_timing
	assert counts["triangle_count"] == 2
	assert counts["visible_triangle_count"] == 2
	assert counts["raster_candidates"] >= counts["inside_candidates"]
	assert counts["inside_candidates"] >= counts["intersection_count"]
	assert counts["intersection_count"] > 0


def test_closed_box_boundary_ownership_includes_all_four_e2_edge_rays():
	"""Closed-solid ownership includes exact edges, while tangencies remain zero."""
	source = _scaled_e2_box_source()
	edge_origins = np.asarray([
		[14.0, 13.0, -10.0],
		[14.0, 19.0, -10.0],
		[22.0, 13.0, -10.0],
		[22.0, 19.0, -10.0],
	], dtype=np.float64)
	vertical = np.repeat([[0.0, 0.0, 1.0]], 4, axis=0)
	np.testing.assert_allclose(_integrate_mesh_lines(source, edge_origins, vertical), [0.4] * 4, rtol=0.0, atol=1e-7)

	face_and_interior = np.asarray([
		[14.0, 16.0, -10.0],
		[18.0, 16.0, -10.0],
	], dtype=np.float64)
	np.testing.assert_allclose(
		_integrate_mesh_lines(source, face_and_interior, np.repeat([[0.0, 0.0, 1.0]], 2, axis=0)),
		[0.4, 0.4],
		rtol=0.0,
		atol=1e-7,
	)
	exterior = np.asarray([[13.0, 16.0, -10.0]], dtype=np.float64)
	np.testing.assert_array_equal(
		_integrate_mesh_lines(source, exterior, [[0.0, 0.0, 1.0]]),
		[0.0],
	)

	tangent_direction = np.asarray([[1.0, 1.0, -1.0]], dtype=np.float64) / np.sqrt(3.0)
	tangent_origin = np.asarray([[13.0, 12.0, -1.5]], dtype=np.float64)
	np.testing.assert_array_equal(
		_integrate_mesh_lines(source, tangent_origin, tangent_direction),
		[0.0],
	)

	# R02 fixed these perturbations before measurement. Only the inward/inward
	# quadrant has a positive chord at each scale.
	for magnitude in (1e-2, 1e-4, 1e-6):
		origins = np.asarray([
			[14.0 + sx * magnitude, 13.0 + sy * magnitude, -10.0]
			for sx, sy in ((1, 1), (1, -1), (-1, 1), (-1, -1))
		], dtype=np.float64)
		np.testing.assert_allclose(
			_integrate_mesh_lines(source, origins, np.repeat([[0.0, 0.0, 1.0]], 4, axis=0)),
			[0.4, 0.0, 0.0, 0.0],
			rtol=0.0,
			atol=1e-7,
		)

	# The detector endpoint may coincide with the solid boundary; only its
	# finite source-to-detector chord is integrated.
	clipped = _integrate_mesh_lines(
		source,
		edge_origins[:1],
		vertical[:1],
		ownership_starts=[8.0],
		ownership_ends=[12.5],
	)
	np.testing.assert_allclose(clipped, [0.36], rtol=0.0, atol=1e-7)


def test_closed_box_boundary_classification_is_invariant_to_mesh_order_and_triangulation():
	"""Equivalent box triangulations and index orderings retain the closed edge chord."""
	alternate_faces = [
		(0, 3, 1), (1, 3, 2),
		(4, 5, 7), (5, 6, 7),
		(0, 1, 4), (1, 5, 4),
		(3, 7, 2), (7, 6, 2),
		(0, 4, 3), (4, 7, 3),
		(1, 2, 5), (2, 6, 5),
	]
	vertex_order = np.asarray([7, 6, 5, 4, 3, 2, 1, 0], dtype=np.int32)
	variants = [
		_scaled_e2_box_source(),
		_scaled_e2_box_source(triangles=alternate_faces),
		_scaled_e2_box_source(triangles=list(reversed(alternate_faces))),
		_scaled_e2_box_source(triangles=alternate_faces, vertex_order=vertex_order),
	]
	origin = [[14.0, 13.0, -10.0]]
	direction = [[0.0, 0.0, 1.0]]
	for source in variants:
		np.testing.assert_allclose(
			_integrate_mesh_lines(source, origin, direction),
			[0.4],
			rtol=0.0,
			atol=1e-7,
		)


def test_nonconvex_closed_mesh_boundary_ownership_uses_local_solid_topology():
	"""The boundary convention also handles a concave prism rather than a box."""
	source = MeshXRaySource(
		_l_prism(),
		mode="solid",
		backend="analytic_bvh",
		scalar_value=1.0,
		attenuation_multiplier=0.08,
	)
	concave_edge = _integrate_mesh_lines(source, [[1.0, 1.0, -5.0]], [[0.0, 0.0, 1.0]])
	np.testing.assert_allclose(concave_edge, [0.16], rtol=0.0, atol=1e-7)
	inside = _integrate_mesh_lines(source, [[0.5, 1.5, -5.0]], [[0.0, 0.0, 1.0]])
	np.testing.assert_allclose(inside, [0.16], rtol=0.0, atol=1e-7)
	outside = _integrate_mesh_lines(source, [[1.5, 1.5, -5.0]], [[0.0, 0.0, 1.0]])
	np.testing.assert_array_equal(outside, [0.0])
