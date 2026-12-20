"""Independent R00 regressions for centered voxel support and Siddon chords."""

from __future__ import annotations

import math

import numpy as np
import pytest

from dpVision import Volumetric
from dpVision.volumeGeometry import GeometryError, GeometryKind, RegularGridGeometry, SliceStackGeometry
from plugins.virtRTG.xray.xrayProjection import (
	XRayPhysicsModel,
	XRayProjectionConfig,
	XRayProjectionGeometry,
	XRayProjector,
)
from plugins.virtRTG.xray.xraySource import VolumetricXRaySource


# Production world rays and scene matrices now retain float64 geometry. The
# output integral remains float32; the independent oracle uses float64.
PHYSICAL_ATOL_MM = 5e-5
INTEGRAL_ATOL = 1e-4


def _source(values_zyx, *, origin=(0, 0, 0), matrix=None, scene=None, fill=-1000.0):
	values = np.asarray(values_zyx)
	volume = Volumetric()
	volume.m_volume = values
	volume.shape = values.shape
	volume.replace_geometry(RegularGridGeometry(
		values.shape, origin, np.eye(3) if matrix is None else matrix,
	))
	return VolumetricXRaySource(
		volume, global_transform=scene, fill_value=fill, volume_backend="siddon",
	)


def _physics():
	# HU-like scalars [0, 1000, 3000, 7000] map to [1, 2, 4, 8] / mm.
	return XRayPhysicsModel(
		mu_air=0.0, mu_water=1.0, hounsfield_air=1000.0,
		attenuation_scale=1.0, output_mode="integral",
		source_distance_falloff_mode="none",
	)


def _independent_cell_reference(values_zyx, affine, origin_world, direction_world, t0, t1):
	"""Intersect each centered cell separately without production clipping code."""
	values = np.asarray(values_zyx)
	affine = np.asarray(affine, dtype=np.float64)
	basis = affine[:3, :3]
	index_origin = np.linalg.solve(basis, np.asarray(origin_world, dtype=np.float64) - affine[:3, 3])
	index_direction = np.linalg.solve(basis, np.asarray(direction_world, dtype=np.float64))
	segments = []
	for iz in range(values.shape[0]):
		for iy in range(values.shape[1]):
			for ix in range(values.shape[2]):
				index = (ix, iy, iz)
				enter, leave = float(t0), float(t1)
				for axis, cell in enumerate(index):
					low, high = cell - 0.5, cell + 0.5
					q0, qd = index_origin[axis], index_direction[axis]
					if qd == 0.0:
						if not low <= q0 < high:
							enter, leave = 1.0, 0.0
							break
					else:
						a, b = (low - q0) / qd, (high - q0) / qd
						enter = max(enter, min(a, b))
						leave = min(leave, max(a, b))
				if leave > enter:
					mu = max(0.0, 1.0 + float(values[iz, iy, ix]) / 1000.0)
					segments.append((enter, leave, index, mu))
	segments.sort(key=lambda item: item[0])
	for previous, current in zip(segments, segments[1:]):
		assert previous[1] <= current[0] + 1e-10, (previous, current)
	return {
		"segments": segments,
		"chord_mm": sum(end - start for start, end, _index, _mu in segments),
		"integral": sum((end - start) * mu for start, end, _index, mu in segments),
	}


def _production(source, origin, direction, t0=0.0, t1=100.0):
	return float(source._siddon_integral_vectorized(
		ray_origins_world=np.asarray(origin, dtype=np.float32).reshape(1, 3),
		ray_directions_world=np.asarray(direction, dtype=np.float32).reshape(1, 3),
		t_starts=np.asarray([t0], dtype=np.float32),
		t_ends=np.asarray([t1], dtype=np.float32),
		physics_model=_physics(),
	)[0])


def _clip(source, origin, direction, t0=0.0, t1=100.0):
	return source.clip_ray_intervals(
		np.asarray(origin, dtype=np.float32).reshape(1, 3),
		np.asarray(direction, dtype=np.float32).reshape(1, 3),
		np.asarray([t0], dtype=np.float64), np.asarray([t1], dtype=np.float64),
	)


def test_v01_v02_axial_homogeneous_and_four_cell_nonuniform_integrals():
	values = np.asarray([[[0.0, 1000.0, 3000.0, 7000.0]]], dtype=np.float32)
	source = _source(values)
	origin, direction = [-2.0, 0.0, 0.0], [1.0, 0.0, 0.0]
	starts, ends, hit = _clip(source, origin, direction)
	assert hit.tolist() == [True]
	assert np.allclose([starts[0], ends[0]], [1.5, 5.5], atol=PHYSICAL_ATOL_MM, rtol=0.0)
	ref = _independent_cell_reference(values, np.eye(4), origin, direction, 1.5, 5.5)
	assert [segment[2][0] for segment in ref["segments"]] == [0, 1, 2, 3]
	assert [segment[3] for segment in ref["segments"]] == [1.0, 2.0, 4.0, 8.0]
	assert ref["chord_mm"] == pytest.approx(4.0, abs=1e-12)
	assert _production(source, origin, direction) == pytest.approx(15.0, abs=INTEGRAL_ATOL)

	homogeneous = _source(np.full((2, 2, 2), 3000.0, dtype=np.float32))
	assert _production(homogeneous, [-2, 0.25, 0.25], [1, 0, 0]) == pytest.approx(4.0 * 2.0, abs=INTEGRAL_ATOL)
	oblique_dir = np.ones(3, dtype=np.float64) / math.sqrt(3.0)
	ref = _independent_cell_reference(
		 np.full((2, 2, 2), 3000.0), homogeneous._index_to_world,
		 [-2, -2, -2], oblique_dir, 0.0, 20.0,
	)
	actual = _production(homogeneous, [-2, -2, -2], oblique_dir)
	assert actual == pytest.approx(4.0 * ref["chord_mm"], abs=INTEGRAL_ATOL)


def test_v02_last_cell_only_detects_wrong_cell_selection():
	values = np.full((1, 1, 5), -1000.0, dtype=np.float32)
	values[0, 0, -1] = 9000.0
	source = _source(values)
	assert _production(source, [-3, 0, 0], [1, 0, 0]) == pytest.approx(10.0, abs=INTEGRAL_ATOL)


@pytest.mark.parametrize("origin_xyz,expected_cell", [
	((0.5, 0.0, -2.0), 1),       # shared face belongs to positive index side
	((0.5 - 1e-6, 0.0, -2.0), 0),
	((0.5 + 1e-6, 0.0, -2.0), 1),
	((-0.5, 0.0, -2.0), 0),      # lower outer support is included
])
def test_v03_half_open_face_ownership_and_near_boundary_rays(origin_xyz, expected_cell):
	values = np.asarray([[[0.0, 9000.0]]], dtype=np.float32)
	source = _source(values)
	ref = _independent_cell_reference(values, source._index_to_world, origin_xyz, [0, 0, 1], 0, 10)
	assert [segment[2][0] for segment in ref["segments"]] == [expected_cell]
	assert _production(source, origin_xyz, [0, 0, 1]) == pytest.approx(
		float(ref["integral"]), abs=INTEGRAL_ATOL,
	)


def test_v03_upper_boundary_is_excluded_and_corner_crossings_do_not_overlap():
	values = np.arange(27, dtype=np.float32).reshape(3, 3, 3) * 1000.0
	source = _source(values)
	starts, ends, hit = _clip(source, [2.5, 0, -2], [0, 0, 1])
	assert not hit[0]  # parallel ray lies on the excluded upper X face
	tangent_direction = np.asarray([1.0, -1.0, 0.0]) / math.sqrt(2.0)
	starts, ends, tangent_hit = _clip(source, [-1.0, 0.0, 0.0], tangent_direction)
	assert not tangent_hit[0]  # the ray touches one lower support corner with zero chord
	origin, direction = [-2, -2, -2], np.ones(3) / math.sqrt(3.0)
	starts, ends, hit = _clip(source, origin, direction)
	assert hit[0]
	ref = _independent_cell_reference(values, source._index_to_world, origin, direction, starts[0], ends[0])
	assert ref["chord_mm"] == pytest.approx(float(ends[0] - starts[0]), abs=PHYSICAL_ATOL_MM)
	assert _production(source, origin, direction) == pytest.approx(ref["integral"], abs=INTEGRAL_ATOL)


@pytest.mark.parametrize("shape_zyx", [(1, 1, 1), (1, 2, 3), (2, 0, 3)])
def test_v04_single_voxel_single_layer_and_empty_domains(shape_zyx):
	values = np.ones(shape_zyx, dtype=np.float32) * 1000.0
	source = _source(values, matrix=np.diag([2.0, 3.0, 4.0]))
	if 0 in shape_zyx:
		assert source.bounds_world() is None
		assert _production(source, [-2, 0, 0], [1, 0, 0]) == 0.0
		return
	if shape_zyx == (1, 1, 1):
		assert _production(source, [-4, 0, 0], [1, 0, 0]) == pytest.approx(4.0, abs=INTEGRAL_ATOL)
	else:
		origin, direction = [0, 0, -8], [0, 0, 1]
		ref = _independent_cell_reference(values, source._index_to_world, origin, direction, 0, 20)
		assert _production(source, origin, direction) == pytest.approx(ref["integral"], abs=INTEGRAL_ATOL)


def test_v05_origin_inside_support_integrates_only_the_forward_chord():
	values = np.ones((1, 1, 4), dtype=np.float32) * 1000.0
	source = _source(values)
	starts, ends, hit = _clip(source, [1.25, 0, 0], [1, 0, 0], 0, 20)
	assert hit.tolist() == [True]
	assert starts[0] == 0.0
	assert ends[0] == pytest.approx(2.25, abs=PHYSICAL_ATOL_MM)
	assert _production(source, [1.25, 0, 0], [1, 0, 0], 0, 20) == pytest.approx(4.5, abs=INTEGRAL_ATOL)


def test_v06_cone_detector_crossing_depth_window_and_parallel_half_ray():
	from plugins.virtRTG.xray.xrayProjection import XRayScene

	values = np.asarray([[[0.0]], [[1000.0]], [[3000.0]], [[7000.0]]], dtype=np.float32)
	source = _source(values, origin=[0, 0, 97], matrix=np.diag([1.0, 1.0, 2.0]))
	cone = XRayProjectionGeometry(
		detector_origin_ref=[0, 0, 100], detector_u_ref=[1, 0, 0],
		detector_v_ref=[0, 1, 0], detector_shape_hw=[1, 1],
		source_position_ref=[0, 0, 0], step_mm=0.25,
	)
	capture = XRayScene.from_sample_sources([source]).project_capture(
		XRayProjectionConfig(cone, _physics()),
	)
	# The four cells occupy z=[96,104]; the detector endpoint at z=100 retains
	# exactly the first two nonuniform cells, including their physical chord.
	assert capture.source_projections[0].line_integral_image[0, 0] == pytest.approx(6.0, abs=INTEGRAL_ATOL)
	depth = XRayProjectionGeometry(
		detector_origin_ref=[0, 0, 100], detector_u_ref=[1, 0, 0],
		detector_v_ref=[0, 1, 0], detector_shape_hw=[1, 1],
		source_position_ref=[0, 0, 0], step_mm=0.25,
		depth_window_mode="ray", depth_window_mm=[97.0, 99.0],
	)
	depth_capture = XRayScene.from_sample_sources([source]).project_capture(
		XRayProjectionConfig(depth, _physics()),
	)
	assert depth_capture.source_projections[0].line_integral_image[0, 0] == pytest.approx(3.0, abs=INTEGRAL_ATOL)
	planar_depth = XRayProjectionGeometry(
		detector_origin_ref=[0, 0, 100], detector_u_ref=[1, 0, 0],
		detector_v_ref=[0, 1, 0], detector_shape_hw=[1, 1],
		source_position_ref=[0, 0, 0], step_mm=0.25,
		depth_window_mode="planar", depth_window_mm=[0.0, 2.0],
		depth_window_origin_ref=[0, 0, 96.5], depth_window_axis_ref=[0, 0, 1],
	)
	planar_capture = XRayScene.from_sample_sources([source]).project_capture(
		XRayProjectionConfig(planar_depth, _physics()),
	)
	# The planar slab z=[96.5, 98.5] clips both adjacent 2 mm cells.
	assert planar_capture.source_projections[0].line_integral_image[0, 0] == pytest.approx(2.5, abs=INTEGRAL_ATOL)
	parallel = XRayProjectionGeometry(
		detector_origin_ref=[0, 0, 100], detector_u_ref=[1, 0, 0],
		detector_v_ref=[0, 1, 0], detector_shape_hw=[1, 1],
		ray_direction_ref=[0, 0, 1], step_mm=0.25,
	)
	parallel_capture = XRayScene.from_sample_sources([source]).project_capture(
		XRayProjectionConfig(parallel, _physics()),
	)
	assert parallel_capture.source_projections[0].line_integral_image[0, 0] == pytest.approx(24.0, abs=INTEGRAL_ATOL)


def test_v07_rotated_reflected_anisotropic_grid_and_scene_affine():
	angle = math.radians(31.0)
	rotation = np.asarray([
		[-math.cos(angle), -math.sin(angle), 0.0],
		[-math.sin(angle), math.cos(angle), 0.0],
		[0.0, 0.0, 1.0],
	])
	grid = rotation @ np.diag([0.7, 1.3, 2.1])
	values = np.arange(4 * 3 * 5, dtype=np.float32).reshape(4, 3, 5) * 250.0
	scene = np.eye(4)
	scene[:3, :3] = np.asarray([
		[1, 0, 0], [0, math.cos(0.2), -math.sin(0.2)],
		[0, math.sin(0.2), math.cos(0.2)],
	])
	scene[:3, 3] = [8.25, -4.5, 2.75]
	origin_xyz = np.asarray([3.25, -4.5, 2.75], dtype=np.float64)
	source = _source(values, origin=origin_xyz, matrix=grid, scene=scene)
	local_affine = np.eye(4, dtype=np.float64)
	local_affine[:3, :3] = grid
	local_affine[:3, 3] = origin_xyz
	expected_affine = scene.astype(np.float64) @ local_affine
	assert source.geometry is source.volumetric.volume_geometry
	lo, hi = source.bounds_world()
	grid_xyz = np.asarray(values.shape[::-1], dtype=np.float64)
	cell_index_corners = np.asarray([
		[x, y, z]
		for x in (-0.5, grid_xyz[0] - 0.5)
		for y in (-0.5, grid_xyz[1] - 0.5)
		for z in (-0.5, grid_xyz[2] - 0.5)
	])
	world_corners = (expected_affine[:3, :3] @ cell_index_corners.T).T + expected_affine[:3, 3]
	assert np.all(lo <= world_corners.min(axis=0) + PHYSICAL_ATOL_MM)
	assert np.all(hi >= world_corners.max(axis=0) - PHYSICAL_ATOL_MM)
	center = expected_affine[:3, :3] @ [2, 1, 2] + expected_affine[:3, 3]
	direction = expected_affine[:3, :3] @ [1, 0.4, 0.3]
	direction = direction / np.linalg.norm(direction)
	origin = center - 10.0 * direction
	starts, ends, hit = _clip(source, origin, direction, 0, 20)
	assert hit[0]
	ref = _independent_cell_reference(values, expected_affine, origin, direction, 0.0, 20.0)
	expected_interval = (ref["segments"][0][0], ref["segments"][-1][1])
	assert starts[0] == pytest.approx(expected_interval[0], abs=PHYSICAL_ATOL_MM)
	assert ends[0] == pytest.approx(expected_interval[1], abs=PHYSICAL_ATOL_MM)
	actual = _production(source, origin, direction, 0, 20)
	assert actual == pytest.approx(ref["integral"], abs=INTEGRAL_ATOL)


def test_v08_common_rigid_reexpression_preserves_nonzero_siddon_integral():
	values = np.arange(4 * 3 * 5, dtype=np.float32).reshape(4, 3, 5) * 250.0
	base_affine = np.eye(4, dtype=np.float64)
	base_affine[:3, :3] = np.diag([0.7, 1.3, 2.1])
	base_affine[:3, 3] = [3.25, -4.5, 2.75]
	source = _source(values, origin=base_affine[:3, 3], matrix=base_affine[:3, :3])
	base_origin, base_direction = [4.65, -3.2, -8.0], [0.0, 0.0, 1.0]
	base_reference = _independent_cell_reference(values, base_affine, base_origin, base_direction, 0.0, 100.0)
	base_value = _production(source, base_origin, base_direction, 0, 100)
	assert base_reference["chord_mm"] > 0.0
	assert base_reference["integral"] > 0.0
	assert base_value == pytest.approx(base_reference["integral"], abs=INTEGRAL_ATOL)
	angle = 0.37
	rotation = np.asarray([
		[math.cos(angle), -math.sin(angle), 0],
		[math.sin(angle), math.cos(angle), 0], [0, 0, 1],
	])
	translation = np.asarray([11.0, -13.0, 4.0])
	moved_scene = np.eye(4)
	moved_scene[:3, :3] = rotation
	moved_scene[:3, 3] = translation
	moved = _source(
		values, origin=base_affine[:3, 3], matrix=base_affine[:3, :3], scene=moved_scene,
	)
	moved_origin = rotation @ base_origin + translation
	moved_direction = rotation @ base_direction
	moved_affine = moved_scene @ base_affine
	moved_reference = _independent_cell_reference(
		values, moved_affine, moved_origin, moved_direction, 0.0, 100.0,
	)
	moved_value = _production(moved, moved_origin, moved_direction, 0, 100)
	assert moved_reference["chord_mm"] > 0.0
	assert moved_reference["integral"] > 0.0
	assert moved_value == pytest.approx(moved_reference["integral"], abs=INTEGRAL_ATOL)
	assert moved_value == pytest.approx(base_value, abs=INTEGRAL_ATOL)


@pytest.mark.parametrize("backend", ["siddon", "sampling"])
@pytest.mark.parametrize("output_mode", ["integral", "intensity"])
def test_empty_volumes_have_no_bounds_or_primary_contribution(backend, output_mode):
	from plugins.virtRTG.xray.xrayProjection import XRayScene
	from plugins.virtRTG.xray.xraySource import VolumetricXRaySource

	def adapter(values, origin, backend):
		volume = Volumetric()
		volume.m_volume = np.asarray(values, dtype=np.float32)
		volume.shape = volume.m_volume.shape
		volume.replace_geometry(RegularGridGeometry(volume.shape, origin, np.eye(3)))
		return VolumetricXRaySource(volume, volume_backend=backend, fill_value=-1000.0)

	empty = adapter(np.empty((1, 1, 0), dtype=np.float32), [0, 0, 0], backend)
	full = adapter(np.full((1, 1, 2), 1000.0, dtype=np.float32), [-0.5, 0, 0], backend)
	geometry = XRayProjectionGeometry(
		detector_origin_ref=[-3, 0, 0], detector_u_ref=[0, 1, 0],
		detector_v_ref=[0, 0, 1], detector_shape_hw=[1, 1],
		ray_direction_ref=[1, 0, 0], step_mm=0.25,
	)
	physics = XRayPhysicsModel(output_mode=output_mode)
	config = XRayProjectionConfig(geometry, physics)
	empty_scene = XRayScene.from_sample_sources([empty])
	assert empty_scene.build_projector().scene_bounds_world() is None
	empty_capture = empty_scene.project_capture(config)
	assert empty_capture.line_integral_image[0, 0] == 0.0
	assert empty_capture.source_projections[0].line_integral_image[0, 0] == 0.0
	assert empty_capture.exposure_mask[0, 0]
	assert empty_capture.detector_image[0, 0] == pytest.approx(
		1.0 if output_mode == "intensity" else 0.0, abs=INTEGRAL_ATOL,
	)

	full_capture = XRayScene.from_sample_sources([full]).project_capture(config)
	combined = XRayScene.from_sample_sources([empty, full]).project_capture(config)
	assert combined.source_projections[0].line_integral_image[0, 0] == 0.0
	assert combined.source_projections[1].line_integral_image[0, 0] == pytest.approx(
		full_capture.source_projections[0].line_integral_image[0, 0], abs=INTEGRAL_ATOL,
	)
	assert combined.line_integral_image[0, 0] == pytest.approx(
		full_capture.line_integral_image[0, 0], abs=INTEGRAL_ATOL,
	)
	assert combined.detector_image[0, 0] == pytest.approx(full_capture.detector_image[0, 0], abs=INTEGRAL_ATOL)
	assert combined.exposure_mask[0, 0]


def test_adapter_geometry_is_a_snapshot_when_host_geometry_is_replaced():
	values = np.full((1, 1, 2), 1000.0, dtype=np.float32)
	volume = Volumetric()
	volume.m_volume = values
	volume.shape = values.shape
	first_geometry = RegularGridGeometry(values.shape, [0, 0, 0], np.eye(3))
	volume.replace_geometry(first_geometry)
	retained = VolumetricXRaySource(volume, volume_backend="siddon")
	second_geometry = RegularGridGeometry(values.shape, [10, 0, 0], np.diag([2.0, 1.0, 1.0]))
	volume.replace_geometry(second_geometry)
	refreshed = VolumetricXRaySource(volume, volume_backend="siddon")
	assert retained.geometry is first_geometry
	assert refreshed.geometry is second_geometry
	assert np.array_equal(retained._index_to_world, first_geometry.affine_4x4)
	assert np.array_equal(refreshed._index_to_world, second_geometry.affine_4x4)
	assert retained.bounds_world()[0][0] == pytest.approx(-0.5)
	assert refreshed.bounds_world()[0][0] == pytest.approx(9.0)


def test_v09_siddon_is_independent_of_step_mm():
	source = _source(np.arange(24, dtype=np.float32).reshape(2, 3, 4) * 1000.0)
	args = dict(
		ray_origins=np.asarray([[-2, -2, -2]], dtype=np.float32),
		ray_directions=np.asarray([[1, 1, 1]], dtype=np.float32) / np.sqrt(3.0),
		t_starts=np.asarray([0], dtype=np.float32), t_ends=np.asarray([20], dtype=np.float32),
		physics_model=_physics(), geometry=None,
	)
	first = source.ray_integral_world(**args, step_mm=0.01)[0]
	second = source.ray_integral_world(**args, step_mm=19.0)[0]
	assert np.array_equal(first, second)


def test_distinct_disjoint_volume_supports_do_not_change_each_siddon_result():
	from plugins.virtRTG.xray.xrayProjection import XRayScene

	before = _source(np.full((1, 1, 2), 2000.0, dtype=np.float32), origin=[-10.5, 0, 0])
	original = _source(np.full((1, 1, 2), 1000.0, dtype=np.float32), origin=[-0.5, 0, 0])
	after = _source(np.full((1, 1, 2), 3000.0, dtype=np.float32), origin=[9.5, 0, 0])
	geometry = XRayProjectionGeometry(
		detector_origin_ref=[-20, 0, 0], detector_u_ref=[0, 1, 0],
		detector_v_ref=[0, 0, 1], detector_shape_hw=[1, 1],
		ray_direction_ref=[1, 0, 0], step_mm=0.3,
	)
	physics = _physics()
	config = XRayProjectionConfig(geometry, physics)
	base = XRayScene.from_sample_sources([original]).project_capture(config)
	combined = XRayScene.from_sample_sources([before, original, after]).project_capture(config)
	base_value = float(base.source_projections[0].line_integral_image[0, 0])
	combined_value = float(combined.source_projections[1].line_integral_image[0, 0])
	assert base_value == pytest.approx(4.0, abs=INTEGRAL_ATOL)
	assert combined_value == pytest.approx(base_value, abs=INTEGRAL_ATOL)
	assert combined.line_integral_image[0, 0] == pytest.approx(4.0 + 6.0 + 8.0, abs=INTEGRAL_ATOL)


def test_unsupported_slice_stack_and_missing_geometry_are_rejected():
	values = np.zeros((3, 2, 2), dtype=np.float32)
	volume = Volumetric()
	volume.m_volume = values
	volume.shape = values.shape
	with pytest.raises(GeometryError):
		VolumetricXRaySource(volume, volume_backend="siddon")
	volume.replace_geometry(SliceStackGeometry(
		values.shape, [[0, 0, 0], [0, 0, 1], [0, 0, 3]], [1, 0, 0], [0, 1, 0],
	))
	assert volume.geometry_status is GeometryKind.G3
	with pytest.raises(GeometryError):
		VolumetricXRaySource(volume, volume_backend="siddon")
	volume.replace_geometry(RegularGridGeometry(
		values.shape, np.zeros(3), [[1.0, 0.2, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]],
	))
	assert volume.geometry_status is GeometryKind.G2
	with pytest.raises(GeometryError):
		VolumetricXRaySource(volume, volume_backend="siddon")
	volume.replace_geometry(SliceStackGeometry(
		values.shape, [[0, 0, 0], [0, 0, 1], [0, 0, 2]], [1, 0, 0], [0, 1, 0],
	))
	assert volume.geometry_status is GeometryKind.G1
	assert isinstance(volume.volume_geometry, SliceStackGeometry)
	with pytest.raises(GeometryError, match="G1"):
		VolumetricXRaySource(volume, volume_backend="siddon")


def test_virtual_projector_preserves_float64_acquisition_rays_through_siddon(monkeypatch):
	"""Actual detector setup and runtime reference transform reach Siddon in float64."""
	world_translation = np.asarray(
		[1_000_000.123456789, -2_000_000.234567891, 3_000_000.345678912],
		dtype=np.float64,
	)
	reference_transform = np.eye(4, dtype=np.float64)
	reference_transform[:3, 3] = world_translation
	source = _source(
		np.zeros((3, 3, 3), dtype=np.float32),
		scene=reference_transform,
		fill=-1000.0,
	)
	geometry = XRayProjectionGeometry.from_detector_pose(
		detector_center_ref=[1.0, 1.0, 10.0],
		detector_normal_ref=[0.0, 0.0, -1.0],
		detector_up_ref=[0.0, 1.0, 0.0],
		detector_shape_hw=[1, 1],
		detector_pixel_size_mm=0.25,
		source_position_ref=[1.0, 1.0, -10.0],
	)
	assert np.asarray(geometry.detector_origin_ref).dtype == np.float64
	assert np.asarray(geometry.source_position_ref).dtype == np.float64

	observed = []
	original = VolumetricXRaySource._siddon_integral_vectorized

	def inspect_siddon(self, **kwargs):
		observed.append((
			np.asarray(kwargs["ray_origins_world"]).dtype,
			np.asarray(kwargs["ray_directions_world"]).dtype,
			np.asarray(kwargs["ray_origins_world"]).copy(),
			np.asarray(kwargs["ray_directions_world"]).copy(),
		))
		return original(self, **kwargs)

	monkeypatch.setattr(VolumetricXRaySource, "_siddon_integral_vectorized", inspect_siddon)
	projection = XRayProjector([source]).project(
		geometry,
		_physics(),
		reference_transform=reference_transform,
	)

	assert observed
	ray_origin_dtype, ray_direction_dtype, ray_origins, ray_directions = observed[0]
	assert ray_origin_dtype == np.dtype(np.float64)
	assert ray_direction_dtype == np.dtype(np.float64)
	np.testing.assert_allclose(
		ray_origins[0] - world_translation,
		[1.0, 1.0, -10.0],
		rtol=0.0,
		atol=1e-9,
	)
	np.testing.assert_allclose(ray_directions[0], [0.0, 0.0, 1.0], rtol=0.0, atol=1e-12)
	assert source._volume.dtype == np.dtype(np.float32)
	assert projection.line_integral_image.dtype == np.dtype(np.float32)
	assert np.isfinite(projection.line_integral_image).all()
