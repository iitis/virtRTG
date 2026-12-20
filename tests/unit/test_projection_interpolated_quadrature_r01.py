"""R01 regressions for volume reconstruction and source-local quadrature."""

from __future__ import annotations

import math

import numpy as np
import pytest
from scipy.ndimage import map_coordinates

from dpVision import Mesh, Volumetric
from dpVision.volumeGeometry import RegularGridGeometry
from plugins.virtRTG.xray.xrayProjection import (
	XRayPhysicsModel,
	XRayProjectionConfig,
	XRayProjectionGeometry,
	XRayScalarPreprocessor,
	XRayScene,
	XRayProjector,
)
from plugins.virtRTG.xray.xraySource import MeshXRaySource, VolumetricXRaySource, XRayMaterialResponseConfig
from plugins.virtRTG.xray.xrayTransport import XRayTransportModel


def _source(values, *, origin=(0.0, 0.0, 0.0), basis=None, interpolation="linear",
		backend="sampling", fill=-1000.0, scalar_scale=1.0, scalar_bias=0.0,
		attenuation_multiplier=1.0, scalar_preprocessor=None, material_response_config=None):
	values = np.asarray(values)
	volume = Volumetric()
	volume.m_volume = values
	volume.shape = values.shape
	volume.replace_geometry(RegularGridGeometry(
		values.shape, origin, np.eye(3) if basis is None else basis,
	))
	return VolumetricXRaySource(
		volume, interpolation=interpolation, volume_backend=backend, fill_value=fill,
		scalar_scale=scalar_scale, scalar_bias=scalar_bias,
		attenuation_multiplier=attenuation_multiplier, scalar_preprocessor=scalar_preprocessor,
		material_response_config=material_response_config,
	)


def _linear_field(values_zyx, q_xyz):
	"""Independent trilinear reconstruction with edge extension."""
	shape = np.asarray(values_zyx.shape[::-1], dtype=np.int64)
	q = np.clip(np.asarray(q_xyz, dtype=np.float64), 0.0, shape - 1.0)
	lo = np.floor(q).astype(np.int64)
	hi = np.minimum(lo + 1, shape - 1)
	f = q - lo
	out = 0.0
	for dz in (0, 1):
		for dy in (0, 1):
			for dx in (0, 1):
				index = np.where([dx, dy, dz], hi, lo)
				weight = np.prod(np.where([dx, dy, dz], f, 1.0 - f))
				out += weight * float(values_zyx[index[2], index[1], index[0]])
	return out


def _gauss_reference(values, affine, origin, direction, t0, t1, kind="linear"):
	"""Integrate an independently evaluated reconstruction over ray pieces."""
	values = np.asarray(values)
	affine = np.asarray(affine, dtype=np.float64)
	q0 = np.linalg.solve(affine[:3, :3], np.asarray(origin, dtype=np.float64) - affine[:3, 3])
	qd = np.linalg.solve(affine[:3, :3], np.asarray(direction, dtype=np.float64))
	shape = np.asarray(values.shape[::-1], dtype=np.int64)
	lo, hi = float(t0), float(t1)
	for axis in range(3):
		lower, upper = -0.5, float(shape[axis]) - 0.5
		if qd[axis] == 0.0:
			if not lower <= q0[axis] < upper:
				return 0.0
			continue
		a, b = (lower - q0[axis]) / qd[axis], (upper - q0[axis]) / qd[axis]
		lo, hi = max(lo, min(a, b)), min(hi, max(a, b))
	if hi <= lo:
		return 0.0
	breaks = [lo, hi]
	for axis in range(3):
		if qd[axis] != 0.0:
			for plane in range(int(shape[axis])):
				t = (float(plane) - q0[axis]) / qd[axis]
				if t0 < t < t1:
					breaks.append(float(t))
	breaks.sort()
	if kind == "linear":
		nodes, weights = np.polynomial.legendre.leggauss(2)
	else:
		# Cubic tensor-product splines can restrict to degree nine on an oblique ray.
		nodes, weights = np.polynomial.legendre.leggauss(8)
	total = 0.0
	for left, right in zip(breaks, breaks[1:]):
		middle, half = 0.5 * (left + right), 0.5 * (right - left)
		for node, weight in zip(nodes, weights):
			q = np.clip(q0 + (middle + half * node) * qd, 0.0, shape - 1.0)
			if kind == "linear":
				scalar = _linear_field(values, q)
			else:
				coords = np.asarray([[q[2]], [q[1]], [q[0]]], dtype=np.float64)
				scalar = float(map_coordinates(values, coords, order=3, mode="constant", prefilter=True)[0])
			mu = max(0.0, 1.0 + scalar / 1000.0)
			total += half * weight * mu
	return total


def _independent_centered_siddon(values, origin, direction, start, end):
	"""Integrate a nearest-cell field from explicit centered-cell plane chords."""
	values = np.asarray(values)
	shape = np.asarray(values.shape[::-1], dtype=np.int64)
	q0 = np.asarray(origin, dtype=np.float64)
	qd = np.asarray(direction, dtype=np.float64)
	lo, hi = float(start), float(end)
	for axis in range(3):
		lower, upper = -0.5, float(shape[axis]) - 0.5
		if qd[axis] == 0.0:
			if not lower <= q0[axis] < upper:
				return 0.0
			continue
		a, b = (lower - q0[axis]) / qd[axis], (upper - q0[axis]) / qd[axis]
		lo, hi = max(lo, min(a, b)), min(hi, max(a, b))
	if hi <= lo:
		return 0.0
	breaks = [lo, hi]
	for axis in range(3):
		if qd[axis] != 0.0:
			for boundary in np.arange(shape[axis] + 1, dtype=np.float64) - 0.5:
				t = (boundary - q0[axis]) / qd[axis]
				if lo < t < hi:
					breaks.append(float(t))
	breaks.sort()
	result = 0.0
	for left, right in zip(breaks, breaks[1:]):
		if right <= left:
			continue
		q = q0 + (left + 0.5 * (right - left)) * qd
		indices = []
		for axis in range(3):
			cell = next((index for index in range(int(shape[axis]))
				if index - 0.5 <= q[axis] < index + 0.5), None)
			if cell is None:
				break
			indices.append(cell)
		if len(indices) != 3:
			continue
		hu = float(values[indices[2], indices[1], indices[0]])
		result += (right - left) * max(0.0, (hu + 1000.0) / 1000.0)
	return result


def test_v10_nearest_half_open_cells_and_linear_outer_half_cell_extension():
	values = np.arange(2 * 3 * 4, dtype=np.float32).reshape(2, 3, 4) * 100.0
	nearest = _source(values, interpolation="nearest")
	linear = _source(values, interpolation="linear")
	points = np.asarray([
		[-0.5, 1.0, 0.0], [3.499, 1.0, 0.0], [3.5, 1.0, 0.0],
		[1.0, -0.5, 0.0], [1.0, 2.499, 0.0], [1.0, 2.5, 0.0],
		[1.0, 1.0, -0.5], [1.0, 1.0, 1.499], [1.0, 1.0, 1.5],
	], dtype=np.float64)
	actual_nearest = nearest.sample_scalar_world(points)
	assert actual_nearest[0] == values[0, 1, 0]
	assert actual_nearest[1] == values[0, 1, 3]
	assert actual_nearest[2] == -1000.0
	assert actual_nearest[3] == values[0, 0, 1]
	assert actual_nearest[4] == values[0, 2, 1]
	assert actual_nearest[5] == -1000.0
	assert actual_nearest[6] == values[0, 1, 1]
	assert actual_nearest[7] == values[1, 1, 1]
	assert actual_nearest[8] == -1000.0
	# Linear interpolation extends the edge sample across physical outer half cells.
	assert linear.sample_scalar_world(points[[0, 1, 3, 4, 6, 7]]).tolist() == pytest.approx(
		[values[0, 1, 0], values[0, 1, 3], values[0, 0, 1], values[0, 2, 1],
		 values[0, 1, 1], values[1, 1, 1]], abs=1e-5,
	)


@pytest.mark.parametrize("interpolation", ["nearest", "linear", "cubic"])
def test_v10_transformed_support_boundary_and_singleton_layer(interpolation):
	values = np.asarray([[[25.0, 75.0, 125.0]]], dtype=np.float32)
	basis = np.asarray([[0.0, -2.0, 0.0], [-3.0, 0.0, 0.0], [0.0, 0.0, 4.0]])
	origin = np.asarray([7.0, -3.0, 11.0])
	source = _source(values, origin=origin, basis=basis, interpolation=interpolation)
	# Singleton Y/Z axes retain centered support after reflection and anisotropic
	# scaling; X contains three distinct samples.
	points_index = np.asarray([
		[-0.5, 0.0, 0.0], [2.499, 0.0, 0.0], [2.5, 0.0, 0.0],
		[1.0, -0.5, 0.0], [1.0, 0.499, 0.0], [1.0, 0.5, 0.0],
		[1.0, 0.0, -0.5], [1.0, 0.0, 0.499], [1.0, 0.0, 0.5],
	])
	world = (basis @ points_index.T).T + origin
	sampled = source.sample_scalar_world(world)
	assert sampled[[0, 1]].tolist() == pytest.approx([25.0, 125.0])
	assert sampled[[2, 5, 8]].tolist() == [-1000.0, -1000.0, -1000.0]
	assert sampled[[3, 4, 6, 7]].tolist() == pytest.approx([75.0, 75.0, 75.0, 75.0])


@pytest.mark.parametrize("mode", ["linear", "cubic"])
def test_v10_affine_interpolation_matches_independent_quadrature_reference(mode):
	z, y, x = np.indices((5, 4, 6), dtype=np.float64)
	values = (37.0 + 101.0 * x + 53.0 * y + 29.0 * z + 7.0 * x * y + 3.0 * y * z).astype(np.float32)
	angle = 0.31
	basis = np.asarray([
		[-0.8 * math.cos(angle), -1.2 * math.sin(angle), 0.0],
		[-0.8 * math.sin(angle), 1.2 * math.cos(angle), 0.0],
		[0.0, 0.0, 1.7],
	])
	affine = np.eye(4)
	affine[:3, :3] = basis
	affine[:3, 3] = [4.25, -2.0, 8.5]
	source = _source(values, origin=affine[:3, 3], basis=basis, interpolation=mode)
	q0 = np.asarray([0.21, 0.42, 0.33])
	qd = np.asarray([0.73, 0.27, 0.38])
	origin = affine[:3, :3] @ q0 + affine[:3, 3]
	direction_unscaled = affine[:3, :3] @ qd
	world_speed = float(np.linalg.norm(direction_unscaled))
	direction = direction_unscaled / world_speed
	assert float(np.linalg.norm(direction)) == pytest.approx(1.0, abs=1e-15)
	t0, t1 = 0.0, 2.0 * world_speed
	index_points = np.asarray([q0 + (t / world_speed) * qd for t in (0.0, 0.1, 0.9, 1.9)])
	world_points = (affine[:3, :3] @ index_points.T).T + affine[:3, 3]
	if mode == "linear":
		ref_values = [_linear_field(values, q) for q in index_points]
	else:
		ref_values = [float(map_coordinates(values, [[q[2]], [q[1]], [q[0]]], order=3,
			mode="constant", prefilter=True)[0]) for q in index_points]
	assert source.sample_scalar_world(world_points) == pytest.approx(ref_values, abs=1e-4)
	assert source.sample_scalar_world(np.asarray([origin]))[0] != -1000.0
	physics = XRayPhysicsModel(mu_air=0.0, mu_water=1.0, hounsfield_air=1000.0)
	ref = _gauss_reference(values, affine, origin, direction, t0, t1, mode)
	def integrate(step):
		result = XRayTransportModel([source]).integrate(
			geometry=None, physics_model=physics, reference_transform=np.eye(4),
			ray_origins=np.asarray([origin], dtype=np.float32),
			ray_directions=np.asarray([direction], dtype=np.float32),
			t_starts=np.asarray([t0]), t_ends=np.asarray([t1]),
			hit_mask=np.asarray([True]), hit_indices=np.asarray([0]),
			detector_shape_hw=(1, 1), step_mm=step,
		)
		return float(result.total_primary_integral[0])
	coarse, fine = integrate(0.2), integrate(0.05)
	assert abs(fine - ref) <= 0.015
	assert abs(coarse - ref) <= 0.06


def test_v13_cubic_constant_and_knot_reproduction_with_outer_extension():
	constant = np.full((3, 4, 5), 123.5, dtype=np.float32)
	source = _source(constant, interpolation="cubic")
	points = np.asarray([
		[-0.5, 0.0, 0.0], [4.499, 3.499, 2.499], [1.25, 2.5, 1.5],
	])
	assert source.sample_scalar_world(points) == pytest.approx([123.5] * 3, abs=1e-5)
	values = np.arange(3 * 4 * 5, dtype=np.float32).reshape(3, 4, 5)
	knots = np.asarray([[x, y, z] for z in range(3) for y in range(4) for x in range(5)], dtype=np.float64)
	knotted = _source(values, interpolation="cubic").sample_scalar_world(knots)
	assert knotted == pytest.approx(values.reshape(-1), abs=1e-4)


def test_v14_cubic_nonuniform_reconstruction_preserves_historical_constant_mode():
	values = np.asarray([[[0.0, 1000.0, -500.0, 3000.0]]], dtype=np.float32)
	query = np.asarray([[0.25, 0.0, 0.0]], dtype=np.float64)
	source = _source(values, interpolation="cubic")
	actual = float(source.sample_scalar_world(query)[0])
	historical = float(map_coordinates(
		values, [[0.0], [0.0], [0.25]], order=3, mode="constant", prefilter=True,
	)[0])
	changed_mode = float(map_coordinates(
		values, [[0.0], [0.0], [0.25]], order=3, mode="nearest", prefilter=True,
	)[0])
	assert historical == pytest.approx(193.75, abs=1e-4)
	assert actual == pytest.approx(historical, abs=1e-5)
	assert abs(actual - changed_mode) > 100.0
	coefficients = source._prepare_cubic_coefficients()
	prepared = float(source._sample_scalar_world(query, cubic_coefficients=coefficients)[0])
	assert prepared == pytest.approx(historical, abs=1e-5)
	assert not hasattr(source, "_cubic_coefficients")
	class _CubicSubclass(VolumetricXRaySource):
		def sample_scalar_world(self, points_world):
			return np.full(len(points_world), 321.0, dtype=np.float32)
	subclass_source = _CubicSubclass(source.volumetric, interpolation="cubic")
	physics = XRayPhysicsModel()
	assert subclass_source.sample_attenuation_world(query, physics)[0] == pytest.approx(
		physics.scalar_to_mu([321.0])[0], abs=1e-6,
	)


def test_v14_nearest_nextafter_cell_ownership_is_half_open_for_internal_and_outer_faces():
	values = np.asarray([[[10.0, 20.0, 30.0]]], dtype=np.float32)
	source = _source(values, interpolation="nearest")
	below_half = np.nextafter(0.5, -np.inf)
	above_half = np.nextafter(0.5, np.inf)
	below_one_half = np.nextafter(1.5, -np.inf)
	above_one_half = np.nextafter(1.5, np.inf)
	below_upper = np.nextafter(2.5, -np.inf)
	below_lower = np.nextafter(-0.5, -np.inf)
	points = np.asarray([
		[below_lower, 0, 0], [-0.5, 0, 0], [below_half, 0, 0], [0.5, 0, 0],
		[above_half, 0, 0], [below_one_half, 0, 0], [1.5, 0, 0], [above_one_half, 0, 0],
		[below_upper, 0, 0], [2.5, 0, 0],
	], dtype=np.float64)
	assert source.sample_scalar_world(points).tolist() == [
		-1000.0, 10.0, 10.0, 20.0, 20.0, 20.0, 30.0, 30.0, 30.0, -1000.0,
	]
	singleton = _source(np.asarray([[[77.0]]], dtype=np.float32), interpolation="nearest")
	singleton_points = np.asarray([
		[np.nextafter(-0.5, np.inf), 0, 0], [-0.5, 0, 0],
		[np.nextafter(0.5, -np.inf), 0, 0], [0.5, 0, 0],
	], dtype=np.float64)
	assert singleton.sample_scalar_world(singleton_points).tolist() == [77.0, 77.0, 77.0, -1000.0]


def test_v14_siddon_integrates_ray_parallel_to_singleton_upper_face_inside_support():
	source = _source(np.asarray([[[0.0]]], dtype=np.float32), backend="siddon", interpolation="nearest")
	physics = XRayPhysicsModel(mu_air=0.0, mu_water=1.0, hounsfield_air=-1000.0)
	inside_x = np.nextafter(0.5, -np.inf)
	values, _ = source.ray_integral_world(
		ray_origins=np.asarray([[inside_x, 0.0, -0.5]], dtype=np.float64),
		ray_directions=np.asarray([[0.0, 0.0, 1.0]], dtype=np.float64),
		t_starts=np.asarray([0.0]), t_ends=np.asarray([1.0]),
		physics_model=physics, step_mm=1.0,
	)
	assert values.tolist() == pytest.approx([1.0], abs=1e-7)
	outside, _ = source.ray_integral_world(
		ray_origins=np.asarray([[0.5, 0.0, -0.5]], dtype=np.float64),
		ray_directions=np.asarray([[0.0, 0.0, 1.0]], dtype=np.float64),
		t_starts=np.asarray([0.0]), t_ends=np.asarray([1.0]),
		physics_model=physics, step_mm=1.0,
	)
	assert outside.tolist() == [0.0]


def test_v14_siddon_uses_half_open_ownership_at_adjacent_internal_and_outer_faces():
	values = np.asarray([[[0.0, 1000.0, 2000.0]]], dtype=np.float32)
	source = _source(values, backend="siddon", interpolation="nearest")
	below_half = np.nextafter(0.5, -np.inf)
	above_half = np.nextafter(0.5, np.inf)
	below_one_half = np.nextafter(1.5, -np.inf)
	above_one_half = np.nextafter(1.5, np.inf)
	x = np.asarray([
		np.nextafter(-0.5, -np.inf), -0.5, below_half, 0.5, above_half,
		below_one_half, 1.5, above_one_half, np.nextafter(2.5, -np.inf), 2.5,
	], dtype=np.float64)
	origins = np.column_stack((x, np.zeros(len(x)), np.full(len(x), -0.5)))
	directions = np.tile(np.asarray([[0.0, 0.0, 1.0]]), (len(x), 1))
	values_out, _ = source.ray_integral_world(
		ray_origins=origins, ray_directions=directions,
		t_starts=np.zeros(len(x)), t_ends=np.ones(len(x)),
		physics_model=XRayPhysicsModel(mu_air=0.0, mu_water=1.0, hounsfield_air=-1000.0),
		step_mm=1.0,
	)
	assert values_out.tolist() == pytest.approx([0.0, 1.0, 1.0, 2.0, 2.0, 2.0, 3.0, 3.0, 3.0, 0.0], abs=1e-7)


def test_v14_nearest_midpoint_sampling_converges_to_independent_centered_siddon():
	z, y, x = np.indices((4, 4, 4), dtype=np.float32)
	values = (-800.0 + 180.0 * x + 120.0 * y + 75.0 * z).astype(np.float32)
	origin = np.asarray([-1.0, 0.2, 0.3], dtype=np.float64)
	direction = np.asarray([1.0, 0.23, 0.17], dtype=np.float64)
	direction /= np.linalg.norm(direction)
	reference = _independent_centered_siddon(values, origin, direction, 0.0, 20.0)
	physics = XRayPhysicsModel(mu_air=0.0, mu_water=1.0, hounsfield_air=-1000.0)
	def integrate(step):
		source = _source(values, interpolation="nearest", backend="sampling")
		result = XRayTransportModel([source]).integrate(
			geometry=None, physics_model=physics, reference_transform=np.eye(4),
			ray_origins=origin[None, :], ray_directions=direction[None, :],
			t_starts=np.asarray([0.0]), t_ends=np.asarray([20.0]), hit_mask=np.asarray([True]),
			hit_indices=np.asarray([0]), detector_shape_hw=(1, 1), step_mm=step,
		)
		return float(result.total_primary_integral[0])
	coarse, fine = integrate(0.5), integrate(0.05)
	assert reference > 0.0
	assert abs(fine - reference) < abs(coarse - reference)
	assert abs(fine - reference) < 0.08


def test_v10_fill_is_scalar_only_and_physical_attenuation_is_zero_outside_support():
	values = np.full((2, 2, 2), 500.0, dtype=np.float32)
	source = _source(values, interpolation="linear", fill=9000.0, scalar_scale=2.0,
		scalar_bias=3017.0, attenuation_multiplier=3.0,
		scalar_preprocessor=XRayScalarPreprocessor(mode="percentile_rescale",
			input_low_percentile=0.0, input_high_percentile=100.0),
		material_response_config=XRayMaterialResponseConfig(enabled=True, mode="linear",
			window_center=3000.0, window_width=12000.0, window_mode="hard"))
	points = np.asarray([[0.0, 0.0, 0.0], [1.50001, 0.0, 0.0], [-0.50001, 0.0, 0.0]])
	assert source.sample_scalar_world(points)[1:].tolist() == [8017.0, 8017.0]
	physics = XRayPhysicsModel(mu_air=0.0, mu_water=1.0, hounsfield_air=1000.0)
	mu = source.sample_attenuation_world(points, physics)
	assert mu[0] > 0.0
	assert mu[1:].tolist() == [0.0, 0.0]


@pytest.mark.parametrize("interval,step,expected", [
	((0.2, 0.3), 0.7, 0.05),      # mu=0.5/mm, chord=0.1 mm
	((0.2, 1.2), 0.25, 0.5),      # exact multiple
	((0.2, 1.31), 0.5, 0.555),    # partial final segment
	((0.0, 1.0), 0.3, 0.5),       # three full segments and one partial segment
])
def test_v11_source_local_midpoint_weights_conserve_homogeneous_chord(interval, step, expected):
	values = np.zeros((1, 1, 4), dtype=np.float32)
	source = _source(values, backend="sampling", interpolation="nearest")
	starts, ends = np.asarray([interval[0]]), np.asarray([interval[1]])
	result = XRayTransportModel([source]).integrate(
		geometry=None, physics_model=XRayPhysicsModel(mu_air=0.0, mu_water=0.5, hounsfield_air=-1000.0),
		reference_transform=np.eye(4), ray_origins=np.asarray([[-0.5, 0.0, 0.0]], dtype=np.float32),
		ray_directions=np.asarray([[1.0, 0.0, 0.0]], dtype=np.float32), t_starts=starts, t_ends=ends,
		hit_mask=np.asarray([True]), hit_indices=np.asarray([0]), detector_shape_hw=(1, 1), step_mm=step,
	)
	assert result.total_primary_integral[0] == pytest.approx(expected, abs=2e-6)


def test_v14_positive_subnormal_interval_still_emits_one_midpoint_segment(monkeypatch):
	source = _source(np.asarray([[[0.0]]], dtype=np.float32), interpolation="nearest")
	observed = []
	original = source._sample_attenuation_world
	def record(points_world, physics_model, **kwargs):
		observed.extend(np.asarray(points_world, dtype=np.float64).tolist())
		return original(points_world, physics_model, **kwargs)
	monkeypatch.setattr(source, "_sample_attenuation_world", record)
	start = 1.0
	end = np.nextafter(start, np.inf)
	result = XRayTransportModel([source]).integrate(
		geometry=None, physics_model=XRayPhysicsModel(mu_air=0.0, mu_water=1.0, hounsfield_air=-1000.0),
		reference_transform=np.eye(4), ray_origins=np.asarray([[-1.0, 0.0, 0.0]]),
		ray_directions=np.asarray([[1.0, 0.0, 0.0]]), t_starts=np.asarray([start]), t_ends=np.asarray([end]),
		hit_mask=np.asarray([True]), hit_indices=np.asarray([0]), detector_shape_hw=(1, 1), step_mm=1e308,
	)
	assert end > start
	assert len(observed) == 1
	assert result.total_work_count == 1


def test_v15_sampled_volume_work_count_sums_each_ray_once_across_batches(monkeypatch):
	import plugins.virtRTG.xray.xrayTransport as transport_module

	monkeypatch.setattr(transport_module, "TRANSPORT_BATCH_SIZE", 3)
	source = _source(np.zeros((1, 1, 1), dtype=np.float32), interpolation="nearest", backend="sampling")
	observed = []
	original = source._sample_attenuation_world
	def record(points_world, physics_model, **kwargs):
		observed.extend(np.asarray(points_world, dtype=np.float64).tolist())
		return original(points_world, physics_model, **kwargs)
	monkeypatch.setattr(source, "_sample_attenuation_world", record)
	ray_count = 7
	result = XRayTransportModel([source]).integrate(
		geometry=None, physics_model=XRayPhysicsModel(mu_air=0.0, mu_water=1.0, hounsfield_air=-1000.0),
		reference_transform=np.eye(4), ray_origins=np.tile([[0.0, 0.0, -0.5]], (ray_count, 1)),
		ray_directions=np.tile([[0.0, 0.0, 1.0]], (ray_count, 1)),
		t_starts=np.zeros(ray_count), t_ends=np.ones(ray_count),
		hit_mask=np.ones(ray_count, dtype=bool), hit_indices=np.arange(ray_count),
		detector_shape_hw=(1, ray_count), step_mm=1.0,
	)
	assert len(observed) == ray_count
	assert result.total_work_count == ray_count
	assert result.per_source_stats[0]["work_count"] == ray_count
	assert np.array_equal(result.per_source_primary_integrals[0], np.ones(ray_count, dtype=np.float32))


@pytest.mark.parametrize("backend", ["sampling", "siddon"])
def test_v15_unresolvable_positive_interval_can_round_midpoint_to_excluded_face(backend):
	"""An interval with no representable interior midpoint may yield zero attenuation integral."""
	source = _source(np.zeros((1, 1, 1), dtype=np.float32), interpolation="nearest", backend=backend)
	start = np.nextafter(0.5, -np.inf)
	end = 0.5
	result = XRayTransportModel([source]).integrate(
		geometry=None, physics_model=XRayPhysicsModel(mu_air=0.0, mu_water=1.0, hounsfield_air=-1000.0),
		reference_transform=np.eye(4), ray_origins=np.asarray([[0.0, 0.0, 0.0]]),
		ray_directions=np.asarray([[1.0, 0.0, 0.0]]), t_starts=np.asarray([start]), t_ends=np.asarray([end]),
		hit_mask=np.asarray([True]), hit_indices=np.asarray([0]), detector_shape_hw=(1, 1), step_mm=1.0,
	)
	assert end - start == 5.551115123125783e-17
	assert result.total_primary_integral[0] == 0.0


def _parallel_geometry(step_mm=0.37):
	return XRayProjectionGeometry(
		detector_origin_ref=[0.0, 0.0, -2.0], detector_u_ref=[1.0, 0.0, 0.0],
		detector_v_ref=[0.0, 1.0, 0.0], detector_shape_hw=[1, 1],
		ray_direction_ref=[0.0, 0.0, 1.0], step_mm=step_mm,
	)


def test_v14_full_capture_preserves_mixed_source_isolation_order_and_scene_bounds():
	values_sampled = np.asarray([[[0.0]], [[500.0]], [[-250.0]], [[1000.0]]], dtype=np.float32)
	values_siddon = np.asarray([[[1000.0]], [[0.0]], [[1500.0]], [[-500.0]]], dtype=np.float32)
	values_zero = np.full((4, 1, 1), -1000.0, dtype=np.float32)
	sampled = _source(values_sampled, origin=(0, 0, 0), interpolation="linear", backend="sampling")
	siddon = _source(values_siddon, origin=(0, 0, 10), interpolation="nearest", backend="siddon")
	zero = _source(values_zero, origin=(0, 0, 40), interpolation="nearest", backend="sampling")
	for adapter, label in ((sampled, "sampled"), (siddon, "siddon"), (zero, "zero")):
		adapter.volumetric.label = label
	geometry = _parallel_geometry()
	physics = XRayPhysicsModel(mu_air=0.0, mu_water=1.0, hounsfield_air=-1000.0)
	config = XRayProjectionConfig(geometry, physics)
	individual = {
		adapter.volumetric.label: XRayProjector([adapter]).project_capture(config)
		for adapter in (sampled, siddon, zero)
	}
	forward_projector = XRayProjector([sampled, siddon, zero])
	reversed_projector = XRayProjector([zero, siddon, sampled])
	without_zero_bounds = XRayProjector([sampled, siddon]).scene_bounds_world()
	with_zero_bounds = forward_projector.scene_bounds_world()
	assert with_zero_bounds[1][2] > without_zero_bounds[1][2]
	forward = forward_projector.project_capture(config, return_stats=True)
	reversed = reversed_projector.project_capture(config, return_stats=True)
	assert [entry["source_index"] for entry in forward.stats.per_source_stats] == [0, 1, 2]
	assert [entry["source_index"] for entry in reversed.stats.per_source_stats] == [0, 1, 2]
	assert [entry["label"] for entry in forward.stats.per_source_stats] == ["sampled", "siddon", "zero"]
	assert ["interpolation" in entry for entry in forward.stats.per_source_stats] == [True, True, True]
	assert forward.stats.per_source_stats[0]["interpolation"] == "linear"
	assert forward.stats.per_source_stats[1]["volume_backend"] == "siddon"
	assert forward.stats.per_source_stats[2]["interpolation"] == "nearest"
	def contributions(capture):
		return {entry.label: entry.line_integral_image for entry in capture.source_projections}
	forward_by_label, reversed_by_label = contributions(forward), contributions(reversed)
	for label in ("sampled", "siddon", "zero"):
		assert np.array_equal(forward_by_label[label], individual[label].source_projections[0].line_integral_image)
		assert np.array_equal(reversed_by_label[label], individual[label].source_projections[0].line_integral_image)
	assert np.array_equal(forward_by_label["sampled"], reversed_by_label["sampled"])
	assert np.array_equal(forward_by_label["siddon"], reversed_by_label["siddon"])
	assert np.array_equal(forward_by_label["zero"], np.zeros((1, 1), dtype=np.float32))
	assert np.array_equal(forward.line_integral_image, reversed.line_integral_image)
	assert float(forward.line_integral_image[0, 0]) == pytest.approx(
		float(forward_by_label["sampled"][0, 0] + forward_by_label["siddon"][0, 0]), abs=1e-6,
	)
	overlap = _source(values_siddon, origin=(0, 0, 0), interpolation="nearest", backend="siddon")
	overlap.volumetric.label = "overlap"
	overlap_capture = XRayProjector([sampled, overlap]).project_capture(config)
	overlap_sum = sum((entry.line_integral_image for entry in overlap_capture.source_projections),
		np.zeros((1, 1), dtype=np.float32))
	assert np.array_equal(overlap_capture.line_integral_image, overlap_sum)
	assert overlap_capture.line_integral_image[0, 0] > forward_by_label["sampled"][0, 0]


def test_v19_mixed_sampled_siddon_mesh_capture_is_additive_and_permutation_stable():
	"""Production capture attributes three distinct source paths independently."""
	def volume_source(z, backend, label, scalar):
		adapter = _source(np.full((1, 1, 2), scalar, dtype=np.float32),
			origin=(0, 0, z), interpolation="nearest", backend=backend)
		adapter.volumetric.label = label
		return adapter
	sampled = volume_source(0.0, "sampling", "sampled", 1000.0)
	siddon = volume_source(6.0, "siddon", "siddon", 500.0)
	mesh = Mesh()
	mesh.m_vertices = np.asarray([
		[-0.5,-0.5,2.5],[0.5,-0.5,2.5],[0.5,0.5,2.5],[-0.5,0.5,2.5],
		[-0.5,-0.5,3.5],[0.5,-0.5,3.5],[0.5,0.5,3.5],[-0.5,0.5,3.5],
	], dtype=np.float32)
	mesh.m_faces = np.asarray([
		[0,2,1],[0,3,2],[4,5,6],[4,6,7],[0,1,5],[0,5,4],
		[1,2,6],[1,6,5],[2,3,7],[2,7,6],[3,0,4],[3,4,7],
	], dtype=np.int32)
	mesh_source = MeshXRaySource(mesh, scalar_value=1500.0)
	mesh_source.projection_label = "mesh"
	geometry = XRayProjectionGeometry(
		detector_origin_ref=[0, 0, 10], detector_u_ref=[1, 0, 0], detector_v_ref=[0, 1, 0],
		detector_shape_hw=[1, 1], source_position_ref=[0, 0, -5], step_mm=0.4,
	)
	physics = XRayPhysicsModel(mu_air=0.0, mu_water=0.5, hounsfield_air=-1000.0)
	config = XRayProjectionConfig(geometry, physics)
	sources = [sampled, siddon, mesh_source]
	individual = [XRayProjector([source]).project_capture(config, return_stats=True) for source in sources]
	forward = XRayProjector(sources).project_capture(config, return_stats=True)
	permuted = XRayProjector(list(reversed(sources))).project_capture(config, return_stats=True)
	assert [item.label for item in forward.source_projections] == ["sampled", "siddon", "mesh"]
	assert [item.source_index for item in forward.source_projections] == [0, 1, 2]
	assert [item["label"] for item in forward.stats.per_source_stats] == ["sampled", "siddon", "mesh"]
	assert [item["source_index"] for item in permuted.stats.per_source_stats] == [0, 1, 2]
	for index, expected in enumerate(individual):
		assert np.array_equal(forward.source_projections[index].line_integral_image,
			expected.source_projections[0].line_integral_image)
		assert np.array_equal(permuted.source_projections[2-index].line_integral_image,
			expected.source_projections[0].line_integral_image)
		assert forward.stats.per_source_stats[index]["work_count"] > 0
		assert forward.source_projections[index].line_integral_image[0, 0] > 0.0
	assert np.array_equal(forward.line_integral_image, sum(
		(item.line_integral_image for item in forward.source_projections), np.zeros((1, 1), dtype=np.float32),
	))
	assert np.array_equal(permuted.line_integral_image, forward.line_integral_image)
	assert forward.stats.per_source_stats[0]["interpolation"] == "nearest"
	assert forward.stats.per_source_stats[1]["volume_backend"] == "siddon"
	assert forward.stats.per_source_stats[2]["effective_backend"] == "analytic_bvh"
	contribution_values = [float(item.line_integral_image[0, 0]) for item in forward.source_projections]
	assert len(set(contribution_values)) == 3


def test_v14_progress_callbacks_are_periodic_and_monotonic_for_mixed_and_generic_sources(monkeypatch):
	import plugins.virtRTG.xray.xrayTransport as transport_module
	monkeypatch.setattr(transport_module, "TRANSPORT_BATCH_SIZE", 2)
	values = np.zeros((1, 1, 4), dtype=np.float32)
	sampled = _source(values, interpolation="linear", backend="sampling")
	siddon = _source(values, interpolation="nearest", backend="siddon")
	origins = np.tile(np.asarray([[0.0, 0.0, -1.0]], dtype=np.float32), (5, 1))
	directions = np.tile(np.asarray([[0.0, 0.0, 1.0]], dtype=np.float32), (5, 1))
	kwargs = dict(
		geometry=None, physics_model=XRayPhysicsModel(mu_air=0.0, mu_water=0.5, hounsfield_air=-1000.0),
		reference_transform=np.eye(4), ray_origins=origins, ray_directions=directions,
		t_starts=np.full(5, 0.0), t_ends=np.full(5, 6.0), hit_mask=np.ones(5, dtype=bool),
		hit_indices=np.arange(5), detector_shape_hw=(1, 5), step_mm=0.25,
	)
	progress = []
	XRayTransportModel([sampled, siddon]).integrate(**kwargs, progress_callback=progress.append)
	assert len(progress) > 3
	assert all(left <= right for left, right in zip(progress, progress[1:]))
	assert progress[-1] == 1.0
	assert progress.count(1.0) == 1 and all(value < 1.0 for value in progress[:-1])
	empty_progress = []
	empty_kwargs = dict(kwargs, hit_mask=np.zeros(5, dtype=bool), hit_indices=np.asarray([], dtype=np.int64))
	XRayTransportModel([]).integrate(**empty_kwargs, progress_callback=empty_progress.append)
	assert empty_progress == [1.0]

	class _GenericSource:
		def bounds_world(self):
			return np.asarray([-1, -1, 0]), np.asarray([1, 1, 2])
		def sample_attenuation_world(self, points_world, physics_model):
			return np.ones(len(points_world), dtype=np.float32)
		def uses_direct_integral(self):
			return False
		def resolve_physics_model(self, physics_model):
			return physics_model

	progress.clear()
	XRayTransportModel([_GenericSource(), sampled]).integrate(**kwargs, progress_callback=progress.append)
	assert len(progress) > 3
	assert all(left <= right for left, right in zip(progress, progress[1:]))
	assert progress[-1] == 1.0
	assert progress.count(1.0) == 1 and all(value < 1.0 for value in progress[:-1])


@pytest.mark.parametrize("explicit_clip", [False, True])
def test_generic_positive_intervals_get_one_segment_and_inactive_zero_span_is_ignored(explicit_clip):
	"""Generic midpoint transport handles short positive spans without casting inactive rays."""
	start = 1.0
	middle = np.nextafter(start, np.inf)
	end = np.nextafter(middle, np.inf)
	class Generic:
		interval = (start, end)
		def bounds_world(self):
			return np.asarray([-1.0, -1.0, self.interval[0]]), np.asarray([1.0, 1.0, self.interval[1]])
		def clip_ray_intervals(self, origins, directions, starts, ends):
			lo, hi = self.bounds_world()
			clipped_start = np.maximum(starts, (lo[2] - origins[:, 2]) / directions[:, 2])
			clipped_end = np.minimum(ends, (hi[2] - origins[:, 2]) / directions[:, 2])
			return clipped_start, clipped_end, clipped_end >= clipped_start
		def sample_attenuation_world(self, points, physics_model):
			self.points.extend(np.asarray(points)[:, 2].tolist())
			return np.ones(len(points), dtype=np.float32)
		def uses_direct_integral(self): return False
		def resolve_physics_model(self, model): return model
	source = Generic()
	source.points = []
	if not explicit_clip:
		del Generic.clip_ray_intervals
	transport = XRayTransportModel([source])
	common = dict(
		geometry=None, physics_model=XRayPhysicsModel(mu_air=0.0, mu_water=1.0, hounsfield_air=-1000.0),
		reference_transform=np.eye(4), ray_origins=np.asarray([[0.0, 0.0, 0.0]], dtype=np.float32),
		ray_directions=np.asarray([[0.0, 0.0, 1.0]], dtype=np.float32),
		hit_mask=np.asarray([True]), hit_indices=np.asarray([0]), detector_shape_hw=(1, 1), step_mm=1e9,
	)
	# Ordinary partial spans retain their final short segment and midpoint.
	source.interval = (0.2, 1.2)
	ordinary = dict(common, step_mm=0.6)
	partial = transport.integrate(**ordinary, t_starts=np.asarray([0.0]), t_ends=np.asarray([2.0]))
	assert partial.total_primary_integral[0] == pytest.approx(1.0)
	assert np.allclose(source.points, [0.5, 1.0], rtol=0.0, atol=1e-14)
	# Zero length is inactive; the representable short span has one midpoint.
	source.interval = (start, start)
	zero = transport.integrate(**common, t_starts=np.asarray([start]), t_ends=np.asarray([start]))
	assert zero.total_primary_integral[0] == 0.0
	source.interval = (start, end)
	partial = transport.integrate(**common, t_starts=np.asarray([start]), t_ends=np.asarray([end]))
	expected_short_integral = np.float32(end - start)
	assert expected_short_integral > np.float32(0.0)
	assert partial.total_primary_integral[0] == expected_short_integral
	assert partial.total_primary_integral[0] > zero.total_primary_integral[0]
	assert source.points[-1] == middle
	invalid_inactive = dict(
		common,
		ray_origins=np.zeros((2, 3), dtype=np.float32),
		ray_directions=np.tile(np.asarray([[0.0, 0.0, 1.0]], dtype=np.float32), (2, 1)),
		hit_mask=np.ones(2, dtype=bool), hit_indices=np.arange(2), detector_shape_hw=(1, 2),
	)
	result = transport.integrate(
		**invalid_inactive, t_starts=np.asarray([np.nan, start]),
		t_ends=np.asarray([np.inf, end]),
	)
	assert result.total_primary_integral[0] == 0.0
	assert result.total_primary_integral[1] == pytest.approx(end - start)


def test_v11_ray_origin_inside_volume_integrates_only_forward_chord():
	source = _source(np.zeros((1, 1, 4), dtype=np.float32), interpolation="nearest")
	result = XRayTransportModel([source]).integrate(
		geometry=None, physics_model=XRayPhysicsModel(mu_air=0.0, mu_water=0.5, hounsfield_air=-1000.0),
		reference_transform=np.eye(4), ray_origins=np.asarray([[1.25, 0.0, 0.0]], dtype=np.float32),
		ray_directions=np.asarray([[1.0, 0.0, 0.0]], dtype=np.float32),
		t_starts=np.asarray([0.0]), t_ends=np.asarray([10.0]), hit_mask=np.asarray([True]),
		hit_indices=np.asarray([0]), detector_shape_hw=(1, 1), step_mm=0.8,
	)
	assert result.total_primary_integral[0] == pytest.approx(0.5 * 2.25, abs=2e-6)


@pytest.mark.parametrize("backend", ["sampling", "siddon"])
def test_repeated_volumetric_adapter_keeps_occurrences_in_both_transport_paths(backend):
	"""One volume adapter used twice contributes and reports twice in input order."""
	values = np.full((1, 1, 3), 1000.0, dtype=np.float32)
	source = _source(values, origin=(0, 0, 0), interpolation="nearest", backend=backend)
	source.volumetric.label = "repeated-volume"
	config = XRayProjectionConfig(
		_parallel_geometry(step_mm=0.5),
		XRayPhysicsModel(mu_air=0.0, mu_water=0.5, hounsfield_air=-1000.0),
	)
	individual = XRayProjector([source]).project_capture(config, return_stats=True)
	repeated = XRayProjector([source, source]).project_capture(config, return_stats=True)
	assert [entry.source_index for entry in repeated.source_projections] == [0, 1]
	assert [entry["source_type"] for entry in repeated.stats.per_source_stats] == [
		"VolumetricXRaySource", "VolumetricXRaySource",
	]
	for index in (0, 1):
		assert np.array_equal(repeated.source_projections[index].line_integral_image,
			individual.source_projections[0].line_integral_image)
	assert np.array_equal(repeated.line_integral_image,
		repeated.source_projections[0].line_integral_image + repeated.source_projections[1].line_integral_image)
	assert [entry["source_index"] for entry in repeated.stats.per_source_stats] == [0, 1]


def test_distinct_adapters_sharing_volume_keep_independent_transform_and_attenuation():
	"""Adapter occurrences retain local transforms and attenuation over shared data."""
	values = np.full((1, 1, 2), 1000.0, dtype=np.float32)
	first = _source(values, origin=(0, 0, 0), interpolation="nearest", backend="sampling")
	first.volumetric.label = "shared anatomy"
	translated = np.eye(4, dtype=np.float32)
	translated[2, 3] = 4.0
	second = VolumetricXRaySource(
		first.volumetric, global_transform=translated, interpolation="nearest",
		attenuation_multiplier=2.0, volume_backend="sampling",
	)
	config = XRayProjectionConfig(
		_parallel_geometry(step_mm=0.25),
		XRayPhysicsModel(mu_air=0.0, mu_water=0.5, hounsfield_air=-1000.0),
	)
	first_alone = XRayProjector([first]).project_capture(config)
	combined = XRayProjector([first, second]).project_capture(config, return_stats=True)
	assert first.volumetric is second.volumetric
	assert first.global_transform[2, 3] == 0.0 and second.global_transform[2, 3] == 4.0
	assert first.attenuation_multiplier == 1.0 and second.attenuation_multiplier == 2.0
	assert np.array_equal(combined.source_projections[0].line_integral_image,
		first_alone.source_projections[0].line_integral_image)
	assert combined.source_projections[1].line_integral_image[0, 0] == pytest.approx(
		2.0 * combined.source_projections[0].line_integral_image[0, 0], abs=1e-6,
	)
	assert [entry["label"] for entry in combined.stats.per_source_stats] == ["shared anatomy", "shared anatomy"]
	assert np.array_equal(combined.line_integral_image,
		combined.source_projections[0].line_integral_image + combined.source_projections[1].line_integral_image)


def test_v12_volumetric_sampling_is_source_local_and_primary_integrals_are_additive():
	values = np.asarray([[[0.0, 3000.0, -500.0, 7000.0]]], dtype=np.float32)
	original = _source(values, interpolation="linear", backend="sampling")
	front = _source(values, origin=(-10.0, 0, 0), interpolation="linear", backend="sampling")
	back = _source(values, origin=(10.0, 0, 0), interpolation="linear", backend="sampling")
	origins = np.asarray([[-20.0, 0, 0], [-19.9, 0, 0]], dtype=np.float32)
	directions = np.tile(np.asarray([[1.0, 0, 0]], dtype=np.float32), (2, 1))
	starts = np.full(2, 18.0, dtype=np.float64)
	ends = np.full(2, 40.0, dtype=np.float64)
	kwargs = dict(
		geometry=None, physics_model=XRayPhysicsModel(mu_air=0.0, mu_water=1.0, hounsfield_air=1000.0),
		reference_transform=np.eye(4), ray_origins=origins, ray_directions=directions,
		t_starts=starts, t_ends=ends, hit_mask=np.ones(2, dtype=bool), hit_indices=np.arange(2),
		detector_shape_hw=(1, 2), step_mm=0.37,
	)
	standalone = XRayTransportModel([original]).integrate(**kwargs)
	combined = XRayTransportModel([front, original, back]).integrate(
		**{**kwargs, "t_starts": np.full(2, 9.5, dtype=np.float64)},
	)
	assert np.array_equal(standalone.per_source_primary_integrals[0], combined.per_source_primary_integrals[1])
	expected_sum = (combined.per_source_primary_integrals[0] + combined.per_source_primary_integrals[1]
		+ combined.per_source_primary_integrals[2])
	assert np.array_equal(combined.total_primary_integral, expected_sum)


def test_v11_planar_window_clips_partial_cells_in_sampling_volume_projection():
	values = np.full((4, 1, 1), 1000.0, dtype=np.float32)
	source = _source(values, origin=(0, 0, 96.0), basis=np.diag([1.0, 1.0, 2.0]),
		backend="sampling", interpolation="linear")
	geometry = XRayProjectionGeometry(
		detector_origin_ref=[0, 0, 105], detector_u_ref=[1, 0, 0], detector_v_ref=[0, 1, 0],
		detector_shape_hw=[1, 1], ray_direction_ref=[0, 0, -1], step_mm=0.7,
		depth_window_mode="planar", depth_window_mm=[0.0, 2.2],
		depth_window_origin_ref=[0, 0, 98.4], depth_window_axis_ref=[0, 0, 1],
	)
	capture = XRayScene.from_sample_sources([source]).project_capture(XRayProjectionConfig(
		geometry, XRayPhysicsModel(mu_air=0.0, mu_water=1.0, hounsfield_air=1000.0),
	))
	# The [98.4, 100.6] slab clips both neighboring cells; constant mu isolates
	# physical interval length and the partial final midpoint segment.
	assert capture.source_projections[0].line_integral_image[0, 0] == pytest.approx(2.2 * 2.0, abs=2e-5)
