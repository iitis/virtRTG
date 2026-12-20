"""Check native volumetric storage against the legacy float32 adapter path."""

from __future__ import annotations

import numpy as np
import pytest
from scipy.ndimage import map_coordinates

from dpVision import Volumetric
from plugins.virtRTG.xray.xrayProjection import (
	XRayPhysicsModel,
	XRayProjectionGeometry,
	XRayProjector,
	XRayScalarPreprocessor,
)
from plugins.virtRTG.xray.xraySource import VolumetricXRaySource, XRayMaterialResponseConfig


def _volume(values):
	volume = Volumetric()
	volume.m_volume = values
	volume.shape = values.shape
	volume.metadata = volume._build_metadata_for_grid(
		np.zeros(3), np.eye(3), np.ones(3), values.shape,
	)
	return volume


def _centered_support_sample(values, points_xyz, order, fill_value):
	"""Independent native-storage reference for centered support and edge extension."""
	points = np.asarray(points_xyz, dtype=np.float64)
	shape_xyz = np.asarray(values.shape[::-1], dtype=np.float64)
	inside = np.all((points >= -0.5) & (points < shape_xyz - 0.5), axis=1)
	result = np.full(len(points), fill_value, dtype=np.float32)
	coords_xyz = np.clip(points[inside], 0.0, shape_xyz - 1.0)
	if order == 0:
		idx = np.floor(coords_xyz + 0.5).astype(np.intp)
		result[inside] = values[idx[:, 2], idx[:, 1], idx[:, 0]].astype(np.float32)
	else:
		coords = coords_xyz.T[[2, 1, 0]]
		result[inside] = map_coordinates(
			values.astype(np.float32), coords, order=order,
			mode="constant" if order == 3 else "nearest",
			output=np.float32, prefilter=True,
		)
	return result


@pytest.mark.parametrize("dtype", [np.int16, np.uint16, np.float32, np.float64, np.int32])
@pytest.mark.parametrize("interpolation,order", [("nearest", 0), ("linear", 1), ("cubic", 3)])
def test_native_sampling_matches_centered_support_float32_conversion(dtype, interpolation, order):
	rng = np.random.default_rng(20261207)
	if dtype is np.int16:
		values = rng.integers(-32768, 32768, (9, 10, 11), dtype=np.int16)
	elif dtype is np.uint16:
		values = rng.integers(0, 65536, (9, 10, 11), dtype=np.uint16)
	elif np.issubdtype(dtype, np.integer):
		values = rng.integers(-100000, 100000, (9, 10, 11), dtype=dtype)
	else:
		values = (rng.standard_normal((9, 10, 11)) * 10000).astype(dtype)
	points = np.array([
		[0.0, 0.0, 0.0], [10.0, 9.0, 8.0], [0.125, 4.375, 7.875],
		[10.25, 4.5, 6.75], [-0.01, 2.5, 3.5], [10.01, 4.0, 3.0],
	], dtype=np.float32)
	fill = -1000.25
	source = VolumetricXRaySource(_volume(values), interpolation=interpolation, fill_value=fill)
	actual = source.sample_scalar_world(points)
	expected = _centered_support_sample(values, points, order, fill)
	assert np.array_equal(actual, expected, equal_nan=True)
	expected_dtype = np.dtype(dtype) if dtype in (np.int16, np.uint16, np.float32) else np.dtype(np.float32)
	assert source._volume.dtype == expected_dtype


@pytest.mark.parametrize("dtype", [np.int16, np.uint16, np.float32])
def test_native_storage_is_shared_read_only_and_adapters_keep_independent_settings(dtype):
	values = np.arange(6 * 7 * 8, dtype=np.int32).reshape((6, 7, 8)).astype(dtype)
	values.flags.writeable = False
	volume = _volume(values)
	first = VolumetricXRaySource(volume, interpolation="nearest", fill_value=-17.5)
	second = VolumetricXRaySource(volume, interpolation="cubic", fill_value=12.25)
	assert np.shares_memory(first._volume, values)
	assert np.shares_memory(second._volume, values)
	assert first._volume is values
	assert second._volume is values
	assert first.interpolation == "nearest"
	assert second.interpolation == "cubic"
	assert first.fill_value == -17.5
	assert second.fill_value == 12.25
	assert not values.flags.writeable


def test_noncontiguous_storage_is_sampled_and_siddon_indexed_without_flattening_copy():
	base = np.arange(10 * 12 * 14, dtype=np.int16).reshape((10, 12, 14))
	values = base[::2, 1::2, ::2]
	assert not values.flags.c_contiguous
	volume = _volume(values)
	sampling = VolumetricXRaySource(volume, interpolation="linear")
	siddon = VolumetricXRaySource(volume, interpolation="linear", volume_backend="siddon")
	assert np.shares_memory(sampling._volume, values)
	assert np.shares_memory(siddon._volume, values)
	points = np.array([[0.5, 1.0, 1.5], [6.0, 5.0, 4.0]], dtype=np.float32)
	assert np.array_equal(
		sampling.sample_scalar_world(points),
		_centered_support_sample(values, points, 1, float(values.min())),
	)


def test_memmap_storage_lifetime_and_source_replacement_snapshot(tmp_path):
	path = tmp_path / "volume.dat"
	values = np.memmap(path, dtype=np.int16, mode="w+", shape=(5, 6, 7))
	values[:] = np.arange(values.size, dtype=np.int16).reshape(values.shape)
	values.flush()
	volume = _volume(values)
	source = VolumetricXRaySource(volume)
	assert np.shares_memory(source._volume, values)
	point = np.array([[2.0, 3.0, 4.0]], dtype=np.float32)
	before = source.sample_scalar_world(point).copy()
	values[4, 3, 2] += 13
	assert source.sample_scalar_world(point)[0] == before[0] + 13
	old_storage = source._volume
	volume.m_volume = np.zeros_like(values)
	assert source._volume is old_storage
	assert source.sample_scalar_world(point)[0] == before[0] + 13


def test_native_source_mutations_are_live_and_do_not_change_source_writeability():
	values = np.arange(5 * 6 * 7, dtype=np.int16).reshape((5, 6, 7))
	original = values.copy()
	volume = _volume(values)
	source = VolumetricXRaySource(volume, interpolation="nearest")
	point = np.array([[2.0, 3.0, 4.0]], dtype=np.float32)
	before = source.sample_scalar_world(point)[0]
	values[4, 3, 2] = -1234
	assert source.sample_scalar_world(point)[0] == -1234.0
	assert np.array_equal(values, np.where(original == before, -1234, original))
	assert values.flags.writeable


def _projection(source):
	geometry = XRayProjectionGeometry(
		detector_origin_ref=[0.5, 0.5, -1.0],
		detector_u_ref=[1.0, 0.0, 0.0],
		detector_v_ref=[0.0, 1.0, 0.0],
		detector_shape_hw=[2, 2],
		ray_direction_ref=[0.0, 0.0, 1.0],
	)
	return XRayProjector([source]).project(geometry, XRayPhysicsModel(output_mode="integral"))


def test_source_modifications_between_projections_are_visible_to_existing_and_new_adapters():
	values = np.full((4, 4, 4), 100, dtype=np.int16)
	volume = _volume(values)
	source = VolumetricXRaySource(volume, volume_backend="siddon")
	projector = XRayProjector([source])
	geometry = XRayProjectionGeometry(
		detector_origin_ref=[0.5, 0.5, -1.0],
		detector_u_ref=[1.0, 0.0, 0.0],
		detector_v_ref=[0.0, 1.0, 0.0],
		detector_shape_hw=[2, 2],
		ray_direction_ref=[0.0, 0.0, 1.0],
	)
	physics = XRayPhysicsModel(output_mode="integral")
	first = projector.project(geometry, physics).line_integral_image.copy()
	values[:] = 200
	second = projector.project(geometry, physics).line_integral_image.copy()
	assert not np.array_equal(first, second)
	volume.m_volume = np.full((4, 4, 4), 300, dtype=np.int16)
	new_source = VolumetricXRaySource(volume, volume_backend="siddon")
	new_result = _projection(new_source).line_integral_image
	retained_result = projector.project(geometry, physics).line_integral_image
	assert not np.array_equal(new_result, retained_result)
	assert np.array_equal(retained_result, second)


def test_active_percentile_statistics_keep_float32_semantics_for_native_int16():
	values = np.array([[[-32768, -1], [1, 32767]]], dtype=np.int16)
	preprocessor = XRayScalarPreprocessor(
		mode="percentile_rescale", input_low_percentile=25.0,
		input_high_percentile=75.0,
	)
	source = VolumetricXRaySource(_volume(values), scalar_preprocessor=preprocessor)
	assert source._scalar_stats == preprocessor.estimate_volume_stats(values.astype(np.float32))
	assert source._volume.dtype == np.int16


@pytest.mark.parametrize("backend", ["sampling", "siddon"])
def test_active_statistics_and_mutable_parameters_refresh_between_projections(backend):
	values = np.arange(4 * 4 * 4, dtype=np.int16).reshape((4, 4, 4))
	volume = _volume(values)
	preprocessor = XRayScalarPreprocessor(
		mode="percentile_rescale", input_low_percentile=0.0,
		input_high_percentile=100.0,
	)
	source = VolumetricXRaySource(volume, scalar_preprocessor=preprocessor, volume_backend=backend)
	geometry = XRayProjectionGeometry(
		detector_origin_ref=[0.5, 0.5, -1.0],
		detector_u_ref=[1.0, 0.0, 0.0],
		detector_v_ref=[0.0, 1.0, 0.0],
		detector_shape_hw=[2, 2],
		ray_direction_ref=[0.0, 0.0, 1.0],
	)
	physics = XRayPhysicsModel(output_mode="integral")
	projector = XRayProjector([source])
	first = projector.project(geometry, physics).line_integral_image.copy()
	first_stats = source._scalar_stats.copy()
	values += 100
	updated_source = VolumetricXRaySource(
		volume, scalar_preprocessor=preprocessor, volume_backend=backend,
	)
	assert updated_source._scalar_stats["input_low"] == first_stats["input_low"] + 100.0
	assert updated_source._scalar_stats["input_high"] == first_stats["input_high"] + 100.0
	updated_projector = XRayProjector([updated_source])
	second = updated_projector.project(geometry, physics).line_integral_image.copy()
	assert np.array_equal(first, second)
	updated_source.scalar_scale = 1.5
	third = updated_projector.project(geometry, physics).line_integral_image
	assert not np.array_equal(second, third)


def test_siddon_direct_multidimensional_reads_match_contiguous_copy_for_noncontiguous_data():
	base = (np.arange(12 * 13 * 14, dtype=np.int16) - 1000).reshape((12, 13, 14))
	values = base[::2, ::2, ::2]
	physics = XRayPhysicsModel(output_mode="integral")
	source = VolumetricXRaySource(_volume(values), volume_backend="siddon")
	contiguous = VolumetricXRaySource(_volume(np.ascontiguousarray(values)), volume_backend="siddon")
	origins = np.array([[2.0, 2.0, -2.0], [3.0, 3.0, -1.0]], dtype=np.float32)
	directions = np.tile(np.array([[0.0, 0.0, 1.0]], dtype=np.float32), (2, 1))
	starts = np.array([2.0, 1.0], dtype=np.float32)
	ends = np.array([8.0, 7.0], dtype=np.float32)
	args = (origins, directions, starts, ends, physics, 1.0)
	actual = source.ray_integral_world(*args)[0]
	expected = contiguous.ray_integral_world(*args)[0]
	assert np.array_equal(actual, expected)
	assert np.isfinite(actual).all()


@pytest.mark.parametrize("dtype", [np.int16, np.uint16, np.float32, np.float64])
@pytest.mark.parametrize("backend,interpolation", [("sampling", "nearest"), ("sampling", "linear"), ("sampling", "cubic"), ("siddon", "linear")])
@pytest.mark.parametrize("active_preprocessing", [False, True])
def test_native_projection_matches_legacy_line_integrals_and_detector(dtype, backend, interpolation, active_preprocessing):
	values = np.linspace(-1000.0, 2000.0, 5 * 6 * 7).reshape((5, 6, 7)).astype(dtype)
	if dtype is np.uint16:
		values = np.linspace(0.0, 6000.0, 5 * 6 * 7).reshape((5, 6, 7)).astype(dtype)
	material = XRayMaterialResponseConfig(
		enabled=True, mode="bone_threshold", bone_threshold_hu=450.0,
		bone_threshold_softness=35.0, window_center=500.0, window_width=1200.0,
		window_mode="sigmoid", window_softness=50.0,
	)
	def build(preprocessor):
		return VolumetricXRaySource(
			_volume(values), interpolation=interpolation,
			scalar_preprocessor=preprocessor, volume_backend=backend,
			material_response_config=material,
		)
	mode = "percentile_rescale" if active_preprocessing else "none"
	native = build(XRayScalarPreprocessor(
		mode=mode, input_low_percentile=5.0, input_high_percentile=95.0,
	))
	legacy = build(XRayScalarPreprocessor(
		mode=mode, input_low_percentile=5.0, input_high_percentile=95.0,
	))
	legacy._volume = values.astype(np.float32)
	geometry = XRayProjectionGeometry(
		detector_origin_ref=[0.5, 0.5, -1.0],
		detector_u_ref=[1.0, 0.0, 0.0], detector_v_ref=[0.0, 1.0, 0.0],
		detector_shape_hw=[3, 3], ray_direction_ref=[0.0, 0.0, 1.0], step_mm=0.5,
	)
	physics = XRayPhysicsModel(output_mode="intensity")
	actual = XRayProjector([native]).project(geometry, physics)
	expected = XRayProjector([legacy]).project(geometry, physics)
	assert np.array_equal(actual.line_integral_image, expected.line_integral_image, equal_nan=True)
	assert np.array_equal(actual.detector_image, expected.detector_image, equal_nan=True)


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
@pytest.mark.parametrize("interpolation,order", [("nearest", 0), ("linear", 1), ("cubic", 3)])
def test_nonfinite_sampling_matches_legacy_conversion(dtype, interpolation, order):
	values = np.arange(7 * 8 * 9, dtype=np.float64).reshape((7, 8, 9)).astype(dtype)
	values[2, 2, 2] = np.nan
	values[3, 3, 3] = np.inf
	values[4, 4, 4] = -np.inf
	points = np.array([
		[2.0, 2.0, 2.0], [3.0, 3.0, 3.0], [4.0, 4.0, 4.0],
		[1.25, 2.5, 3.75],
	], dtype=np.float32)
	source = VolumetricXRaySource(_volume(values), interpolation=interpolation)
	actual = source.sample_scalar_world(points)
	expected = _centered_support_sample(values, points, order, -1000.0)
	assert np.array_equal(actual, expected, equal_nan=True)
