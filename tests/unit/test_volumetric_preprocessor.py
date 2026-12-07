# -*- coding: utf-8 -*-
"""Regress scalar preprocessing statistics and volumetric source lifetime."""

from __future__ import annotations

import hashlib

import numpy as np
import pytest

from dpVision import Volumetric
from plugins.virtRTG.virtualXRay import VirtualXRay
from plugins.virtRTG.xray.xrayProjection import (
	XRayPhysicsModel,
	XRayProjectionConfig,
	XRayProjectionGeometry,
	XRayScalarPreprocessor,
	XRayScene,
)
from plugins.virtRTG.xray.xraySource import VolumetricXRaySource


def _make_volume(values):
	"""Build a small volume with explicit identity-grid geometry."""
	volume = Volumetric()
	volume.m_volume = np.asarray(values, dtype=np.float32)
	volume.shape = volume.m_volume.shape
	volume.metadata = volume._build_metadata_for_grid(
		np.zeros(3), np.eye(3), np.ones(3), volume.shape,
	)
	return volume


def _virtual_xray_with_volume(values, mode="none"):
	"""Build the normal scene source path around one synthetic volumetric child."""
	virtual_xray = VirtualXRay()
	virtual_xray.source_preprocess_mode = mode
	volume = _make_volume(values)
	virtual_xray.addChild(volume)
	return virtual_xray, volume


def test_missing_and_inactive_preprocessors_skip_statistics_estimation(monkeypatch):
	"""Avoid estimator calls without a preprocessor and through inactive scene construction."""
	values = np.arange(8, dtype=np.float32).reshape((2, 2, 2))
	volume = _make_volume(values)
	calls = []
	original = XRayScalarPreprocessor.estimate_volume_stats

	def counted(preprocessor, source_volume):
		calls.append(source_volume)
		return original(preprocessor, source_volume)

	monkeypatch.setattr(XRayScalarPreprocessor, "estimate_volume_stats", counted)
	without_preprocessor = VolumetricXRaySource(volume, scalar_preprocessor=None)
	virtual_xray, _ = _virtual_xray_with_volume(values, mode="none")
	inactive_sources = virtual_xray.scene_sources()
	virtual_xray.scene_sources()

	assert calls == []
	assert without_preprocessor._scalar_stats is None
	assert len(inactive_sources) == 1
	assert inactive_sources[0]._scalar_stats is None

	virtual_xray.source_preprocess_mode = "percentile_rescale"
	active_sources = virtual_xray.scene_sources()
	assert len(calls) == 1
	assert active_sources[0]._scalar_stats is not None

	virtual_xray.source_preprocess_mode = "none"
	inactive_sources = virtual_xray.scene_sources()
	assert len(calls) == 1
	assert inactive_sources[0]._scalar_stats is None


def test_production_scene_construction_preserves_active_percentile_values(monkeypatch):
	"""Estimate active percentiles once per source and map sampled endpoints exactly."""
	values = np.arange(8, dtype=np.float32).reshape((2, 2, 2))
	virtual_xray, _ = _virtual_xray_with_volume(values, mode="percentile_rescale")
	virtual_xray.source_preprocess_low_percentile = 0.0
	virtual_xray.source_preprocess_high_percentile = 100.0
	calls = []
	original = XRayScalarPreprocessor.estimate_volume_stats

	def counted(preprocessor, source_volume):
		calls.append(source_volume.copy())
		return original(preprocessor, source_volume)

	monkeypatch.setattr(XRayScalarPreprocessor, "estimate_volume_stats", counted)
	source = virtual_xray.scene_sources()[0]
	points = np.array([[0.0, 0.0, 0.0], [1.0, 1.0, 1.0]], dtype=np.float32)
	sampled = source.sample_scalar_world(points)

	assert len(calls) == 1
	assert source._scalar_stats == {"input_low": 0.0, "input_high": 7.0}
	assert np.array_equal(sampled, np.array([-1000.0, 2500.0], dtype=np.float32))
	assert len(virtual_xray.scene_sources()) == 1
	assert len(calls) == 2


def test_preprocessor_mode_and_percentile_changes_refresh_existing_source_stats(monkeypatch):
	"""Handle activation and mutable percentile configuration on a retained adapter."""
	volume = _make_volume(np.arange(8, dtype=np.float32).reshape((2, 2, 2)))
	preprocessor = XRayScalarPreprocessor(mode="none", input_low_percentile=0.0, input_high_percentile=100.0)
	calls = []
	original = XRayScalarPreprocessor.estimate_volume_stats

	def counted(processor, source_volume):
		calls.append((processor.mode, processor.input_high_percentile))
		return original(processor, source_volume)

	monkeypatch.setattr(XRayScalarPreprocessor, "estimate_volume_stats", counted)
	source = VolumetricXRaySource(volume, scalar_preprocessor=preprocessor)
	point = np.array([[1.0, 1.0, 1.0]], dtype=np.float32)
	assert source.sample_scalar_world(point)[0] == 7.0
	assert calls == []

	preprocessor.mode = "percentile_rescale"
	assert source.sample_scalar_world(point)[0] == 2500.0
	assert calls == [("percentile_rescale", 100.0)]
	preprocessor.input_high_percentile = 50.0
	assert source.sample_scalar_world(point)[0] == 2500.0
	assert calls == [("percentile_rescale", 100.0), ("percentile_rescale", 50.0)]
	assert source._scalar_stats["input_high"] == 3.5

	preprocessor.mode = "none"
	assert source.sample_scalar_world(point)[0] == 7.0
	assert source._scalar_stats is None
	preprocessor.mode = "percentile_rescale"
	source.sample_scalar_world(point)
	assert len(calls) == 3
	assert source._scalar_stats["input_high"] == 3.5

	replacement = XRayScalarPreprocessor(
		mode="percentile_rescale", input_low_percentile=0.0,
		input_high_percentile=25.0,
	)
	source.scalar_preprocessor = replacement
	assert source.sample_scalar_world(point)[0] == 2500.0
	assert len(calls) == 4
	assert source._scalar_stats["input_high"] == 1.75


def test_siddon_refreshes_statistics_once_per_projection_and_tracks_configuration(monkeypatch):
	"""Refresh mutable preprocessor statistics once before Siddon processes ray chunks."""
	values = np.arange(64, dtype=np.float32).reshape((4, 4, 4))
	volume = _make_volume(values)
	preprocessor = XRayScalarPreprocessor(
		mode="none", input_low_percentile=0.0, input_high_percentile=100.0,
	)
	source = VolumetricXRaySource(
		volume, scalar_preprocessor=preprocessor, volume_backend="siddon",
	)
	physics = XRayPhysicsModel(output_mode="integral")
	count = []
	original = XRayScalarPreprocessor.estimate_volume_stats

	def counted(processor, source_volume):
		count.append((processor, processor.mode, processor.input_high_percentile))
		return original(processor, source_volume)

	monkeypatch.setattr(XRayScalarPreprocessor, "estimate_volume_stats", counted)
	origins = np.tile(np.array([[1.5, 1.5, -1.0]], dtype=np.float32), (2200, 1))
	directions = np.tile(np.array([[0.0, 0.0, 1.0]], dtype=np.float32), (2200, 1))
	t_starts = np.ones(2200, dtype=np.float32)
	t_ends = np.full(2200, 5.0, dtype=np.float32)

	def expose_and_compare(expected_count):
		before = len(count)
		result = source.ray_integral_world(
			origins, directions, t_starts, t_ends, physics, step_mm=1.0,
		)[0]
		assert len(count) - before == expected_count
		fresh = VolumetricXRaySource(
			volume, scalar_preprocessor=XRayScalarPreprocessor(
				mode=preprocessor.mode,
				input_low_percentile=preprocessor.input_low_percentile,
				input_high_percentile=preprocessor.input_high_percentile,
				output_low_value=preprocessor.output_low_value,
				output_high_value=preprocessor.output_high_value,
			), volume_backend="siddon",
		)
		fresh_result = fresh.ray_integral_world(
			origins[:1], directions[:1], t_starts[:1], t_ends[:1], physics, step_mm=1.0,
		)[0]
		assert np.array_equal(result, np.full_like(result, fresh_result[0]))

	# Inactive initialization and projection do not scan the volume.
	assert count == []
	expose_and_compare(0)
	assert source._scalar_stats is None

	preprocessor.mode = "percentile_rescale"
	expose_and_compare(1)
	assert source._scalar_stats == {"input_low": 0.0, "input_high": 63.0}

	preprocessor.input_high_percentile = 50.0
	expose_and_compare(1)
	assert source._scalar_stats["input_high"] == 31.5
	preprocessor.input_low_percentile = 25.0
	expose_and_compare(1)
	assert source._scalar_stats == {"input_low": 15.75, "input_high": 31.5}

	preprocessor.mode = "none"
	expose_and_compare(0)
	assert source._scalar_stats is None

	preprocessor.mode = "percentile_rescale"
	expose_and_compare(1)
	assert source._scalar_stats == {"input_low": 15.75, "input_high": 31.5}

	replacement = XRayScalarPreprocessor(
		mode="percentile_rescale", input_low_percentile=0.0,
		input_high_percentile=25.0, output_low_value=-500.0, output_high_value=1500.0,
	)
	preprocessor = replacement
	source.scalar_preprocessor = replacement
	expose_and_compare(1)
	assert source._scalar_stats == {"input_low": 0.0, "input_high": 15.75}


@pytest.mark.parametrize("backend", ["sampling", "siddon"])
def test_production_projection_matches_fresh_adapter_after_preprocessor_change(backend):
	"""Keep raw outputs identical after retained preprocessing changes on each backend."""
	values = np.arange(64, dtype=np.float32).reshape((4, 4, 4))
	virtual_xray, volume = _virtual_xray_with_volume(values, mode="none")
	volume.xray_volume_backend = backend
	geometry = XRayProjectionGeometry(
		detector_origin_ref=[0.5, 0.5, -1.0],
		detector_u_ref=[1.0, 0.0, 0.0],
		detector_v_ref=[0.0, 1.0, 0.0],
		detector_shape_hw=[2, 2],
		ray_direction_ref=[0.0, 0.0, 1.0],
		step_mm=0.5,
	)
	config = XRayProjectionConfig(geometry, XRayPhysicsModel(output_mode="integral"))
	retained = virtual_xray.scene_sources()[0]
	retained.scalar_preprocessor.mode = "percentile_rescale"
	retained.scalar_preprocessor.input_low_percentile = 0.0
	retained.scalar_preprocessor.input_high_percentile = 50.0

	# A projection goes through the normal source/projection path; the fresh
	# adapter uses the same scene object and current preprocessing configuration.
	retained_scene = XRayScene.from_sample_sources([retained])
	retained_capture = retained_scene.project_capture(config)
	fresh_preprocessor = XRayScalarPreprocessor(
		mode="percentile_rescale", input_low_percentile=0.0,
		input_high_percentile=50.0,
	)
	fresh = VolumetricXRaySource(
		volume, scalar_preprocessor=fresh_preprocessor, volume_backend=backend,
	)
	fresh_capture = XRayScene.from_sample_sources([fresh]).project_capture(config)
	assert np.array_equal(retained_capture.line_integral_image, fresh_capture.line_integral_image)
	assert np.array_equal(retained_capture.detector_image, fresh_capture.detector_image)



def test_active_percentile_statistics_preserve_existing_nan_inf_behavior():
	"""Ignore non-finite volume values for statistics and preserve scalar propagation."""
	values = np.array([[[-np.inf, np.nan], [np.inf, 3.0]]], dtype=np.float32)
	preprocessor = XRayScalarPreprocessor(
		mode="percentile_rescale", input_low_percentile=0.0,
		input_high_percentile=100.0, output_low_value=-10.0, output_high_value=10.0,
	)
	volume = _make_volume(values)
	stats = preprocessor.estimate_volume_stats(volume.m_volume)
	result = preprocessor.apply(np.array([np.nan, np.inf, -np.inf, 3.0], dtype=np.float32), stats)

	assert stats == {"input_low": 3.0, "input_high": 4.0}
	assert np.isnan(result[0])
	assert np.array_equal(result[1:], np.array([10.0, -10.0, -10.0], dtype=np.float32))
	assert preprocessor.estimate_volume_stats(np.array([np.nan, np.inf, -np.inf])) is None


def test_inactive_production_scene_matches_no_preprocessor_raw_exposures():
	"""Keep line-integral and detector outputs identical over repeated inactive exposures."""
	values = np.full((4, 4, 4), 250.0, dtype=np.float32)
	baseline_volume = _make_volume(values)
	virtual_xray, _ = _virtual_xray_with_volume(values, mode="none")
	geometry = XRayProjectionGeometry(
		detector_origin_ref=[0.5, 0.5, -1.0],
		detector_u_ref=[1.0, 0.0, 0.0],
		detector_v_ref=[0.0, 1.0, 0.0],
		detector_shape_hw=[2, 2],
		ray_direction_ref=[0.0, 0.0, 1.0],
		step_mm=0.5,
	)
	config = XRayProjectionConfig(geometry, XRayPhysicsModel(output_mode="integral"))
	baseline_scene = XRayScene.from_volumetrics([baseline_volume])
	baseline = baseline_scene.project_capture(config)
	baseline_hashes = (
		hashlib.sha256(np.ascontiguousarray(baseline.line_integral_image).tobytes()).hexdigest(),
		hashlib.sha256(np.ascontiguousarray(baseline.detector_image).tobytes()).hexdigest(),
	)

	for _ in range(2):
		capture = virtual_xray.build_scene().project_capture(config)
		actual_hashes = (
			hashlib.sha256(np.ascontiguousarray(capture.line_integral_image).tobytes()).hexdigest(),
			hashlib.sha256(np.ascontiguousarray(capture.detector_image).tobytes()).hexdigest(),
		)
		assert actual_hashes == baseline_hashes
