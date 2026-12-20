# -*- coding: utf-8 -*-
"""Additional unit tests for projection configuration, physics and scene flow."""

from __future__ import annotations

from dataclasses import replace
import json

import numpy as np
import pytest

from dpVision import Mesh, Motion, Transform, Volumetric

from plugins.virtRTG.xray.xrayPresentation import RawPresentationModel
from plugins.virtRTG.xray.xrayProjection import (
	XRayPhysicsModel,
	XRayProjectionConfig,
	XRayProjectionGeometry,
	XRayProjectionQualityProfile,
	RectangularBeamGeometry,
	XRayProjector,
	XRayScene,
)
from plugins.virtRTG.xray.xrayDetector import XRayDetector
from plugins.virtRTG.xray.xrayComponents import FocalSpotSamples, XRayCollimator, XRayTube
from plugins.virtRTG.xray.xrayAnnotationOverlay import (
	XRayOverlayCross,
	XRayOverlayProjectionSet,
	XRayOverlayStyle,
)
from plugins.virtRTG.detectorImage import DetectorImage
from plugins.virtRTG.virtualXRay import VirtualXRay


def test_virtual_xray_mode_change_runs_property_refresh():
	"""Mode selection invalidates and refreshes the active VirtualXRay properties."""
	from plugins.virtRTG.gui.propVirtualXRay import PropVirtualXRay

	class _PanelStub:
		def __init__(self):
			self.obj = VirtualXRay()
			self.changed = []

		def obj_ref(self):
			return self.obj

		def _after_change(self, obj):
			self.changed.append(obj)

	panel = _PanelStub()
	PropVirtualXRay.on_mode_changed(panel, "parallel")
	assert panel.obj.projection_mode == "parallel"
	assert panel.changed == [panel.obj]


def _translated_transform(tx=0.0, ty=0.0, tz=0.0):
	"""Build one simple translation transform for scene-assembly tests."""
	transform = Transform()
	transform.setTranslation(tx, ty, tz)
	return transform


class _ConstantBoxSource:
	"""Return one constant attenuation inside one axis-aligned scene box."""

	def __init__(self, attenuation_value=0.5):
		"""Store one constant attenuation coefficient."""
		self.attenuation_value = float(attenuation_value)

	def bounds_world(self):
		"""Return one simple world-space AABB crossed by every test ray."""
		return np.array([0.0, 0.0, 0.0], dtype=np.float32), np.array([1.0, 1.0, 2.0], dtype=np.float32)

	def sample_attenuation_world(self, points_world, physics_model):
		"""Return one constant attenuation for each sampled point."""
		return np.full(points_world.shape[0], self.attenuation_value, dtype=np.float32)

	def uses_direct_integral(self):
		"""Opt into slab marching instead of the direct-integral path."""
		return False

	def resolve_physics_model(self, physics_model):
		"""Keep the shared physics model unchanged for this simple helper source."""
		return physics_model


def test_ideal_detector_preserves_array_shape_dtype_and_identity():
	"""The ideal detector returns the incident array itself without a copy."""
	incident = np.arange(6, dtype=np.float64).reshape(2, 3)
	recorded = XRayDetector().record(incident)
	assert recorded is incident
	assert recorded.shape == incident.shape
	assert recorded.dtype == incident.dtype


class _RecordingDetector:
	"""Record calls to verify the projector's signal-mode boundary."""

	def __init__(self):
		self.signals = []

	def record(self, incident_signal):
		self.signals.append(incident_signal)
		return incident_signal


def test_projector_records_total_intensity_but_not_integral_diagnostics():
	"""Apply detector response only to the total intensity conversion."""
	geometry = XRayProjectionGeometry(
		detector_origin_ref=[0.0, 0.0, -1.0],
		detector_u_ref=[1.0, 0.0, 0.0],
		detector_v_ref=[0.0, 1.0, 0.0],
		detector_shape_hw=[1, 1],
		ray_direction_ref=[0.0, 0.0, 1.0],
		step_mm=1.0,
	)
	detector = _RecordingDetector()
	projector = XRayProjector([_ConstantBoxSource()], detector=detector)
	intensity_capture = projector.project(geometry, XRayPhysicsModel(output_mode="intensity"))
	assert len(detector.signals) == 1
	assert detector.signals[0] is intensity_capture.detector_image
	assert len(intensity_capture.source_projections) == 1
	assert detector.signals[0].shape == (1, 1)
	assert detector.signals[0].dtype == np.float32

	projector.project(geometry, XRayPhysicsModel(output_mode="integral"))
	assert len(detector.signals) == 1


class _ScalarDrivenBoxSource:
	"""Map one constant scalar value through the effective per-source physics model."""

	def __init__(self, scalar_value=0.0, response_mode_override=None, bone_threshold_override=None):
		"""Store one scalar test value and optional source-local response overrides."""
		self.scalar_value = float(scalar_value)
		self.response_mode_override = response_mode_override
		self.bone_threshold_override = bone_threshold_override

	def bounds_world(self):
		"""Return one simple world-space AABB crossed by every test ray."""
		return np.array([0.0, 0.0, 0.0], dtype=np.float32), np.array([1.0, 1.0, 2.0], dtype=np.float32)

	def sample_attenuation_world(self, points_world, physics_model):
		"""Return attenuation derived from one scalar and the effective physics model."""
		mu_value = float(np.asarray(
			physics_model.scalar_to_mu(np.array([self.scalar_value], dtype=np.float32)),
			dtype=np.float32,
		)[0])
		return np.full(points_world.shape[0], mu_value, dtype=np.float32)

	def uses_direct_integral(self):
		"""Opt into slab marching instead of the direct-integral path."""
		return False

	def resolve_physics_model(self, physics_model):
		"""Optionally override the shared material response for this one source."""
		if self.response_mode_override is None:
			return physics_model
		override_kwargs = {
			"material_response_mode": str(self.response_mode_override),
		}
		if self.bone_threshold_override is not None:
			override_kwargs["bone_threshold_hu"] = float(self.bone_threshold_override)
		return replace(physics_model, **override_kwargs)


def test_quality_profile_downsamples_detector_and_updates_step():
	"""Apply one draft profile to geometry and scale detector sampling consistently."""
	geometry = XRayProjectionGeometry.from_detector_pose(
		detector_center_ref=[0.0, 0.0, 0.0],
		detector_normal_ref=[0.0, 0.0, -1.0],
		detector_up_ref=[0.0, 1.0, 0.0],
		detector_shape_hw=[9, 7],
		detector_pixel_size_mm=[0.5, 0.25],
		source_position_ref=[0.0, 0.0, -100.0],
		step_mm=1.0,
	)

	quality_geometry = geometry.with_quality_profile(XRayProjectionQualityProfile.draft())

	assert quality_geometry.detector_shape_hw == [5, 4]
	assert np.allclose(quality_geometry.detector_u_ref, np.asarray(geometry.detector_u_ref, dtype=np.float32) * 2.0)
	assert np.allclose(quality_geometry.detector_v_ref, np.asarray(geometry.detector_v_ref, dtype=np.float32) * 2.0)
	assert quality_geometry.step_mm == 2.0


def test_integral_output_mode_applies_distance_gain_as_log_offset():
	"""Shift integral-mode output by the logarithm of the cone-beam distance gain."""
	model = XRayPhysicsModel(
		output_mode="integral",
		source_distance_falloff_mode="inverse_square",
		source_distance_reference_mm=1000.0,
		source_distance_power=2.0,
	)

	image = model.integral_to_image(
		line_integral=np.array([2.0], dtype=np.float32),
		source_to_detector_distance_mm=np.array([2000.0], dtype=np.float32),
		projection_mode="cone",
	)

	assert np.allclose(image, [2.0 - np.log(0.25)], atol=1e-6)


def test_source_distance_gain_uses_median_reference_when_not_configured():
	"""Infer the reference cone-beam distance from the finite-distance median."""
	model = XRayPhysicsModel(
		source_distance_falloff_mode="inverse_square",
		source_distance_reference_mm=None,
		source_distance_power=2.0,
	)

	gain = model.source_distance_gain(
		source_to_detector_distance_mm=np.array([1000.0, 2000.0, 4000.0], dtype=np.float32),
		projection_mode="cone",
	)

	assert np.allclose(gain, [4.0, 1.0, 0.25], atol=1e-6)


def test_piecewise_and_threshold_physics_models_return_non_negative_mu_values():
	"""Keep attenuation non-negative across piecewise and threshold response modes."""
	values = np.array([-1000.0, 0.0, 500.0, 1500.0], dtype=np.float32)
	bone_model = XRayPhysicsModel(material_response_mode="piecewise_bone")
	threshold_model = XRayPhysicsModel(
		material_response_mode="bone_threshold",
		bone_threshold_hu=400.0,
		bone_threshold_softness=50.0,
	)

	bone_mu = bone_model.scalar_to_mu(values)
	threshold_mu = threshold_model.scalar_to_mu(values)

	assert np.all(bone_mu >= 0.0)
	assert np.all(threshold_mu >= 0.0)
	assert bone_mu[-1] > bone_mu[1]
	assert threshold_mu[-1] > threshold_mu[1]


def test_scene_render_returns_presented_image_and_projection_stats():
	"""Render one constant source through the full scene/configuration API."""
	geometry = XRayProjectionGeometry(
		detector_origin_ref=[0.0, 0.0, -1.0],
		detector_u_ref=[1.0, 0.0, 0.0],
		detector_v_ref=[0.0, 1.0, 0.0],
		detector_shape_hw=[2, 2],
		ray_direction_ref=[0.0, 0.0, 1.0],
		step_mm=1.0,
	)
	config = XRayProjectionConfig(
		geometry=geometry,
		physics_model=XRayPhysicsModel(output_mode="integral"),
		presentation_model=RawPresentationModel(),
	)
	scene = XRayScene.from_sample_sources([_ConstantBoxSource(attenuation_value=0.5)])

	image, stats = scene.render(config=config, return_stats=True)

	assert image.shape == (2, 2)
	assert np.allclose(image, np.full((2, 2), 1.0, dtype=np.float32))
	assert stats.traced_pixels == 4
	assert stats.total_pixels == 4
	assert stats.total_sample_count == 8
	assert stats.projection_mode == "parallel"
	assert "Detector:" in stats.format_report()


def test_scene_project_capture_exposes_additive_per_source_line_integrals():
	"""Return total and per-source detector maps so object contributions can be exported separately."""
	geometry = XRayProjectionGeometry(
		detector_origin_ref=[0.0, 0.0, -1.0],
		detector_u_ref=[1.0, 0.0, 0.0],
		detector_v_ref=[0.0, 1.0, 0.0],
		detector_shape_hw=[1, 1],
		ray_direction_ref=[0.0, 0.0, 1.0],
		step_mm=1.0,
	)
	config = XRayProjectionConfig(
		geometry=geometry,
		physics_model=XRayPhysicsModel(output_mode="integral"),
	)
	scene = XRayScene.from_sample_sources([
		_ConstantBoxSource(attenuation_value=0.5),
		_ConstantBoxSource(attenuation_value=0.25),
	])

	capture = scene.project_capture(config=config, return_stats=True)

	assert capture.stats is not None
	assert capture.stats.source_count == 2
	assert np.allclose(capture.line_integral_image, [[1.5]], atol=1e-6)
	assert np.allclose(capture.detector_image, [[1.5]], atol=1e-6)
	assert len(capture.source_projections) == 2
	assert np.allclose(capture.source_projections[0].line_integral_image, [[1.0]], atol=1e-6)
	assert np.allclose(capture.source_projections[1].line_integral_image, [[0.5]], atol=1e-6)
	assert np.allclose(capture.source_projections[0].detector_image, [[1.0]], atol=1e-6)
	assert np.allclose(capture.source_projections[1].detector_image, [[0.5]], atol=1e-6)
	assert np.allclose(
		capture.source_projections[0].line_integral_image + capture.source_projections[1].line_integral_image,
		capture.line_integral_image,
		atol=1e-6,
	)


def test_rectangular_collimation_mask_uses_beam_axes_and_skips_unexposed_rays():
	"""Use analytic field boundaries for rotated-beam pixel exposure and integration."""
	geometry = XRayProjectionGeometry.from_detector_pose(
		detector_center_ref=[0.0, 0.0, 100.0], detector_normal_ref=[0.0, 0.0, -1.0],
		detector_up_ref=[0.0, 1.0, 0.0], detector_shape_hw=[3, 3],
		detector_pixel_size_mm=10.0, source_position_ref=[0.0, 0.0, 0.0],
		beam_geometry=RectangularBeamGeometry((0, 0, 1), (1, 0, 0), (0, 1, 0), 1.0, 100.0, 100.0),
		collimation_enabled=True,
	)
	config = XRayProjectionConfig(geometry, XRayPhysicsModel(output_mode="intensity", intensity_floor=0.2))
	scene = XRayScene.from_sample_sources([_ConstantBoxSource(0.5)])
	capture = scene.project_capture(config, return_stats=True)
	expected = np.array([[False, True, False], [False, True, False], [False, True, False]])
	assert np.array_equal(capture.exposure_mask, expected)
	assert capture.stats.traced_pixels == 2
	assert capture.detector_image[1, 1] > 0.0
	assert capture.detector_image[0, 1] == 1.0
	assert np.all(capture.detector_image[~expected] == 0.0)


def test_beam_geometry_is_inert_until_explicitly_enabled_and_reversed_beam_is_empty():
	"""Keep beam values descriptive unless enabled and handle zero-overlap detectors."""
	beam = RectangularBeamGeometry((0, 0, -1), (1, 0, 0), (0, -1, 0), 20.0, 20.0, 100.0)
	geometry = XRayProjectionGeometry.from_detector_pose(
		detector_center_ref=[0.0, 0.0, 100.0], detector_normal_ref=[0.0, 0.0, -1.0],
		detector_up_ref=[0.0, 1.0, 0.0], detector_shape_hw=[1, 1],
		detector_pixel_size_mm=1.0, source_position_ref=[0.0, 0.0, 0.0], beam_geometry=beam,
	)
	scene = XRayScene.from_sample_sources([_ConstantBoxSource(0.5)])
	unrestricted = scene.project_capture(XRayProjectionConfig(geometry, XRayPhysicsModel(output_mode="integral")))
	assert unrestricted.exposure_mask[0, 0]
	enabled = replace(geometry, collimation_enabled=True)
	collimated = scene.project_capture(XRayProjectionConfig(enabled, XRayPhysicsModel(output_mode="intensity", intensity_floor=0.4)), return_stats=True)
	assert not collimated.exposure_mask.any()
	assert collimated.stats.traced_pixels == 0
	assert np.all(collimated.detector_image == 0.0)


def test_rotating_beam_with_fixed_source_and_detector_changes_only_exposure_selection():
	"""Rotate only the beam frame and keep each still-exposed ray's attenuation unchanged."""
	geometry = XRayProjectionGeometry.from_detector_pose(
		detector_center_ref=[0.0, 0.0, 100.0], detector_normal_ref=[0.0, 0.0, -1.0],
		detector_up_ref=[0.0, 1.0, 0.0], detector_shape_hw=[3, 3],
		detector_pixel_size_mm=10.0, source_position_ref=[0.0, 0.0, 0.0],
		beam_geometry=RectangularBeamGeometry((0, 0, 1), (1, 0, 0), (0, 1, 0), 20.0, 100.0, 100.0),
		collimation_enabled=True,
	)
	scene = XRayScene.from_sample_sources([_ConstantBoxSource(0.5)])
	model = XRayPhysicsModel(output_mode="integral")
	initial = scene.project_capture(XRayProjectionConfig(geometry, model))
	rotated_beam = RectangularBeamGeometry((1, 0, 0), (0, -1, 0), (0, 0, -1), 200.0, 200.0, 100.0)
	rotated = scene.project_capture(XRayProjectionConfig(replace(geometry, beam_geometry=rotated_beam), model))
	assert not np.array_equal(initial.exposure_mask, rotated.exposure_mask)
	shared = initial.exposure_mask & rotated.exposure_mask
	assert shared.any()
	assert np.array_equal(initial.line_integral_image[shared], rotated.line_integral_image[shared])


def test_covering_beam_matches_unrestricted_and_parallel_collimation_is_rejected():
	"""Preserve cone results for a covering field and reject unsupported parallel mode."""
	beam = RectangularBeamGeometry((0, 0, 1), (1, 0, 0), (0, 1, 0), 20.0, 20.0, 100.0)
	cone = XRayProjectionGeometry.from_detector_pose(
		detector_center_ref=[0.0, 0.0, 100.0], detector_normal_ref=[0.0, 0.0, -1.0],
		detector_up_ref=[0.0, 1.0, 0.0], detector_shape_hw=[3, 3], detector_pixel_size_mm=10.0,
		source_position_ref=[0.0, 0.0, 0.0], beam_geometry=beam,
	)
	scene = XRayScene.from_sample_sources([_ConstantBoxSource(0.5)])
	model = XRayPhysicsModel(output_mode="intensity")
	plain = scene.project_capture(XRayProjectionConfig(cone, model))
	covered = scene.project_capture(XRayProjectionConfig(replace(cone, collimation_enabled=True), model))
	assert covered.exposure_mask.all()
	assert np.array_equal(plain.line_integral_image, covered.line_integral_image)
	assert np.array_equal(plain.detector_image, covered.detector_image)
	parallel = XRayProjectionGeometry(
		detector_origin_ref=[0.0, 0.0, 0.0], detector_u_ref=[1.0, 0.0, 0.0],
		detector_v_ref=[0.0, 1.0, 0.0], detector_shape_hw=[1, 1], ray_direction_ref=[0, 0, 1],
		beam_geometry=beam, collimation_enabled=True,
	)
	with np.testing.assert_raises_regex(ValueError, "only for cone-beam"):
		scene.project_capture(XRayProjectionConfig(parallel, model))


def test_runtime_tube_overrides_legacy_source_and_parallel_keeps_geometry_mode():
	"""The N=1 focal origin comes from the configured tube snapshot."""
	geometry = XRayProjectionGeometry.from_detector_pose(
		detector_center_ref=[0.0, 0.0, 100.0], detector_normal_ref=[0.0, 0.0, -1.0],
		detector_up_ref=[0.0, 1.0, 0.0], detector_shape_hw=[1, 1], detector_pixel_size_mm=1.0,
		source_position_ref=[0.0, 0.0, -100.0],
	)
	scene = XRayScene.from_sample_sources([_ConstantBoxSource(0.5)])
	model = XRayPhysicsModel(output_mode="integral")
	legacy = scene.project_capture(XRayProjectionConfig(geometry, model))
	component = XRayTube(FocalSpotSamples.point((100.0, 0.0, -100.0), "virtual_xray_ref_mm"))
	configured = scene.project_capture(XRayProjectionConfig(geometry, model, tube_model=component), return_stats=True)
	assert configured.stats.traced_pixels == 0
	assert legacy.line_integral_image[0, 0] > 0.0


def test_cone_ray_intervals_stop_at_each_detector_pixel_and_runtime_focal_point(monkeypatch):
	"""Clip scene intervals at per-pixel detector distance before transport dispatch."""
	from plugins.virtRTG.xray.xrayTransport import XRayTransportModel

	geometry = XRayProjectionGeometry.from_detector_pose(
		detector_center_ref=[0.0, 0.0, 100.0], detector_normal_ref=[0.0, 0.0, -1.0],
		detector_up_ref=[0.0, 1.0, 0.0], detector_shape_hw=[3, 3], detector_pixel_size_mm=20.0,
		source_position_ref=[0.0, 0.0, 0.0],
	)
	projector = XRayProjector([_ConstantBoxSource(0.5)])
	model = XRayPhysicsModel(output_mode="integral")
	observed = []
	original = XRayTransportModel.integrate

	def record_intervals(self, **kwargs):
		observed.append({key: np.asarray(kwargs[key]).copy() for key in (
			"ray_origins", "ray_directions", "t_starts", "t_ends", "hit_mask", "hit_indices",
		)})
		return original(self, **kwargs)

	monkeypatch.setattr(XRayTransportModel, "integrate", record_intervals)
	projector.project_capture(XRayProjectionConfig(geometry, model))
	first = observed[-1]
	distance = np.linalg.norm(
		(np.asarray(geometry.detector_origin_ref)[None, :] +
		 np.asarray(geometry.detector_u_ref)[None, :] * np.tile(np.arange(3), 3)[:, None] +
		 np.asarray(geometry.detector_v_ref)[None, :] * np.repeat(np.arange(3), 3)[:, None]) -
		 np.zeros((9, 3)), axis=1,
	)
	assert np.all(first["t_ends"] <= distance + 1e-5)
	assert np.any(first["t_ends"] < distance - 1e-3)  # scene AABB still clips valid rays
	assert np.array_equal(first["hit_indices"], np.flatnonzero(first["hit_mask"]))

	# A box wholly behind the detector has no active transport rays.
	class BehindDetector(_ConstantBoxSource):
		def bounds_world(self):
			return np.array([-1, -1, 110], np.float32), np.array([1, 1, 120], np.float32)

	behind = XRayProjector([BehindDetector()])
	behind.project_capture(XRayProjectionConfig(geometry, model))
	assert not observed[-1]["hit_mask"].any()
	assert observed[-1]["hit_indices"].size == 0

	# The runtime tube snapshot controls the endpoint, independently of legacy geometry SID.
	tube = XRayTube(FocalSpotSamples.point((100.0, 0.0, 0.0), "virtual_xray_ref_mm"))
	projector.project_capture(XRayProjectionConfig(geometry, model, tube_model=tube))
	configured = observed[-1]
	assert np.allclose(configured["ray_origins"], [100.0, 0.0, 0.0])
	assert np.all(configured["t_ends"] <= np.linalg.norm(
		(np.asarray(geometry.detector_origin_ref)[None, :] +
		 np.asarray(geometry.detector_u_ref)[None, :] * np.tile(np.arange(3), 3)[:, None] +
		 np.asarray(geometry.detector_v_ref)[None, :] * np.repeat(np.arange(3), 3)[:, None]) -
		 np.array([100.0, 0.0, 0.0]), axis=1) + 1e-5)


def test_cone_detector_plane_and_behind_source_bounds_are_clipped(monkeypatch):
	"""A detector-crossing box ends at the detector; source-side geometry is excluded."""
	from plugins.virtRTG.xray.xrayTransport import XRayTransportModel

	geometry = XRayProjectionGeometry.from_detector_pose(
		detector_center_ref=[0.0, 0.0, 100.0], detector_normal_ref=[0.0, 0.0, -1.0],
		detector_up_ref=[0.0, 1.0, 0.0], detector_shape_hw=[1, 1], detector_pixel_size_mm=1.0,
		source_position_ref=[0.0, 0.0, 0.0],
	)
	observed = []
	original = XRayTransportModel.integrate
	def record(self, **kwargs):
		observed.append({key: np.asarray(kwargs[key]).copy() for key in ("t_starts", "t_ends", "hit_mask")})
		return original(self, **kwargs)
	monkeypatch.setattr(XRayTransportModel, "integrate", record)

	class CrossingDetector(_ConstantBoxSource):
		def bounds_world(self):
			return np.array([-1, -1, 95], np.float32), np.array([1, 1, 105], np.float32)

	model = XRayPhysicsModel(output_mode="integral")
	XRayProjector([CrossingDetector()]).project_capture(XRayProjectionConfig(geometry, model))
	assert observed[-1]["hit_mask"].tolist() == [True]
	assert np.isclose(observed[-1]["t_starts"][0], 95.0)
	assert np.isclose(observed[-1]["t_ends"][0], 100.0)

	class BehindSource(_ConstantBoxSource):
		def bounds_world(self):
			return np.array([-1, -1, -20], np.float32), np.array([1, 1, -10], np.float32)

	XRayProjector([BehindSource()]).project_capture(XRayProjectionConfig(geometry, model))
	assert not observed[-1]["hit_mask"].any()


@pytest.mark.parametrize("window_mode", ["ray", "planar"])
def test_cone_endpoint_is_intersected_with_existing_depth_windows(monkeypatch, window_mode):
	"""Ray and planar windows remain intersections with the clipped physical interval."""
	from plugins.virtRTG.xray.xrayTransport import XRayTransportModel

	geometry = XRayProjectionGeometry(
		detector_origin_ref=[0, 0, 10], detector_u_ref=[1, 0, 0], detector_v_ref=[0, 1, 0],
		detector_shape_hw=[1, 1], source_position_ref=[0, 0, -10], step_mm=0.25,
		depth_window_mode=window_mode, depth_window_mm=(11.0, 11.5),
		depth_window_origin_ref=[0, 0, -10], depth_window_axis_ref=[0, 0, 1],
	)
	seen = {}
	original = XRayTransportModel.integrate
	def record(self, **kwargs):
		seen.update({key: np.asarray(kwargs[key]).copy() for key in ("t_starts", "t_ends", "hit_mask")})
		return original(self, **kwargs)
	monkeypatch.setattr(XRayTransportModel, "integrate", record)
	XRayProjector([_ConstantBoxSource()]).project_capture(
		XRayProjectionConfig(geometry, XRayPhysicsModel(output_mode="integral")),
	)
	assert seen["hit_mask"].tolist() == [True]
	assert np.isclose(seen["t_starts"][0], 11.0)
	assert np.isclose(seen["t_ends"][0], 11.5)


def test_cone_depth_window_beyond_detector_is_empty_and_parallel_remains_half_ray(monkeypatch):
	"""A beyond-detector window is empty; parallel rays still start at the detector."""
	from plugins.virtRTG.xray.xrayTransport import XRayTransportModel

	seen = []
	original = XRayTransportModel.integrate
	def record(self, **kwargs):
		seen.append({key: np.asarray(kwargs[key]).copy() for key in ("t_starts", "t_ends", "hit_mask")})
		return original(self, **kwargs)
	monkeypatch.setattr(XRayTransportModel, "integrate", record)
	model = XRayPhysicsModel(output_mode="integral")
	cone = XRayProjectionGeometry(
		detector_origin_ref=[0, 0, 0], detector_u_ref=[1, 0, 0], detector_v_ref=[0, 1, 0],
		detector_shape_hw=[1, 1], source_position_ref=[0, 0, -10],
		depth_window_mode="ray", depth_window_mm=(11.0, 20.0),
	)
	XRayProjector([_ConstantBoxSource()]).project_capture(XRayProjectionConfig(cone, model))
	assert not seen[-1]["hit_mask"].any()
	parallel = XRayProjectionGeometry(
		detector_origin_ref=[0.5, 0.5, 0], detector_u_ref=[1, 0, 0], detector_v_ref=[0, 1, 0],
		detector_shape_hw=[1, 1], ray_direction_ref=[0, 0, 1],
	)
	XRayProjector([_ConstantBoxSource()]).project_capture(XRayProjectionConfig(parallel, model))
	assert np.isclose(seen[-1]["t_starts"][0], 0.0)
	assert np.isclose(seen[-1]["t_ends"][0], 2.0)
	assert seen[-1]["hit_mask"].tolist() == [True]


def test_runtime_collimator_component_owns_mask_and_overrides_geometry(monkeypatch):
	"""Production projection delegates one vector batch to the supplied collimator."""
	geometry = XRayProjectionGeometry.from_detector_pose(
		detector_center_ref=[0.0, 0.0, 100.0], detector_normal_ref=[0.0, 0.0, -1.0],
		detector_up_ref=[0.0, 1.0, 0.0], detector_shape_hw=[3, 3], detector_pixel_size_mm=10.0,
		source_position_ref=[0.0, 0.0, 0.0],
	)
	component = XRayCollimator(
		RectangularBeamGeometry((0, 0, -1), (1, 0, 0), (0, -1, 0), 20.0, 20.0, 100.0),
		enabled=True,
	)
	calls = []
	original = XRayCollimator.exposure_mask
	def record_batch(self, centers, focal, detector_shape_hw=None):
		calls.append((centers.shape, np.asarray(focal).copy()))
		return original(self, centers, focal, detector_shape_hw=detector_shape_hw)
	monkeypatch.setattr(XRayCollimator, "exposure_mask", record_batch)
	capture = XRayScene.from_sample_sources([_ConstantBoxSource(0.5)]).project_capture(
		XRayProjectionConfig(geometry, XRayPhysicsModel(output_mode="integral"), collimator_model=component),
	)
	assert len(calls) == 1
	assert calls[0][0] == (3, 3, 3)
	assert np.array_equal(calls[0][1], np.zeros(3, dtype=np.float32))
	assert capture.exposure_mask.dtype == np.bool_
	assert capture.exposure_mask.shape == (3, 3)
	assert not capture.exposure_mask.any()


def test_projector_direct_legacy_geometry_adapter_and_component_precedence():
	"""Geometry-only calls adapt to snapshots; supplied snapshots win deterministically."""
	geometry = XRayProjectionGeometry.from_detector_pose(
		detector_center_ref=[0.0, 0.0, 100.0], detector_normal_ref=[0.0, 0.0, -1.0],
		detector_up_ref=[0.0, 1.0, 0.0], detector_shape_hw=[1, 1], detector_pixel_size_mm=1.0,
		source_position_ref=[0.0, 0.0, -100.0],
	)
	projector = XRayProjector([_ConstantBoxSource(0.5)])
	legacy = projector.project_capture(XRayProjectionConfig(geometry, XRayPhysicsModel(output_mode="integral")))
	assert legacy.line_integral_image[0, 0] > 0.0
	component_collimator = XRayCollimator(
		RectangularBeamGeometry((0, 0, -1), (1, 0, 0), (0, -1, 0), 1.0, 1.0, 100.0), True,
	)
	conflict = XRayProjectionConfig(
		geometry, XRayPhysicsModel(output_mode="integral"),
		tube_model=XRayTube(FocalSpotSamples.point((0, 0, -100), "virtual_xray_ref_mm")),
		collimator_model=component_collimator,
	)
	assert not projector.project_capture(conflict).exposure_mask.any()


def test_detector_presentation_preserves_acquisition_unexposed_zeros():
	"""Do not let windowing or transfer curves turn unexposed pixels into signal."""
	image = DetectorImage(array=np.array([[0.0, 0.5]], dtype=np.float32))
	image.exposure_mask = np.array([[False, True]])
	image.set_transfer_points_pct([(0.0, 100.0), (100.0, 100.0)])
	assert image.get_display_array()[0, 0] == 0.0


def test_detector_npz_package_roundtrips_exposure_mask_and_accepts_legacy_package(tmp_path):
	"""Validate declared NPZ masks and accept older mask-free package metadata."""
	image = DetectorImage(array=np.array([[0.0, 0.5]], dtype=np.float32))
	image.exposure_mask = np.array([[False, True]])
	path = tmp_path / "masked.npz"
	image.export_array(path)
	loaded = DetectorImage()
	loaded.import_array(path)
	assert np.array_equal(loaded.exposure_mask, image.exposure_mask)

	with np.load(path, allow_pickle=False) as archive:
		arrays = {key: np.asarray(archive[key]).copy() for key in archive.files}
	metadata = json.loads(str(arrays["metadata_json"].tolist()))
	mask_key = metadata["exposure_mask"]["archive_key"]

	legacy_arrays = dict(arrays)
	legacy_metadata = dict(metadata)
	legacy_metadata.pop("exposure_mask")
	legacy_arrays["metadata_json"] = np.asarray(json.dumps(legacy_metadata), dtype=np.str_)
	legacy_path = tmp_path / "legacy.npz"
	np.savez_compressed(legacy_path, **legacy_arrays)
	legacy = DetectorImage()
	legacy.import_array(legacy_path)
	assert legacy.exposure_mask is None
	assert legacy.raw_array.shape == (1, 2)

	missing_arrays = dict(arrays)
	missing_arrays.pop(mask_key)
	missing_path = tmp_path / "missing-mask.npz"
	np.savez_compressed(missing_path, **missing_arrays)
	with pytest.raises(ValueError, match="missing exposure mask array entry"):
		DetectorImage().import_array(missing_path)

	wrong_shape_arrays = dict(arrays)
	wrong_shape_arrays[mask_key] = np.ones((2, 2), dtype=np.uint8)
	wrong_shape_path = tmp_path / "wrong-shape-mask.npz"
	np.savez_compressed(wrong_shape_path, **wrong_shape_arrays)
	with pytest.raises(ValueError, match="shape must match"):
		DetectorImage().import_array(wrong_shape_path)

	invalid_values_arrays = dict(arrays)
	invalid_values_arrays[mask_key] = np.array([[0, 2]], dtype=np.uint8)
	invalid_values_path = tmp_path / "invalid-mask-values.npz"
	np.savez_compressed(invalid_values_path, **invalid_values_arrays)
	with pytest.raises(ValueError, match="only 0 and 1"):
		DetectorImage().import_array(invalid_values_path)


def test_scene_project_respects_ray_depth_window_limits():
	"""Clip slab marching to the configured ray-parameter interval."""
	geometry = XRayProjectionGeometry(
		detector_origin_ref=[0.0, 0.0, -1.0],
		detector_u_ref=[1.0, 0.0, 0.0],
		detector_v_ref=[0.0, 1.0, 0.0],
		detector_shape_hw=[1, 1],
		ray_direction_ref=[0.0, 0.0, 1.0],
		step_mm=1.0,
		depth_window_mode="ray",
		depth_window_mm=[1.0, 1.1],
	)
	config = XRayProjectionConfig(
		geometry=geometry,
		physics_model=XRayPhysicsModel(output_mode="integral"),
	)
	scene = XRayScene.from_sample_sources([_ConstantBoxSource(attenuation_value=0.5)])

	image = scene.project(config=config, return_stats=False)

	assert np.allclose(image, [[0.05]], atol=1e-6)


def test_virtual_xray_cached_projection_roundtrip_supports_npy_and_text(tmp_path):
	"""Persist cached detector arrays as `.npy` and text files without presentation side effects."""
	virtual_xray = VirtualXRay()
	virtual_xray.projection_mode = "parallel"
	expected = np.array([[1.0, 2.5], [3.25, 4.5]], dtype=np.float32)
	virtual_xray.last_raw_projection = expected.copy()
	virtual_xray.last_line_integral_projection = expected.copy()

	raw_npy_path = tmp_path / "raw_projection.npy"
	line_txt_path = tmp_path / "line_integral.txt"

	virtual_xray.export_cached_projection(raw_npy_path, stage="raw")
	virtual_xray.export_cached_projection(line_txt_path, stage="line_integral")

	virtual_xray.last_raw_projection = None
	virtual_xray.last_line_integral_projection = None

	raw_loaded = virtual_xray.import_cached_projection(raw_npy_path, stage="raw")
	assert np.allclose(raw_loaded, expected, atol=1e-6)
	assert np.allclose(virtual_xray.last_raw_projection, expected, atol=1e-6)

	line_loaded = virtual_xray.import_cached_projection(line_txt_path, stage="line_integral")
	assert np.allclose(line_loaded, expected, atol=1e-6)
	assert np.allclose(virtual_xray.last_line_integral_projection, expected, atol=1e-6)
	assert np.allclose(virtual_xray.last_raw_projection, expected, atol=1e-6)


def test_virtual_xray_cached_projection_npz_roundtrip_restores_overlay_metadata(tmp_path):
	"""Persist one projection package as `.npz` together with projected overlays and metadata."""
	virtual_xray = VirtualXRay()
	expected = np.array([[1.0, 2.0], [3.0, 4.0]], dtype=np.float32)
	virtual_xray.last_raw_projection = expected.copy()
	virtual_xray.last_projected_annotations = XRayOverlayProjectionSet(
		detector_shape_hw=(2, 2),
		items=[
			XRayOverlayCross(
				kind="AnnotationPoint",
				label="A",
				pixel_uv=(0.5, 1.5),
				style=XRayOverlayStyle(color_rgba=(255, 0, 0, 255), line_width_px=2, marker_size_px=7),
				metadata={"status": "projected", "source_point_ref": [1.0, 2.0, 3.0]},
			)
		],
	)

	export_path = tmp_path / "projection_bundle.npz"
	virtual_xray.export_cached_projection(export_path, stage="raw")

	virtual_xray.last_raw_projection = None
	virtual_xray.last_projected_annotations = None

	loaded = virtual_xray.import_cached_projection(export_path, stage="line_integral")

	assert np.allclose(loaded, expected, atol=1e-6)
	assert np.allclose(virtual_xray.last_raw_projection, expected, atol=1e-6)
	assert virtual_xray.last_projected_annotations is not None
	assert virtual_xray.last_projected_annotations.detector_shape_hw == (2, 2)
	assert len(virtual_xray.last_projected_annotations.items) == 1
	item = virtual_xray.last_projected_annotations.items[0]
	assert item.label == "A"
	assert item.kind == "AnnotationPoint"
	assert item.pixel_uv == (0.5, 1.5)
	assert item.metadata["status"] == "projected"


def test_scene_sources_inherit_global_material_response_by_default():
	"""Use the shared material response when a source does not define a local override."""
	geometry = XRayProjectionGeometry(
		detector_origin_ref=[0.0, 0.0, -1.0],
		detector_u_ref=[1.0, 0.0, 0.0],
		detector_v_ref=[0.0, 1.0, 0.0],
		detector_shape_hw=[1, 1],
		ray_direction_ref=[0.0, 0.0, 1.0],
		step_mm=1.0,
	)
	config = XRayProjectionConfig(
		geometry=geometry,
		physics_model=XRayPhysicsModel(output_mode="integral", material_response_mode="piecewise_bone"),
	)
	scene = XRayScene.from_sample_sources([_ScalarDrivenBoxSource(scalar_value=600.0)])

	image = scene.project(config=config, return_stats=False)
	expected_mu = float(np.asarray(
		config.physics_model.scalar_to_mu(np.array([600.0], dtype=np.float32)),
		dtype=np.float32,
	)[0])

	assert np.allclose(image, [[expected_mu * 2.0]], atol=1e-6)


def test_scene_sources_can_override_material_response_per_source():
	"""Allow one source to replace the shared material response with a local override."""
	geometry = XRayProjectionGeometry(
		detector_origin_ref=[0.0, 0.0, -1.0],
		detector_u_ref=[1.0, 0.0, 0.0],
		detector_v_ref=[0.0, 1.0, 0.0],
		detector_shape_hw=[1, 1],
		ray_direction_ref=[0.0, 0.0, 1.0],
		step_mm=1.0,
	)
	config = XRayProjectionConfig(
		geometry=geometry,
		physics_model=XRayPhysicsModel(
			output_mode="integral",
			material_response_mode="linear",
			bone_threshold_hu=900.0,
			bone_threshold_softness=10.0,
		),
	)
	scene = XRayScene.from_sample_sources([
		_ScalarDrivenBoxSource(
			scalar_value=600.0,
			response_mode_override="bone_threshold",
			bone_threshold_override=500.0,
		)
	])

	image = scene.project(config=config, return_stats=False)
	override_model = replace(
		config.physics_model,
		material_response_mode="bone_threshold",
		bone_threshold_hu=500.0,
	)
	expected_mu = float(np.asarray(
		override_model.scalar_to_mu(np.array([600.0], dtype=np.float32)),
		dtype=np.float32,
	)[0])

	assert np.allclose(image, [[expected_mu * 2.0]], atol=1e-6)


def test_detector_image_projection_package_roundtrip_preserves_layers_and_metadata(tmp_path):
	"""Keep full projection-package context when importing from VirtualXRay and exporting again."""
	virtual_xray = VirtualXRay()
	virtual_xray.label = "vx-package"
	virtual_xray.last_raw_projection = np.array([[1.0, 2.0]], dtype=np.float32)
	virtual_xray.last_line_integral_projection = np.array([[3.0, 4.0]], dtype=np.float32)
	virtual_xray.last_source_projections = [
		type("SourceProjection", (), {
			"source_index": 0,
			"label": "Bone",
			"source_type": "mesh",
			"detector_image": np.array([[5.0, 6.0]], dtype=np.float32),
			"line_integral_image": np.array([[7.0, 8.0]], dtype=np.float32),
		})(),
		type("SourceProjection", (), {
			"source_index": 1,
			"label": "Bone",
			"source_type": "mesh",
			"detector_image": np.array([[9.0, 10.0]], dtype=np.float32),
			"line_integral_image": np.array([[11.0, 12.0]], dtype=np.float32),
		})(),
	]
	virtual_xray.last_projected_annotations = XRayOverlayProjectionSet(
		detector_shape_hw=(1, 2),
		items=[
			XRayOverlayCross(
				kind="AnnotationPoint",
				label="P1",
				pixel_uv=(0.0, 0.0),
				style=XRayOverlayStyle(color_rgba=(255, 0, 0, 255), line_width_px=1, marker_size_px=5),
			)
		],
	)
	virtual_xray.set_detector_image_defaults({"mode": "film", "gamma": 1.5})

	detector_image = DetectorImage()
	detector_image.sync_from_virtual_xray(virtual_xray, auto_window=False)

	layer_keys = [layer_key for layer_key, _layer_label in detector_image.package_layer_choices()]
	assert "composited_raw" in layer_keys
	assert "composited_line_integral" in layer_keys
	assert "source_000_raw" in layer_keys
	assert "source_000_line_integral" in layer_keys
	assert "source_001_raw" in layer_keys
	assert "source_001_line_integral" in layer_keys
	assert detector_image.package_metadata["simulation_context"]["detector_image_defaults"]["mode"] == "film"

	export_path = tmp_path / "detector_package.npz"
	detector_image.set_active_layer("source_000_line_integral", auto_window=False)
	detector_image.export_array(export_path)
	with np.load(export_path, allow_pickle=False) as archive:
		assert "metadata_json" in archive
		assert "image" not in archive
		assert any(name.startswith("image_") for name in archive.files)

	imported = DetectorImage()
	imported.import_array(export_path, auto_window=False)

	assert imported.active_layer_key == "source_000_line_integral"
	assert np.allclose(imported.raw_array, [[7.0, 8.0]], atol=1e-6)
	assert imported.package_metadata["simulation_context"]["source_virtual_xray_label"] == "vx-package"
	assert imported.overlay_projection_set is not None
	assert len(imported.overlay_projection_set.items) == 1

	restored_virtual_xray = VirtualXRay()
	restored_virtual_xray.import_cached_projection(export_path)
	assert [entry.source_index for entry in restored_virtual_xray.last_source_projections] == [0, 1]
	assert [entry.label for entry in restored_virtual_xray.last_source_projections] == ["Bone", "Bone"]
	assert np.array_equal(restored_virtual_xray.last_source_projections[1].line_integral_image, [[11.0, 12.0]])
	payload_copy = VirtualXRay()
	payload_copy.apply_projection_cache_payload(restored_virtual_xray.projection_cache_payload())
	assert [entry.source_index for entry in payload_copy.last_source_projections] == [0, 1]
	assert np.array_equal(payload_copy.last_source_projections[0].line_integral_image, [[7.0, 8.0]])
	exported_sources = restored_virtual_xray.export_cached_source_projections(tmp_path / "source_exports", stage="line_integral")
	assert [path.name for path in exported_sources] == ["000_Bone.npy", "001_Bone.npy"]
	assert np.array_equal(np.load(exported_sources[0]), [[7.0, 8.0]])
	assert np.array_equal(np.load(exported_sources[1]), [[11.0, 12.0]])
	with pytest.raises(ValueError, match="duplicate source_index"):
		VirtualXRay().apply_projection_cache_payload({
			"source_projections": [
				{"source_index": 0, "raw_projection": [[1]], "line_integral_projection": [[1]]},
				{"source_index": 0, "raw_projection": [[2]], "line_integral_projection": [[2]]},
			],
		})
	resolved_copy = VirtualXRay()
	resolved_copy.apply_projection_cache_payload({
		"source_projections": [
			{"source_index": 5, "raw_projection": [[5.0]]},
			{"label": "implicit", "raw_projection": [[1.0]], "line_integral_projection": [[1.0]]},
			{"source_index": 0, "label": "explicit", "raw_projection": [[0.0]], "line_integral_projection": [[0.0]]},
		],
	})
	assert [entry.source_index for entry in resolved_copy.last_source_projections] == [1, 0]

	imported.set_active_layer("composited_raw", auto_window=False)
	assert np.allclose(imported.raw_array, [[1.0, 2.0]], atol=1e-6)


def test_projection_package_import_rejects_duplicate_source_stage_attribution(tmp_path):
	"""Direct and VirtualXRay imports reject ambiguous rows through shared validation."""
	virtual_xray = VirtualXRay()
	virtual_xray.last_raw_projection = np.zeros((1, 1), dtype=np.float32)
	virtual_xray.last_source_projections = [
		type("SourceProjection", (), {
			"source_index": 0, "label": "same", "source_type": "mesh",
			"detector_image": np.asarray([[1.0]], dtype=np.float32),
			"line_integral_image": np.asarray([[1.0]], dtype=np.float32),
		})(),
	]
	detector_image = DetectorImage()
	detector_image.sync_from_virtual_xray(virtual_xray, auto_window=False)
	valid_path = tmp_path / "valid-package.npz"
	detector_image.export_array(valid_path)
	with np.load(valid_path, allow_pickle=False) as archive:
		metadata = json.loads(str(archive["metadata_json"].tolist()))
		arrays = {name: archive[name].copy() for name in archive.files if name != "metadata_json"}
	duplicate = dict(next(layer for layer in metadata["layers"]
		if layer.get("role") == "per_source" and layer.get("stage") == "raw"))
	metadata["layers"].append(duplicate)
	path = tmp_path / "ambiguous-package.npz"
	arrays["metadata_json"] = np.asarray(json.dumps(metadata), dtype=np.str_)
	np.savez_compressed(path, **arrays)
	with pytest.raises(ValueError, match="Ambiguous per-source package attribution"):
		DetectorImage().import_array(path, auto_window=False)
	with pytest.raises(ValueError, match="Ambiguous per-source package attribution"):
		VirtualXRay().import_cached_projection(path)


def test_detector_image_defaults_roundtrip_preserves_log_and_clahe_settings(tmp_path):
	"""Keep extended presentation settings when exporting and importing one detector package."""
	detector_image = DetectorImage()
	detector_image.label = "detector-defaults"
	detector_image.setArray(np.array([[0.0, 10.0, 1000.0]], dtype=np.float32), auto_window=False)
	detector_image.apply_presentation_defaults({
		"mode": "digital",
		"gamma": 1.3,
		"contrast": 1.1,
		"input_transform": "log1p",
		"local_enhancement": "clahe",
		"clahe_clip_limit": 3.0,
		"clahe_tile_grid_size": 12,
		"robust_low_percentile": 1.5,
	})

	export_path = tmp_path / "detector_defaults_roundtrip.npz"
	detector_image.export_array(export_path)

	imported = DetectorImage()
	imported.import_array(export_path, auto_window=False)

	assert imported.presentation_input_transform == "log1p"
	assert imported.presentation_local_enhancement == "clahe"
	assert imported.presentation_clahe_clip_limit == 3.0
	assert imported.presentation_clahe_tile_grid_size == 12
	assert imported.presentation_robust_low_percentile == 1.5


def test_run_simulation_updates_existing_detector_image_data_without_changing_window(monkeypatch):
	"""A new capture replaces raw data while preserving the workspace image and its window."""
	from types import SimpleNamespace
	from plugins.virtRTG.gui import propVirtualXRay as panel_module

	virtual_xray = VirtualXRay()
	virtual_xray.label = "window-test"
	virtual_xray.last_raw_projection = np.asarray([[10.0, 20.0]], dtype=np.float32)
	virtual_xray.set_detector_image_defaults({"mode": "film", "gamma": 1.4, "window_center": 15.0, "window_width": 10.0})
	image = DetectorImage(array=np.asarray([[1.0, 2.0]], dtype=np.float32))
	image.presentation_window_center = 1.5
	image.presentation_window_width = 1.0
	image.presentation_invert = True
	virtual_xray.last_projection_image = image

	workspace = SimpleNamespace(m_data=[image])
	main_window = SimpleNamespace(
		workspace=workspace,
		dock={"workspace": SimpleNamespace(refreshAll=lambda: None)},
	)
	monkeypatch.setattr(panel_module, "AP", SimpleNamespace(mainWin=main_window))
	panel = SimpleNamespace(
		_is_image_in_workspace=lambda obj: obj in workspace.m_data,
		_projection_image_label=lambda obj, existing=None: panel_module.PropVirtualXRay._projection_image_label(panel, obj, existing),
		_refresh_image_viewers=lambda obj: None,
	)
	panel_module.PropVirtualXRay._display_image_array(panel, virtual_xray, auto_window=True)

	assert virtual_xray.last_projection_image is image
	np.testing.assert_array_equal(image.raw_array, [[10.0, 20.0]])
	assert image.presentation_window_center == 1.5
	assert image.presentation_window_width == 1.0
	assert image.presentation_invert is False
	assert image.presentation_mode == "film"
	assert image.presentation_gamma == 1.4


def test_run_as_new_image_keeps_prior_result_independent_and_inherits_window(monkeypatch):
	"""New result images inherit only the window and do not mutate older results."""
	from types import SimpleNamespace
	from plugins.virtRTG.gui import propVirtualXRay as panel_module

	virtual_xray = VirtualXRay()
	virtual_xray.label = "new-result"
	virtual_xray.last_raw_projection = np.asarray([[10.0, 20.0]], dtype=np.float32)
	previous = DetectorImage(array=np.asarray([[1.0, 2.0]], dtype=np.float32))
	previous.label = "new-result_projection"
	previous.presentation_window_center = 1.5
	previous.presentation_window_width = 1.0
	previous.presentation_invert = True
	previous.package_images = {"old": np.asarray([[3.0]], dtype=np.float32)}
	previous.package_layers = [{"key": "old", "label": "Old", "stage": "raw", "role": "source"}]
	previous_overlay = object()
	previous.overlay_projection_set = previous_overlay
	virtual_xray.last_projection_image = previous
	workspace = SimpleNamespace(m_data=[previous])
	main_window = SimpleNamespace(
		workspace=workspace,
		dock={"workspace": SimpleNamespace(refreshAll=lambda: None)},
	)
	application = SimpleNamespace(mainWin=main_window)
	application.addObject = lambda image: workspace.m_data.append(image)
	monkeypatch.setattr(panel_module, "AP", application)
	panel = SimpleNamespace(
		_is_image_in_workspace=lambda obj: obj in workspace.m_data,
		_projection_image_label=lambda obj, existing=None: panel_module.PropVirtualXRay._projection_image_label(panel, obj, existing),
		_refresh_image_viewers=lambda obj: None,
	)

	new_image = panel_module.PropVirtualXRay._display_image_array(
		panel, virtual_xray, auto_window=True, create_new_image=True,
	)
	assert new_image is not previous
	assert virtual_xray.last_projection_image is new_image
	assert workspace.m_data == [previous, new_image]
	assert new_image.label == "new-result_projection_2"
	assert new_image.presentation_window_center == 1.5
	assert new_image.presentation_window_width == 1.0
	np.testing.assert_array_equal(new_image.raw_array, [[10.0, 20.0]])

	virtual_xray.last_raw_projection = np.asarray([[30.0, 40.0]], dtype=np.float32)
	panel_module.PropVirtualXRay._display_image_array(panel, virtual_xray, auto_window=True)
	np.testing.assert_array_equal(new_image.raw_array, [[30.0, 40.0]])
	np.testing.assert_array_equal(previous.raw_array, [[1.0, 2.0]])
	np.testing.assert_array_equal(previous.package_images["old"], [[3.0]])
	assert previous.package_layers == [{"key": "old", "label": "Old", "stage": "raw", "role": "source"}]
	assert previous.overlay_projection_set is previous_overlay
	assert previous.presentation_window_center == 1.5
	assert previous.presentation_window_width == 1.0
	assert previous.presentation_invert is True


def test_detector_image_sync_auto_initializes_missing_or_invalid_window():
	"""New detector images and existing images without a valid window initialize automatically."""
	virtual_xray = VirtualXRay()
	virtual_xray.last_raw_projection = np.asarray([[2.0, 6.0]], dtype=np.float32)
	image = DetectorImage()
	image.sync_from_virtual_xray(virtual_xray, auto_window=True)
	assert image.presentation_window_center is not None
	assert image.presentation_window_width > 0.0

	image.presentation_window_center = float("nan")
	image.presentation_window_width = 0.0
	virtual_xray.last_raw_projection = np.asarray([[10.0, 20.0]], dtype=np.float32)
	image.sync_from_virtual_xray(virtual_xray, auto_window=True)
	assert np.isfinite(image.presentation_window_center)
	assert np.isfinite(image.presentation_window_width)
	assert image.presentation_window_width > 0.0


def test_run_simulation_recreates_deleted_detector_image_with_automatic_window(monkeypatch):
	"""A result image removed from the workspace is replaced with a fresh auto-windowed image."""
	from types import SimpleNamespace
	from plugins.virtRTG.gui import propVirtualXRay as panel_module

	virtual_xray = VirtualXRay()
	virtual_xray.last_raw_projection = np.asarray([[4.0, 8.0]], dtype=np.float32)
	deleted_image = DetectorImage(array=np.asarray([[0.0, 1.0]], dtype=np.float32))
	virtual_xray.last_projection_image = deleted_image
	workspace = SimpleNamespace(m_data=[])
	main_window = SimpleNamespace(
		workspace=workspace,
		dock={"workspace": SimpleNamespace(refreshAll=lambda: None)},
	)
	application = SimpleNamespace(mainWin=main_window)
	application.addObject = lambda image: workspace.m_data.append(image)
	monkeypatch.setattr(panel_module, "AP", application)
	panel = SimpleNamespace(
		_is_image_in_workspace=lambda obj: obj in workspace.m_data,
		_projection_image_label=lambda obj, existing=None: panel_module.PropVirtualXRay._projection_image_label(panel, obj, existing),
		_refresh_image_viewers=lambda obj: None,
	)
	panel_module.PropVirtualXRay._display_image_array(panel, virtual_xray, auto_window=True)

	assert virtual_xray.last_projection_image is not deleted_image
	assert workspace.m_data == [virtual_xray.last_projection_image]
	assert virtual_xray.last_projection_image.presentation_window_center == 6.0
	assert virtual_xray.last_projection_image.presentation_window_width > 0.0


def test_run_as_new_image_without_valid_current_result_uses_automatic_window(monkeypatch):
	"""A deleted or invalid prior image cannot supply its old window to a new result."""
	from types import SimpleNamespace
	from plugins.virtRTG.gui import propVirtualXRay as panel_module

	virtual_xray = VirtualXRay()
	virtual_xray.label = "missing-result"
	virtual_xray.last_raw_projection = np.asarray([[4.0, 8.0]], dtype=np.float32)
	deleted = DetectorImage(array=np.asarray([[0.0, 1.0]], dtype=np.float32))
	deleted.presentation_window_center = 100.0
	deleted.presentation_window_width = 20.0
	virtual_xray.last_projection_image = deleted
	workspace = SimpleNamespace(m_data=[])
	main_window = SimpleNamespace(
		workspace=workspace,
		dock={"workspace": SimpleNamespace(refreshAll=lambda: None)},
	)
	application = SimpleNamespace(mainWin=main_window)
	application.addObject = lambda image: workspace.m_data.append(image)
	monkeypatch.setattr(panel_module, "AP", application)
	panel = SimpleNamespace(
		_is_image_in_workspace=lambda obj: obj in workspace.m_data,
		_projection_image_label=lambda obj, existing=None: panel_module.PropVirtualXRay._projection_image_label(panel, obj, existing),
		_refresh_image_viewers=lambda obj: None,
	)

	new_image = panel_module.PropVirtualXRay._display_image_array(
		panel, virtual_xray, auto_window=True, create_new_image=True,
	)
	assert new_image is not deleted
	assert virtual_xray.last_projection_image is new_image
	assert workspace.m_data == [new_image]
	assert new_image.presentation_window_center == 6.0
	assert new_image.presentation_window_width > 0.0


def test_simulation_failure_restores_previous_cache_and_reenables_both_actions(monkeypatch):
	"""A failed shared simulation leaves the current result and controls intact."""
	from types import SimpleNamespace
	from plugins.virtRTG.gui import propVirtualXRay as panel_module

	virtual_xray = VirtualXRay()
	old_raw = np.asarray([[1.0, 2.0]], dtype=np.float32)
	old_image = DetectorImage(array=old_raw.copy())
	virtual_xray.last_raw_projection = old_raw
	virtual_xray.last_projection_image = old_image
	workspace = SimpleNamespace(m_data=[old_image])
	main_window = SimpleNamespace(workspace=workspace)
	application = SimpleNamespace(mainWin=main_window)
	application.updateAllViews = lambda: None
	monkeypatch.setattr(panel_module, "AP", application)
	monkeypatch.setattr(panel_module.QApplication, "processEvents", lambda *args: None)
	monkeypatch.setattr(panel_module.QApplication, "setOverrideCursor", lambda *args: None)
	monkeypatch.setattr(panel_module.QApplication, "restoreOverrideCursor", lambda: None)
	monkeypatch.setattr(panel_module.QMessageBox, "critical", lambda *args: None)

	class _Control:
		def __init__(self):
			self.enabled = True
			self.visible = False
			self.value = None
		def setValue(self, value): self.value = value
		def setVisible(self, value): self.visible = value
		def setEnabled(self, value): self.enabled = value
		def isEnabled(self): return self.enabled

	def fail_after_partial_update(**_kwargs):
		virtual_xray.last_raw_projection = np.asarray([[99.0]], dtype=np.float32)
		virtual_xray.last_projection_image = DetectorImage()
		raise RuntimeError("failed projection")

	virtual_xray.project_and_cache = fail_after_partial_update
	panel = SimpleNamespace(
		_projection_running=False,
		obj_ref=lambda: virtual_xray,
		progressBar=_Control(),
		runSimulationButton=_Control(),
		runAsNewImageButton=_Control(),
		updateDisplayButton=_Control(),
		openDetectorImageButton=_Control(),
		exportProjectionButton=_Control(),
		exportSourcesButton=_Control(),
		_freeze_gl_viewers=lambda: [],
		_set_render_info_text=lambda _text: None,
	)
	panel_module.PropVirtualXRay._execute_simulation(panel, create_new_image=True)

	assert virtual_xray.last_raw_projection is old_raw
	assert virtual_xray.last_projection_image is old_image
	assert workspace.m_data == [old_image]
	assert panel.runSimulationButton.enabled is True
	assert panel.runAsNewImageButton.enabled is True
	assert panel._projection_running is False


def test_detector_image_defaults_roundtrip_preserves_exposure_fusion_settings(tmp_path):
	"""Keep optional exposure-fusion presentation settings in the detector package."""
	detector_image = DetectorImage()
	detector_image.label = "detector-fusion-defaults"
	detector_image.setArray(np.array([[0.0, 1.0, 2.0, 50.0]], dtype=np.float32), auto_window=False)
	detector_image.apply_presentation_defaults({
		"mode": "digital",
		"exposure_fusion_enabled": True,
		"exposure_fusion_profile": "soft_tissue",
		"exposure_fusion_strength": 0.72,
	})

	export_path = tmp_path / "detector_fusion_defaults_roundtrip.npz"
	detector_image.export_array(export_path)

	imported = DetectorImage()
	imported.import_array(export_path, auto_window=False)

	assert imported.presentation_exposure_fusion_enabled is True
	assert imported.presentation_exposure_fusion_profile == "soft_tissue"
	assert np.isclose(imported.presentation_exposure_fusion_strength, 0.72)


def test_detector_image_optional_exposure_fusion_changes_presented_array():
	"""Blend several presentation variants only when the optional fusion toggle is enabled."""
	detector_image = DetectorImage()
	detector_image.setArray(np.array([[0.0, 4.0, 8.0, 32.0, 128.0]], dtype=np.float32), auto_window=False)
	detector_image.presentation_mode = "digital"
	detector_image.presentation_invert = False
	detector_image.presentation_gamma = 1.0
	detector_image.presentation_contrast = 1.0
	detector_image.presentation_window_center = 16.0
	detector_image.presentation_window_width = 32.0

	base = detector_image.get_presented_array()
	detector_image.presentation_exposure_fusion_enabled = True
	detector_image.presentation_exposure_fusion_profile = "balanced"
	detector_image.presentation_exposure_fusion_strength = 1.0
	fused = detector_image.get_presented_array()

	assert fused.dtype == np.float32
	assert fused.shape == base.shape
	assert float(np.min(fused)) >= 0.0
	assert float(np.max(fused)) <= 1.0
	assert not np.allclose(fused, base)


def test_detector_image_exposure_fusion_profiles_produce_distinct_results():
	"""Use profile selection to change the presentation character of exposure fusion."""
	detector_image = DetectorImage()
	detector_image.setArray(np.array([[0.0, 3.0, 9.0, 24.0, 80.0, 200.0]], dtype=np.float32), auto_window=False)
	detector_image.presentation_mode = "digital"
	detector_image.presentation_invert = False
	detector_image.presentation_gamma = 1.0
	detector_image.presentation_contrast = 1.0
	detector_image.presentation_window_center = 20.0
	detector_image.presentation_window_width = 40.0
	detector_image.presentation_exposure_fusion_enabled = True
	detector_image.presentation_exposure_fusion_strength = 1.0

	detector_image.presentation_exposure_fusion_profile = "soft_tissue"
	soft_tissue = detector_image.get_presented_array()
	detector_image.presentation_exposure_fusion_profile = "bone_preserving"
	bone_preserving = detector_image.get_presented_array()

	assert soft_tissue.dtype == np.float32
	assert bone_preserving.dtype == np.float32
	assert soft_tissue.shape == bone_preserving.shape
	assert not np.allclose(soft_tissue, bone_preserving)


def test_detector_image_auto_window_uses_two_sided_robust_percentiles():
	"""Use both lower and upper robust percentiles when computing one automatic display window."""
	detector_image = DetectorImage()
	detector_image.setArray(np.array([[0.0, 1.0, 2.0, 100.0]], dtype=np.float32), auto_window=False)
	detector_image.presentation_robust_low_percentile = 25.0
	detector_image.presentation_robust_percentile = 75.0

	vmin, vmax = detector_image.auto_window_range()

	assert np.isclose(vmin, 0.75)
	assert np.isclose(vmax, 26.5)


def test_detector_image_transfer_curve_preview_data_uses_presented_input_histogram():
	"""Build one normalized histogram from the pre-curve presented image and expose curve points."""
	detector_image = DetectorImage()
	detector_image.setArray(np.array([[0.0, 1.0, 2.0, 3.0]], dtype=np.float32), auto_window=False)
	detector_image.presentation_mode = "raw"
	detector_image.presentation_window_center = 1.5
	detector_image.presentation_window_width = 3.0
	detector_image.set_transfer_points_pct([(0.0, 10.0), (50.0, 90.0), (100.0, 100.0)])

	preview = detector_image.transfer_curve_preview_data(histogram_bins=4)

	assert preview["histogram"].shape == (8,)
	assert np.isclose(float(np.max(preview["histogram"])), 1.0)
	assert np.allclose(preview["curve_x"], [0.0, 0.5, 1.0], atol=1e-6)
	assert np.allclose(preview["curve_y"], [0.1, 0.9, 1.0], atol=1e-6)


def test_detector_image_transfer_curve_preview_data_ignores_zero_background_when_possible():
	"""Skip zero-valued background samples so the preview histogram shows useful occupied bins."""
	detector_image = DetectorImage()
	detector_image.setArray(np.array([[0.0, 0.0, 0.0, 1.0, 2.0, 3.0]], dtype=np.float32), auto_window=False)
	detector_image.presentation_mode = "raw"
	detector_image.presentation_window_center = 1.5
	detector_image.presentation_window_width = 3.0

	preview = detector_image.transfer_curve_preview_data(histogram_bins=8, ignore_zero_values=True)

	assert preview["histogram"].shape == (8,)
	assert np.isclose(preview["histogram"][0], 0.0)
	assert np.count_nonzero(preview["histogram"]) >= 2


def test_virtual_xray_scene_sources_use_active_motion_frame_by_default():
	"""Use only the active `Motion` frame unless the expansion mode requests all frames."""
	virtual_xray = VirtualXRay()
	parent_transform = _translated_transform(10.0, 0.0, 0.0)
	virtual_xray.addChild(parent_transform)

	motion = Motion([
		Motion.FrameVal(0, _translated_transform(1.0, 2.0, 3.0)),
		Motion.FrameVal(0, _translated_transform(100.0, 200.0, 300.0)),
	], parent=parent_transform)
	parent_transform.addChild(motion)
	motion.setKey(1)

	child_transform = _translated_transform(0.5, 0.0, 0.0)
	motion.addChild(child_transform)

	mesh = Mesh(parent=child_transform)
	child_transform.addChild(mesh)
	mesh.addVertex(0.0, 0.0, 0.0)
	mesh.addVertex(1.0, 0.0, 0.0)
	mesh.addVertex(0.0, 1.0, 0.0)
	mesh.addFace([0, 1, 2])

	volume = Volumetric(parent=child_transform)
	child_transform.addChild(volume)
	volume.m_volume = np.zeros((1, 1, 1), dtype=np.float32)
	volume.shape = volume.m_volume.shape
	volume.metadata = volume._build_metadata_for_grid(
		np.zeros(3), np.eye(3), np.ones(3), volume.m_volume.shape,
	)

	sources = virtual_xray.scene_sources()
	mesh_sources = [source for source in sources if hasattr(source, "mesh") and source.mesh is mesh]
	volume_sources = [source for source in sources if hasattr(source, "volumetric") and source.volumetric is volume]

	assert len(mesh_sources) == 1
	assert len(volume_sources) == 1
	expected = np.eye(4, dtype=np.float32)
	expected[:3, 3] = [110.5, 200.0, 300.0]
	assert np.allclose(mesh_sources[0].global_transform, expected, atol=1e-6)
	assert np.allclose(volume_sources[0].global_transform, expected, atol=1e-6)


def test_virtual_xray_scene_sources_expand_all_frames_when_requested():
	"""Expand one `Motion` subtree into separate source instances for all frames."""
	virtual_xray = VirtualXRay()
	virtual_xray.motion_frame_mode = "all"
	parent_transform = _translated_transform(10.0, 0.0, 0.0)
	virtual_xray.addChild(parent_transform)

	motion = Motion([
		Motion.FrameVal(0, _translated_transform(1.0, 2.0, 3.0)),
		Motion.FrameVal(0, _translated_transform(100.0, 200.0, 300.0)),
	], parent=parent_transform)
	parent_transform.addChild(motion)
	motion.setKey(1)

	child_transform = _translated_transform(0.5, 0.0, 0.0)
	motion.addChild(child_transform)

	mesh = Mesh(parent=child_transform)
	child_transform.addChild(mesh)
	mesh.addVertex(0.0, 0.0, 0.0)
	mesh.addVertex(1.0, 0.0, 0.0)
	mesh.addVertex(0.0, 1.0, 0.0)
	mesh.addFace([0, 1, 2])

	sources = virtual_xray.scene_sources()
	mesh_sources = [source for source in sources if hasattr(source, "mesh") and source.mesh is mesh]

	assert len(mesh_sources) == 2
	assert [source.projection_label for source in mesh_sources] == [
		"Mesh [frame 000]",
		"Mesh [frame 001]",
	]

	expected0 = np.eye(4, dtype=np.float32)
	expected0[:3, 3] = [11.5, 2.0, 3.0]
	expected1 = np.eye(4, dtype=np.float32)
	expected1[:3, 3] = [110.5, 200.0, 300.0]
	assert np.allclose(mesh_sources[0].global_transform, expected0, atol=1e-6)
	assert np.allclose(mesh_sources[1].global_transform, expected1, atol=1e-6)
	capture = virtual_xray.project_capture(return_stats=True)
	assert [entry.source_index for entry in capture.source_projections] == [0, 1]
	assert [entry.label for entry in capture.source_projections] == [
		"Mesh [frame 000]", "Mesh [frame 001]",
	]
	assert [entry["source_index"] for entry in capture.stats.per_source_stats] == [0, 1]
	assert np.array_equal(capture.line_integral_image, sum(
		(entry.line_integral_image for entry in capture.source_projections),
		np.zeros_like(capture.line_integral_image),
	))


def test_virtual_xray_scene_source_groups_expand_single_motion_into_all_frames():
	"""Build one source group per frame when the subtree contains a single `Motion`."""
	virtual_xray = VirtualXRay()
	parent_transform = _translated_transform(10.0, 0.0, 0.0)
	virtual_xray.addChild(parent_transform)

	motion = Motion([
		Motion.FrameVal(0, _translated_transform(1.0, 2.0, 3.0)),
		Motion.FrameVal(0, _translated_transform(4.0, 5.0, 6.0)),
	], parent=parent_transform)
	parent_transform.addChild(motion)
	motion.setKey(1)

	child_transform = _translated_transform(0.5, 0.0, 0.0)
	motion.addChild(child_transform)

	mesh = Mesh(parent=child_transform)
	child_transform.addChild(mesh)
	mesh.addVertex(0.0, 0.0, 0.0)
	mesh.addVertex(1.0, 0.0, 0.0)
	mesh.addVertex(0.0, 1.0, 0.0)
	mesh.addFace([0, 1, 2])

	groups = virtual_xray.scene_source_groups()

	assert [group["frame_index"] for group in groups] == [0, 1]
	assert [group["label"] for group in groups] == ["frame_000", "frame_001"]

	frame0_mesh_source = next(source for source in groups[0]["sources"] if hasattr(source, "mesh") and source.mesh is mesh)
	frame1_mesh_source = next(source for source in groups[1]["sources"] if hasattr(source, "mesh") and source.mesh is mesh)

	expected0 = np.eye(4, dtype=np.float32)
	expected0[:3, 3] = [11.5, 2.0, 3.0]
	expected1 = np.eye(4, dtype=np.float32)
	expected1[:3, 3] = [14.5, 5.0, 6.0]

	assert np.allclose(frame0_mesh_source.global_transform, expected0, atol=1e-6)
	assert np.allclose(frame1_mesh_source.global_transform, expected1, atol=1e-6)
