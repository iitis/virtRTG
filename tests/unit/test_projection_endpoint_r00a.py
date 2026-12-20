"""Discriminating R00a regressions for bounded X-ray ray intervals."""

from __future__ import annotations

import numpy as np

from plugins.virtRTG.xray.xrayComponents import FocalSpotSamples, XRayCollimator, XRayTube
from plugins.virtRTG.xray.xrayProjection import (
	RectangularBeamGeometry,
	XRayPhysicsModel,
	XRayProjectionConfig,
	XRayProjectionGeometry,
	XRayProjector,
)
from plugins.virtRTG.xray.xrayTransport import XRayTransportModel


class BoxSource:
	"""Constant-mu axis-aligned box source with optional rigid placement."""

	def __init__(self, lower=(-40, -40, 95), upper=(40, 40, 105), mu=0.5, transform=None):
		self.lower = np.asarray(lower, dtype=np.float64)
		self.upper = np.asarray(upper, dtype=np.float64)
		self.mu = float(mu)
		self.transform = np.eye(4) if transform is None else np.asarray(transform, dtype=np.float64)
		self.inverse = np.linalg.inv(self.transform)

	def bounds_world(self):
		corners = np.array([
			[x, y, z, 1.0]
			for x in (self.lower[0], self.upper[0])
			for y in (self.lower[1], self.upper[1])
			for z in (self.lower[2], self.upper[2])
		], dtype=np.float64)
		world = (self.transform @ corners.T).T[:, :3]
		return world.min(axis=0).astype(np.float32), world.max(axis=0).astype(np.float32)

	def sample_attenuation_world(self, points_world, physics_model):
		points = np.asarray(points_world, dtype=np.float64)
		local = (self.inverse @ np.column_stack((points, np.ones(len(points)))).T).T[:, :3]
		inside = np.all((local >= self.lower) & (local <= self.upper), axis=1)
		return np.where(inside, self.mu, 0.0).astype(np.float32)

	def uses_direct_integral(self):
		return False

	def resolve_physics_model(self, physics_model):
		return physics_model


def _cone_geometry(source=(0, 0, 0), shape=(3, 3), detector=(-20, -20, 100),
				   u=(20, 0, 0), v=(0, 20, 0), **kwargs):
	return XRayProjectionGeometry(
		detector_origin_ref=detector,
		detector_u_ref=u,
		detector_v_ref=v,
		detector_shape_hw=shape,
		source_position_ref=source,
		step_mm=0.25,
		**kwargs,
	)


def _capture_intervals(monkeypatch, geometry, sources, *, tube=None, collimator=None, reference_transform=None):
	seen = {}
	original = XRayTransportModel.integrate

	def observe(self, **kwargs):
		seen.update({
			name: np.asarray(kwargs[name]).copy()
			for name in ("ray_origins", "ray_directions", "t_starts", "t_ends", "hit_mask", "hit_indices")
		})
		return original(self, **kwargs)

	monkeypatch.setattr(XRayTransportModel, "integrate", observe)
	physics = XRayPhysicsModel(output_mode="integral", mu_air=0.0, mu_water=1.0,
							hounsfield_air=-1000.0, material_response_mode="linear")
	capture = XRayProjector(sources).project_capture(XRayProjectionConfig(
		geometry, physics, tube_model=tube, collimator_model=collimator,
		reference_transform=np.eye(4, dtype=np.float32) if reference_transform is None else reference_transform,
	))
	return seen, capture


def test_off_axis_detector_crossing_uses_binding_per_pixel_endpoints(monkeypatch):
	"""Multiple active crossing rays match float64 chords and reject central SID."""
	from plugins.virtRTG.dev.diagnostic_116_a3_01_reference import bounded_box_interval

	geometry = _cone_geometry()
	source = BoxSource()
	seen, _ = _capture_intervals(monkeypatch, geometry, [source])
	assert seen["hit_mask"].all()
	assert seen["hit_indices"].tolist() == list(range(9))
	expected = []
	for origin, direction, end in zip(seen["ray_origins"], seen["ray_directions"], seen["t_ends"]):
		detector = np.asarray(origin, dtype=np.float64) + np.asarray(direction, dtype=np.float64) * float(
			np.linalg.norm(np.asarray(geometry.detector_origin_ref) +
						   np.asarray(geometry.detector_u_ref) * (len(expected) % 3) +
						   np.asarray(geometry.detector_v_ref) * (len(expected) // 3) - origin)
		)
		_, interval = bounded_box_interval(origin, detector, source.lower, source.upper)
		assert interval is not None
		expected.append(interval)
		assert np.allclose([seen["t_starts"][len(expected)-1], end], interval, atol=2e-4)
	assert np.ptp(seen["t_ends"]) > 3.0
	central_sid = float(np.linalg.norm(np.asarray(geometry.detector_origin_ref) + np.asarray(geometry.detector_u_ref) +
									 np.asarray(geometry.detector_v_ref) - np.asarray(geometry.source_position_ref)))
	assert np.any(np.abs(seen["t_ends"] - np.minimum(seen["t_ends"], central_sid)) > 1e-3)
	# A detector-plane crossing object makes the upper bound itself binding.
	assert np.allclose(seen["t_ends"].reshape(3, 3), np.linalg.norm(
		(np.asarray(geometry.detector_origin_ref)[None, None, :] +
		 np.arange(3)[None, :, None] * np.asarray(geometry.detector_u_ref)[None, None, :] +
		 np.arange(3)[:, None, None] * np.asarray(geometry.detector_v_ref)[None, None, :]) -
		 np.asarray(geometry.source_position_ref), axis=2), atol=2e-4)


def test_effective_runtime_focal_point_controls_both_interval_bounds(monkeypatch):
	"""A detector-crossing box uses the override for entry and detector endpoints."""
	from plugins.virtRTG.dev.diagnostic_116_a3_01_reference import bounded_box_interval

	geometry = _cone_geometry(source=(0, 0, 0), shape=(1, 1), detector=(30, 0, 100), u=(1, 0, 0), v=(0, 1, 0))
	box = BoxSource(lower=(-50, -50, 95), upper=(50, 50, 105))
	effective = np.array([15.0, 0.0, 0.0])
	tube = XRayTube(FocalSpotSamples.point(effective, "virtual_xray_ref_mm"))
	seen, _ = _capture_intervals(monkeypatch, geometry, [box], tube=tube)
	detector = np.asarray(geometry.detector_origin_ref, dtype=np.float64)
	_, expected = bounded_box_interval(effective, detector, box.lower, box.upper)
	_, legacy = bounded_box_interval(geometry.source_position_ref, detector, box.lower, box.upper)
	assert expected is not None and legacy is not None
	assert np.allclose([seen["t_starts"][0], seen["t_ends"][0]], expected, atol=2e-4)
	assert not np.allclose(expected, legacy, atol=1e-3)
	assert seen["hit_mask"].tolist() == [True]


def test_depth_windows_straddle_detector_endpoint_for_ray_and_planar_modes(monkeypatch):
	"""Both depth-window forms are intersected after the physical endpoint."""
	for mode in ("ray", "planar"):
		kwargs = {"depth_window_mode": mode, "depth_window_mm": (95.0, 105.0)}
		if mode == "planar":
			kwargs.update(depth_window_origin_ref=(0, 0, 0), depth_window_axis_ref=(0, 0, 1))
		geometry = _cone_geometry(**kwargs)
		seen, _ = _capture_intervals(monkeypatch, geometry, [BoxSource()])
		assert seen["hit_mask"].all()
		assert np.all(seen["t_ends"] <= np.linalg.norm(
			(np.asarray(geometry.detector_origin_ref)[None, :] +
			 np.tile(np.arange(3), 3)[:, None] * np.asarray(geometry.detector_u_ref)[None, :] +
			 np.repeat(np.arange(3), 3)[:, None] * np.asarray(geometry.detector_v_ref)[None, :]), axis=1) + 2e-4)
		assert np.all(seen["t_ends"] > 95.0)


def test_collimation_mask_and_endpoint_clipping_are_both_applied(monkeypatch):
	"""Exposure filtering stays active while selected crossing rays end at D."""
	geometry = _cone_geometry()
	beam = RectangularBeamGeometry((0, 0, 1), (1, 0, 0), (0, 1, 0), 3.5, 3.5, 100.0)
	collimator = XRayCollimator(beam_geometry=beam, enabled=True)
	seen, capture = _capture_intervals(monkeypatch, geometry, [BoxSource()], collimator=collimator)
	assert capture.exposure_mask.any() and not capture.exposure_mask.all()
	assert np.array_equal(seen["hit_mask"].reshape(3, 3), capture.exposure_mask)
	assert np.all(seen["t_ends"][seen["hit_mask"]] <= np.linalg.norm(
		(np.asarray(geometry.detector_origin_ref)[None, :] +
		 np.tile(np.arange(3), 3)[:, None] * np.asarray(geometry.detector_u_ref)[None, :] +
		 np.repeat(np.arange(3), 3)[:, None] * np.asarray(geometry.detector_v_ref)[None, :]), axis=1)[seen["hit_mask"]] + 2e-4)


def test_joint_rigid_reexpression_preserves_prepared_intervals(monkeypatch):
	"""A joint quarter-turn and translation preserves ray interval parameters."""
	geometry = _cone_geometry()
	rotation = np.array([[0, -1, 0], [1, 0, 0], [0, 0, 1]], dtype=np.float32)
	transform = np.eye(4, dtype=np.float32)
	transform[:3, :3] = rotation
	transform[:3, 3] = [120, -40, 25]
	base, _ = _capture_intervals(monkeypatch, geometry, [BoxSource()])
	placed, _ = _capture_intervals(monkeypatch, geometry, [BoxSource(transform=transform)], reference_transform=transform)
	assert np.array_equal(base["hit_mask"], placed["hit_mask"])
	assert np.allclose(base["t_starts"], placed["t_starts"], atol=2e-4)
	assert np.allclose(base["t_ends"], placed["t_ends"], atol=2e-4)


def test_multiple_sources_can_extend_scene_bounds_past_detector_without_extending_rays(monkeypatch):
	"""Shared intervals stop at D even when another source broadens the scene AABB."""
	geometry = _cone_geometry(shape=(1, 1), detector=(0, 0, 100), u=(1, 0, 0), v=(0, 1, 0))
	front = BoxSource(lower=(-40, -40, 95), upper=(40, 40, 105), mu=0.5)
	back = BoxSource(lower=(-40, -40, 110), upper=(40, 40, 120), mu=0.75)
	assert XRayProjector([front, back]).scene_bounds_world()[1][2] > 100.0
	seen, capture = _capture_intervals(monkeypatch, geometry, [front, back])
	assert seen["hit_mask"].tolist() == [True]
	assert np.isclose(seen["t_starts"][0], 95.0)
	assert np.isclose(seen["t_ends"][0], 100.0)
	assert np.isclose(capture.source_projections[0].line_integral_image[0, 0], 2.5, atol=0.2)
	assert capture.source_projections[1].line_integral_image[0, 0] == 0.0


def test_parallel_half_ray_translation_and_opposite_direction_are_unchanged(monkeypatch):
	"""Parallel detector-origin half-rays preserve direction and translated chord."""
	def project(detector, direction, box, transform=None):
		geometry = XRayProjectionGeometry(
			detector_origin_ref=detector, detector_u_ref=(1, 0, 0), detector_v_ref=(0, 1, 0),
			detector_shape_hw=(1, 1), ray_direction_ref=direction, step_mm=0.25,
		)
		return _capture_intervals(monkeypatch, geometry, [box], reference_transform=transform)[0]

	base = project((0, 0, -1), (0, 0, 1), BoxSource(lower=(-1, -1, 0), upper=(1, 1, 2)))
	translation = np.eye(4, dtype=np.float32)
	translation[2, 3] = 100.0
	translated = project((0, 0, -1), (0, 0, 1),
					  BoxSource(lower=(-1, -1, 0), upper=(1, 1, 2), transform=translation), translation)
	opposite = project((0, 0, 3), (0, 0, -1), BoxSource(lower=(-1, -1, 0), upper=(1, 1, 2)))
	for intervals in (base, translated, opposite):
		assert intervals["hit_mask"].tolist() == [True]
		assert np.isclose(intervals["t_starts"][0], 1.0)
		assert np.isclose(intervals["t_ends"][0], 3.0)
