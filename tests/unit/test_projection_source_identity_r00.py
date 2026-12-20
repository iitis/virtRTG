"""Source occurrence identity and bounded generic sampling regressions."""

import numpy as np

from plugins.virtRTG.xray.xrayProjection import (
	XRayPhysicsModel,
	XRayProjectionConfig,
	XRayProjectionGeometry,
	XRayProjector,
)


class _BoundedGenericSource:
	"""Sample a constant attenuation field over one declared world-space box."""

	def __init__(self, label, z_min, z_max, mu):
		self.projection_label = label
		self.z_min = float(z_min)
		self.z_max = float(z_max)
		self.mu = float(mu)

	def bounds_world(self):
		return np.array([-1.0, -1.0, self.z_min]), np.array([1.0, 1.0, self.z_max])

	def sample_attenuation_world(self, points_world, physics_model):
		inside = (points_world[:, 2] >= self.z_min) & (points_world[:, 2] <= self.z_max)
		return np.where(inside, self.mu, 0.0).astype(np.float32)

	def uses_direct_integral(self):
		return False

	def resolve_physics_model(self, physics_model):
		return physics_model


def _config(step_mm=0.7):
	geometry = XRayProjectionGeometry(
		detector_origin_ref=[0.0, 0.0, -1.0],
		detector_u_ref=[1.0, 0.0, 0.0],
		detector_v_ref=[0.0, 1.0, 0.0],
		detector_shape_hw=[1, 1],
		ray_direction_ref=[0.0, 0.0, 1.0],
		step_mm=step_mm,
	)
	return XRayProjectionConfig(geometry, XRayPhysicsModel(mu_air=0.0, mu_water=1.0))


def test_generic_contribution_is_independent_of_scene_bounds_and_source_order():
	"""Adding a zero source with wider bounds must not shift another source's marcher."""
	source = _BoundedGenericSource("same label", 0.2, 1.2, 0.5)
	zero = _BoundedGenericSource("same label", -0.4, 2.7, 0.0)
	config = _config(step_mm=0.5)
	standalone = XRayProjector([source]).project_capture(config, return_stats=True)
	combined = XRayProjector([source, zero]).project_capture(config, return_stats=True)
	reversed_capture = XRayProjector([zero, source]).project_capture(config, return_stats=True)
	assert np.array_equal(standalone.source_projections[0].line_integral_image, [[0.5]])
	assert np.array_equal(combined.source_projections[0].line_integral_image,
		standalone.source_projections[0].line_integral_image)
	assert np.array_equal(reversed_capture.source_projections[1].line_integral_image,
		standalone.source_projections[0].line_integral_image)
	assert np.array_equal(combined.line_integral_image,
		combined.source_projections[0].line_integral_image + combined.source_projections[1].line_integral_image)
	independent_sum64 = np.sum(np.stack([
		entry.line_integral_image.astype(np.float64) for entry in combined.source_projections
	]), axis=0, dtype=np.float64)
	assert np.allclose(combined.line_integral_image.astype(np.float64), independent_sum64, rtol=1e-7, atol=1e-7)
	assert [entry.source_index for entry in combined.source_projections] == [0, 1]
	assert [entry["source_index"] for entry in combined.stats.per_source_stats] == [0, 1]
	assert [entry["label"] for entry in combined.stats.per_source_stats] == ["same label", "same label"]


def test_repeated_generic_adapter_produces_separate_equal_occurrences():
	"""A repeated generic adapter remains additive and carries distinct occurrence indices."""
	source = _BoundedGenericSource("duplicate", 0.0, 2.0, 0.25)
	capture = XRayProjector([source, source]).project_capture(_config(step_mm=0.5))
	assert len(capture.source_projections) == 2
	assert [entry.source_index for entry in capture.source_projections] == [0, 1]
	assert [entry.label for entry in capture.source_projections] == ["duplicate", "duplicate"]
	assert np.array_equal(capture.source_projections[0].line_integral_image,
		capture.source_projections[1].line_integral_image)
	assert np.array_equal(capture.line_integral_image,
		capture.source_projections[0].line_integral_image + capture.source_projections[1].line_integral_image)


def test_off_detector_source_still_has_one_zero_work_statistic():
	"""An empty capture reports its source occurrence without stale diagnostics."""
	source = _BoundedGenericSource("off detector", 0.0, 2.0, 1.0)
	source.bounds_world = lambda: (np.array([10.0, 10.0, 0.0]), np.array([12.0, 12.0, 2.0]))
	capture = XRayProjector([source]).project_capture(_config(), return_stats=True)
	assert len(capture.stats.per_source_stats) == 1
	stat = capture.stats.per_source_stats[0]
	assert stat["source_index"] == 0
	assert stat["label"] == "off detector"
	assert stat["source_type"] == "_BoundedGenericSource"
	assert stat["work_count"] == 0
	assert "effective_backend" not in stat
	assert np.array_equal(capture.source_projections[0].line_integral_image, [[0.0]])
