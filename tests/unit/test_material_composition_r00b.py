"""Focused checks for the bounded 1.20.0 R00b diagnostic references."""

import numpy as np

from plugins.virtRTG.dev.diagnostic_1200_r00b_reconstruction_equivalence import (
	ATOL,
	dense_cubic_reference_ray,
	linear_reference,
	metrics,
	piecewise_reference,
	run_m11,
)


def test_relative_errors_exclude_zero_and_near_zero_references():
	"""Undefined relative errors are separated from absolute zero-reference errors."""
	result = metrics(np.asarray([0.0, 2e-7, 0.1]), np.asarray([0.0, 5e-7, 0.1]))
	assert result["relative_error_samples"] == 1
	assert result["relative_reference_threshold"] == 1e-6
	assert result["zero_reference_absolute_error"]["count"] == 1
	assert result["near_zero_reference_absolute_error"]["count"] == 1
	assert result["max_relative_error"] == 0.0


def test_quarter_voxel_ray_crosses_linear_boundary_transition():
	"""The shifted x=-4.25 ray samples the trilinear transition region."""
	b, d = linear_reference(np.asarray([-4.25]), np.asarray([0.5]))
	assert np.isclose(b[0], 0.26, atol=ATOL, rtol=0.0)
	assert np.isclose(d[0], 0.22, atol=ATOL, rtol=0.0)
	assert np.isclose(d[0] - b[0], -0.04, atol=ATOL, rtol=0.0)
	assert np.isclose(piecewise_reference(np.asarray([-4.25]), np.asarray([0.5]))[0], 0.24)


def test_cubic_dense_reference_is_stable_on_selected_boundary_ray():
	"""Independent midpoint quadrature stabilizes for the selected cubic ray."""
	coarse = dense_cubic_reference_ray(-3.25, 0.5, 0.001)
	fine = dense_cubic_reference_ray(-3.25, 0.5, 0.0005)
	assert abs(coarse[0] - fine[0]) < 1e-7
	assert abs(coarse[1] - fine[1]) < 1e-7
	assert abs(fine[1] - fine[0]) > 1e-3


def test_m11_records_both_weighted_source_contributions():
	"""Each weighted source occurrence and the summed line integral match references."""
	rows = run_m11()
	assert [row["multipliers"] for row in rows] == [
		[0.25, 0.75], [0.5, 0.5], [0.75, 0.75]
	]
	for row in rows:
		assert np.allclose(
			row["source_occurrence_integrals"],
			row["source_occurrence_analytic_references"],
			atol=ATOL,
			rtol=0.0,
		)
		assert row["total_error"] <= ATOL
	assert np.isclose(rows[-1]["total_integral"], 0.18, atol=ATOL)
