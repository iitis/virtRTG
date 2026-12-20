"""Focused regressions for the bounded 1.20.0 R00a diagnostics."""

from plugins.virtRTG.dev.diagnostic_1200_r00a_precomposed import m07, m08, m09, m10, m11


def test_precomposed_cavity_and_additive_cases_have_distinct_references():
	"""A zero-attenuation cavity removes background only in a precomposed field."""
	rows = m07()
	assert len(rows) == 4
	for row in rows:
		assert abs(row["precomposed"] - row["analytic_replacement"]) < 1e-5
		assert abs(row["analytic_additive"] - row["analytic_replacement"] - 0.04) < 1e-12
		for value in row["cavity_plus_mesh_by_backend"].values():
			assert abs(value["cavity_mesh"] - row["analytic_replacement"]) < 1e-5
			assert abs(value["additive"] - row["analytic_additive"]) < 1e-5


def test_multpixel_maps_match_independent_ray_box_references():
	"""Raw maps A through D agree with aligned box and voxel path integrals."""
	_, errors = m08()
	assert set(errors) == {"A", "B", "C", "D"}
	assert all(item["max_abs"] < 1e-5 for item in errors.values())


def test_duplicate_representations_and_offsets_remain_additive():
	"""Combined captures equal the sum of source maps at each tested offset."""
	rows, _ = m09()
	assert [row["mesh_dx_mm"] for row in rows] == [0.0, 0.25, 1.0]
	assert all(row["combined_additive_error"]["max_abs"] < 1e-5 for row in rows)


def test_interpolation_is_reported_against_siddon_without_equivalence_claim():
	"""Nearest, linear and cubic sampled maps are compared to Siddon explicitly."""
	result = m10()
	assert set(result["sampling"]) == {"nearest", "linear", "cubic"}


def test_weighted_sources_are_additive_without_automatic_normalization():
	"""Weights summing above one remain an explicit greater-than-single control."""
	rows = m11()
	assert [row["sum"] for row in rows] == [1.0, 1.0, 1.5]
	assert rows[-1]["line_integral"] > rows[0]["line_integral"]
