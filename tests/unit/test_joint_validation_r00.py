"""Isolated focused joint-validation regressions for the R00a review correction."""

import numpy as np
import pytest

from dpVision import Volumetric
from dpVision.volumeGeometry import GeometryError, RegularGridGeometry
from plugins.virtRTG.dev import diagnostic_1210_joint_validation_r00a as diag
from plugins.virtRTG.xray.xraySource import VolumetricXRaySource


@pytest.fixture
def isolated_joint_output(monkeypatch, tmp_path):
	"""Give every output-producing test fresh fixtures and a private directory."""
	monkeypatch.setattr(diag, "OUT", tmp_path)
	diag.write_nrrd(tmp_path / "joint_asymmetric_g1.nrrd")
	return tmp_path


def test_joint_fixture_declared_geometry_and_asymmetric_values_are_discriminating():
	"""Exact fixture metadata independently defines storage values and voxel centers."""
	values = diag.asymmetric_values()
	assert values.shape == diag.SHAPE_ZYX
	assert values.dtype == np.int16
	assert int(values[0, 0, 0]) == -1000
	assert int(values[4, 5, 6]) == -769
	assert len({int(values[z, y, x]) for x, y, z in ((0, 0, 0), (6, 5, 4), (4, 1, 3))}) == 3
	index_xyz = np.array([4.0, 1.0, 3.0])
	expected = diag.ORIGIN_XYZ + diag.DIRECTION_XYZ @ (diag.SPACING_XYZ * index_xyz)
	assert np.array_equal(diag.independent_voxel_center(index_xyz), expected)
	assert diag.ATOL_MM == 0.001


def test_unsupported_sheared_grid_is_rejected_before_transport():
	"""The accepted X-ray G1 source boundary fails closed for a shear."""
	values = diag.asymmetric_values()
	geometry_matrix = diag.DIRECTION_XYZ @ np.diag(diag.SPACING_XYZ)
	geometry_matrix[:, 1] += 0.2 * geometry_matrix[:, 0]
	volume = Volumetric()
	volume.m_volume = values
	volume.shape = values.shape
	volume.replace_geometry(RegularGridGeometry(values.shape, diag.ORIGIN_XYZ, geometry_matrix))
	with pytest.raises(GeometryError, match="requires an explicit regular orthogonal G1 affine"):
		VolumetricXRaySource(volume)


def test_joint_hybrid_projections_match_independent_references(isolated_joint_output):
	"""Cone/parallel paths use declared geometry, Siddon, and analytical box maps."""
	assert isolated_joint_output.is_dir()
	results = diag.run_j02()
	for mode, case in results["cases"].items():
		assert case["expected_pixel_classes"]["volume_only_count"] > 0
		assert case["expected_pixel_classes"]["mesh_only_count"] > 0
		assert case["expected_pixel_classes"]["unique_geometric_volume_path_lengths_count"] >= (3 if mode == "cone" else 2)
		assert case["expected_pixel_classes"]["unique_volume_integral_values_count"] > 2
		assert case["negative_control_reversed_x_axis_max_difference"] > 1e-4
		assert case["line_integral_units"] == "dimensionless (mm^-1 * mm)"
		for comparison in case["metrics"].values():
			assert comparison["max_absolute_error"] <= diag.ATOL_INTEGRAL
			assert comparison["pixels_over_1e-5"] == 0
			assert comparison["nonfinite_actual"] == 0


def test_joint_transform_invariance_and_noncommuting_parent_order(isolated_joint_output):
	"""Live motion, independent pose references, and the corrected J03c baseline hold."""
	results = diag.run_j03()
	for cases in results["cases"].values():
		assert cases["j03a"]["volume_max_change"] > 1e-4
		assert cases["j03a"]["stationary_mesh_max_change"] <= diag.ATOL_INTEGRAL
		assert cases["j03b"]["alternative_wrong_order_max_difference"] > 1e-3
		assert cases["j03c"]["comparison_baseline"] == "J03b parent-frame maps (not initial identity maps)"
		assert max(metric["max_absolute_error"] for metric in cases["j03c"]["invariance_metrics"].values()) <= diag.ATOL_INTEGRAL


def test_joint_source_selection_and_scene_detector_persistence(isolated_joint_output):
	"""Source toggles and supported persistence paths retain their contracts."""
	results = diag.run_j04_j05()
	assert results["j04"]["disabled_source_retained_in_hierarchy"]
	assert results["j04"]["reenabled_recovery_exact"]
	assert results["j04"]["disabled_volume_missing_source_max_difference"] > 1e-4
	assert results["j05a"]["restored_volume_values_exact"]
	assert results["j05a"]["restored_mesh_vertices_exact"]
	assert results["j05a"]["restored_settings_semantically_equal"]
	assert results["j05b"]["lossless_arrays_exact_values_shapes_dtypes"]
	assert results["j05b"]["semantic_metadata_equal"]
	transformed = diag.run_j04_j05_transformed_hybrid()
	assert transformed["j04_transformed_hybrid_roundtrip"]["both_sources_enabled"]
	assert transformed["j04_transformed_hybrid_roundtrip"]["negative_control_missing_parent_transform_max_difference"] > 1e-4
	assert transformed["j05_two_source_npz"]["source_attribution_indices"] == [0, 1]
	assert transformed["j05_two_source_npz"]["second_projection_max_change"] > 1e-4
