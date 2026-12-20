"""Focused 1.20.0 R00 material-composition production-path evidence."""

from dpVision import Volumetric
from dpVision.parser import Parser
from plugins.virtRTG.dev.diagnostic_1200_material_composition import run
from plugins.virtRTG.sceneFormat import load_virtual_xray_scene, save_virtual_xray_scene
from plugins.virtRTG.virtualXRay import VirtualXRay
from plugins.virtRTG.xray.xraySource import (
	XRayMaterialResponseConfig,
	get_xray_material_response_config,
	set_xray_material_response_config,
)


def test_siddon_capture_adds_sources_without_spatial_replacement():
	"""Spatially disjoint and coincident equal-path sources have the same total."""
	result = run()
	assert result["M01_detector_overlap"]["disjoint_support_total"] == 4.0
	assert result["M01_detector_overlap"]["coincident_support_total"] == 4.0
	assert result["M03_nested_material"]["production_additive_total"] == 6.0
	assert result["M03_nested_material"]["exclusive_replacement_reference"] == 5.0
	assert result["M05_hard_windows"]["shared_boundary_is_included_in_both"] is True
	assert result["M05_hard_windows"]["partition_of_unity"] is False


def test_disabled_source_and_material_response_survive_scene_roundtrip(tmp_path):
	"""Persist projection enablement separately from source material settings."""
	scene = VirtualXRay()
	volume = Volumetric()
	volume.label = "duplicate-source"
	Parser.set_source_reference(volume, {"kind": "file", "path": str(tmp_path / "source.nrrd")})
	volume.xray_source_enabled = False
	volume.xray_scalar_scale = 1.25
	volume.xray_scalar_bias = -20.0
	volume.xray_attenuation_multiplier = 0.75
	set_xray_material_response_config(volume, XRayMaterialResponseConfig(
		enabled=True, window_center=400.0, window_width=800.0,
		window_mode="sigmoid", window_softness=35.0,
	))
	scene.addChild(volume)
	path = tmp_path / "material_composition.vxrscene.xml"
	save_virtual_xray_scene(scene, path)
	loaded = load_virtual_xray_scene(path)
	loaded_volume = loaded.children()[0]
	assert loaded_volume.xray_source_enabled is False
	assert loaded_volume.xray_scalar_scale == 1.25
	assert loaded_volume.xray_scalar_bias == -20.0
	assert loaded_volume.xray_attenuation_multiplier == 0.75
	assert get_xray_material_response_config(loaded_volume).to_mapping() == \
		get_xray_material_response_config(volume).to_mapping()
