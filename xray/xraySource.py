from __future__ import annotations

from abc import ABC, abstractmethod
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass, field, replace
import logging
import os
from time import perf_counter
from typing import Iterable, Sequence

import cv2
import numpy as np
import pydicom
from scipy.ndimage import map_coordinates, spline_filter

from dpVision import Mesh, Volumetric
from dpVision.volumeGeometry import GeometryError, GeometryKind, RegularGridGeometry, compose_intrinsic_affine

from .xrayHelpers import _normalize_vector, _transform_point, _transform_direction

_log = logging.getLogger(__name__)


@dataclass
class XRayMaterialResponseConfig:
	"""Describe one source-local material interpretation override."""

	enabled: bool = False
	mode: str = "linear"
	bone_threshold_hu: float | None = None
	bone_threshold_softness: float = 250.0
	window_center: float | None = None
	window_width: float | None = None
	window_mode: str = "hard"
	window_softness: float = 150.0

	@classmethod
	def from_mapping(cls, data):
		"""Build one config object from a plain mapping-like payload."""
		if data is None:
			return cls()
		return cls(
			enabled=bool(data.get("enabled", False)),
			mode=str(data.get("mode", "linear")).lower(),
			bone_threshold_hu=(
				None if data.get("bone_threshold_hu", None) is None
				else float(data.get("bone_threshold_hu"))
			),
			bone_threshold_softness=max(0.0, float(data.get("bone_threshold_softness", 250.0))),
			window_center=(
				None if data.get("window_center", None) is None
				else float(data.get("window_center"))
			),
			window_width=(
				None if data.get("window_width", None) is None
				else max(0.0, float(data.get("window_width")))
			),
			window_mode=str(data.get("window_mode", "hard")).lower(),
			window_softness=max(0.0, float(data.get("window_softness", 150.0))),
		)

	def normalized(self):
		"""Return one normalized copy with clamped numeric values."""
		return type(self).from_mapping({
			"enabled": self.enabled,
			"mode": self.mode,
			"bone_threshold_hu": self.bone_threshold_hu,
			"bone_threshold_softness": self.bone_threshold_softness,
			"window_center": self.window_center,
			"window_width": self.window_width,
			"window_mode": self.window_mode,
			"window_softness": self.window_softness,
		})

	def to_mapping(self):
		"""Return one JSON-ready mapping representation."""
		config = self.normalized()
		return {
			"enabled": bool(config.enabled),
			"mode": str(config.mode),
			"bone_threshold_hu": config.bone_threshold_hu,
			"bone_threshold_softness": float(config.bone_threshold_softness),
			"window_center": config.window_center,
			"window_width": config.window_width,
			"window_mode": str(config.window_mode),
			"window_softness": float(config.window_softness),
		}

	def apply_to_physics_model(self, physics_model):
		"""Return one physics model with this local material override applied."""
		if not self.enabled:
			return physics_model
		config = self.normalized()
		return replace(
			physics_model,
			material_response_mode=config.mode,
			bone_threshold_hu=config.bone_threshold_hu,
			bone_threshold_softness=config.bone_threshold_softness,
			material_window_center=config.window_center,
			material_window_width=config.window_width,
			material_window_mode=config.window_mode,
			material_window_softness=config.window_softness,
		)


def get_xray_material_response_config(source_object):
	"""Return one normalized per-source material-response config."""
	existing = getattr(source_object, "xray_material_response_config", None)
	if isinstance(existing, XRayMaterialResponseConfig):
		return existing.normalized()
	if isinstance(existing, dict):
		return XRayMaterialResponseConfig.from_mapping(existing).normalized()
	return XRayMaterialResponseConfig()


def set_xray_material_response_config(source_object, config):
	"""Persist one per-source material-response config."""
	config = (
		config.normalized()
		if isinstance(config, XRayMaterialResponseConfig)
		else XRayMaterialResponseConfig.from_mapping(config).normalized()
	)
	source_object.xray_material_response_config = config
	return config



def ensure_xray_source_config(source_object):
	"""Attach default per-object X-ray source settings to one scene object.

	The settings live directly on `Volumetric` and `Mesh` instances so that each
	object can be configured independently in the property panels and later read
	by `VirtualXRay` during scene assembly.
	"""
	if isinstance(source_object, Volumetric):
		defaults = {
			"xray_source_enabled": True,
			"xray_scalar_scale": 1.0,
			"xray_scalar_bias": 0.0,
			"xray_attenuation_multiplier": 1.0,
			"xray_interpolation_override": "default",
			"xray_fill_value_override_enabled": False,
			"xray_fill_value_override": 0.0,
			"xray_volume_backend": "sampling",
		}
	elif isinstance(source_object, Mesh):
		defaults = {
			"xray_source_enabled": True,
			"xray_scalar_scale": 1.0,
			"xray_scalar_bias": 0.0,
			"xray_attenuation_multiplier": 1.0,
			"xray_mesh_backend": "projected_intersection_list",
			"xray_mesh_mode": "solid",
			"xray_mesh_scalar_value": 1800.0,
			"xray_mesh_shell_thickness_mm": 1.0,
			"xray_projected_min_abs_cos": 0.0,
			"xray_debug_export_dir": None,
			"xray_debug_compare_analytic": True,
		}
	else:
		return source_object

	for attr_name, default_value in defaults.items():
		if not hasattr(source_object, attr_name):
			setattr(source_object, attr_name, default_value)
	set_xray_material_response_config(source_object, get_xray_material_response_config(source_object))
	return source_object

def normalize_projection_to_uint8(image, fixed_range=None, robust_percentile=99.5, invert=False):
	"""Normalize a projection image into an 8-bit grayscale image."""
	image = np.asarray(image, dtype=np.float32)
	finite_values = image[np.isfinite(image)]
	if finite_values.size == 0:
		return np.zeros(image.shape, dtype=np.uint8)

	if fixed_range is not None:
		vmin = float(fixed_range[0])
		vmax = float(fixed_range[1])
	else:
		vmin = float(np.min(finite_values))
		vmax = float(np.percentile(finite_values, float(robust_percentile)))
		if vmax <= vmin:
			vmax = float(np.max(finite_values))
		if vmax <= vmin:
			vmax = vmin + 1.0

	normalized = np.clip((image - vmin) / (vmax - vmin), 0.0, 1.0)
	if invert:
		normalized = 1.0 - normalized
	return np.ascontiguousarray(np.round(normalized * 255.0).astype(np.uint8))


def normalize_projection_to_uint16(image, fixed_range=None, robust_percentile=99.5, invert=False):
	"""Normalize a projection image into a 16-bit grayscale image."""
	image = np.asarray(image, dtype=np.float32)
	finite_values = image[np.isfinite(image)]
	if finite_values.size == 0:
		return np.zeros(image.shape, dtype=np.uint16)

	if fixed_range is not None:
		vmin = float(fixed_range[0])
		vmax = float(fixed_range[1])
	else:
		vmin = float(np.min(finite_values))
		vmax = float(np.percentile(finite_values, float(robust_percentile)))
		if vmax <= vmin:
			vmax = float(np.max(finite_values))
		if vmax <= vmin:
			vmax = vmin + 1.0

	normalized = np.clip((image - vmin) / (vmax - vmin), 0.0, 1.0)
	if invert:
		normalized = 1.0 - normalized
	return np.ascontiguousarray(np.round(normalized * 65535.0).astype(np.uint16))


def save_projection_png(image, file_path, fixed_range=None, robust_percentile=99.5, invert=False):
	"""Save a projection image as an 8-bit grayscale PNG."""
	image_u8 = normalize_projection_to_uint8(
		image=image,
		fixed_range=fixed_range,
		robust_percentile=robust_percentile,
		invert=invert,
	)
	if not cv2.imwrite(str(file_path), image_u8):
		raise IOError(f"Failed to save PNG projection to: {file_path}")
	return image_u8


def save_projection_tiff(image, file_path, mode="uint16", fixed_range=None, robust_percentile=99.5, invert=False):
	"""Save a projection image as TIFF in `uint16`, `float32` or `uint8` mode."""
	mode = str(mode).lower()
	if mode == "float32":
		image_out = np.asarray(image, dtype=np.float32)
	elif mode == "uint8":
		image_out = normalize_projection_to_uint8(
			image=image,
			fixed_range=fixed_range,
			robust_percentile=robust_percentile,
			invert=invert,
		)
	else:
		image_out = normalize_projection_to_uint16(
			image=image,
			fixed_range=fixed_range,
			robust_percentile=robust_percentile,
			invert=invert,
		)
	if not cv2.imwrite(str(file_path), image_out):
		raise IOError(f"Failed to save TIFF projection to: {file_path}")
	return image_out


def save_projection_dicom(image, file_path, patient_name="Anonymous", patient_id="XRAY001",
	                      study_description="Synthetic XRay", series_description="Projection",
	                      fixed_range=None, robust_percentile=99.5, invert=False):
	"""Save a projection image as a simple 16-bit DICOM Secondary Capture."""
	image_u16 = normalize_projection_to_uint16(
		image=image,
		fixed_range=fixed_range,
		robust_percentile=robust_percentile,
		invert=invert,
	)
	file_meta = pydicom.Dataset()
	file_meta.MediaStorageSOPClassUID = pydicom.uid.SecondaryCaptureImageStorage
	file_meta.MediaStorageSOPInstanceUID = pydicom.uid.generate_uid()
	file_meta.TransferSyntaxUID = pydicom.uid.ImplicitVRLittleEndian
	ds = pydicom.FileDataset(str(file_path), {}, file_meta=file_meta, preamble=b"\0" * 128)
	ds.is_implicit_VR = True
	ds.is_little_endian = True
	ds.SOPClassUID = pydicom.uid.SecondaryCaptureImageStorage
	ds.SOPInstanceUID = pydicom.uid.generate_uid()
	ds.StudyInstanceUID = pydicom.uid.generate_uid()
	ds.SeriesInstanceUID = pydicom.uid.generate_uid()
	ds.PatientName = patient_name
	ds.PatientID = patient_id
	ds.Modality = "OT"
	ds.StudyDescription = study_description
	ds.SeriesDescription = series_description
	ds.Rows, ds.Columns = image_u16.shape
	ds.SamplesPerPixel = 1
	ds.PhotometricInterpretation = "MONOCHROME2"
	ds.BitsAllocated = 16
	ds.BitsStored = 16
	ds.HighBit = 15
	ds.PixelRepresentation = 0
	ds.ImagesInAcquisition = 1
	ds.InstanceNumber = 1
	ds.RescaleIntercept = 0.0
	ds.RescaleSlope = 1.0
	ds.PixelData = image_u16.tobytes()
	ds.save_as(str(file_path))
	return image_u16


def _one_ray_per_triangle_hit(ray_origins, ray_directions, triangles_world, epsilon=1e-6):
	"""Möller-Trumbore intersection — one *distinct* ray per triangle, fully vectorised.

	Unlike `_rays_single_triangle_hit_distances` (many rays, one triangle), this
	function handles M ray-triangle pairs where every pair uses a different triangle.

	This is a project-local NumPy formulation of the classic Möller-Trumbore
	ray-triangle test, documented in `docs/THIRD_PARTY_ATTRIBUTION.md`.

	Args:
		ray_origins:     (M, 3) float32 world-space ray origins.
		ray_directions:  (M, 3) float32 unit-length ray directions.
		triangles_world: (M, 3, 3) float32 world-space triangle vertices.

	Returns:
		t_values: (M,) float32 — hit distance along the ray, or ``nan`` where
		          there is no valid intersection.
	"""
	ray_origins = np.asarray(ray_origins, dtype=np.float64)
	ray_directions = np.asarray(ray_directions, dtype=np.float64)
	triangles_world = np.asarray(triangles_world, dtype=np.float64)
	v0    = triangles_world[:, 0, :]             # (M, 3)
	edge1 = triangles_world[:, 1, :] - v0       # (M, 3)
	edge2 = triangles_world[:, 2, :] - v0       # (M, 3)
	pvec  = np.cross(ray_directions, edge2)      # (M, 3)
	det   = np.einsum("ij,ij->i", edge1, pvec)   # (M,)
	mask  = np.abs(det) > float(epsilon)
	# Replace near-zero det with 1 to avoid ZeroDivision — discarded by mask.
	safe_det = np.where(mask, det, np.float64(1.0))
	inv_det  = np.where(mask, np.float64(1.0) / safe_det, np.float64(0.0))
	tvec = ray_origins - v0                                            # (M, 3)
	u    = np.einsum("ij,ij->i", tvec, pvec) * inv_det                # (M,)
	mask &= (u >= -epsilon) & (u <= 1.0 + epsilon)
	qvec = np.cross(tvec, edge1)                                       # (M, 3)
	v    = np.einsum("ij,ij->i", ray_directions, qvec) * inv_det      # (M,)
	mask &= (v >= -epsilon) & ((u + v) <= 1.0 + epsilon)
	t    = np.einsum("ij,ij->i", edge2, qvec) * inv_det               # (M,)
	mask &= t >= -epsilon
	return np.where(mask, t, np.float64(np.nan)).astype(np.float64)


def _is_top_left_edge_2d(point_a, point_b):
	"""Return `True` when one directed 2D edge should be inclusive in top-left rasterization.

	The rule matches the standard top-left fill convention used by rasterizers so
	adjacent projected triangles do not both claim the same detector-edge pixel.
	"""
	dy = float(point_b[1] - point_a[1])
	dx = float(point_b[0] - point_a[0])
	return (dy > 0.0) or (abs(dy) <= 1e-8 and dx < 0.0)


def _build_triangle_bvh(triangles_world, max_leaf_size=8, progress_callback=None,
						progress_fraction=(0.0, 1.0)):
	"""Build one binary AABB tree over triangle geometry and return a compact node list.

	The data structure is a simple project-local BVH implementation over triangle
	centroids and bounding boxes, not an imported third-party code fragment.
	"""
	triangles_world = np.asarray(triangles_world, dtype=np.float64)
	if triangles_world.ndim != 3 or triangles_world.shape[1:] != (3, 3):
		raise ValueError("triangles_world must have shape (N, 3, 3).")

	triangle_count = triangles_world.shape[0]
	if triangle_count == 0:
		return []
	progress_start, progress_end = map(float, progress_fraction)
	progress_span = max(0.0, progress_end - progress_start)
	if progress_callback is not None:
		progress_callback(progress_start)
	last_progress_clock = perf_counter()
	max_node_count = max(1, 2 * int(np.ceil(triangle_count / max(1, max_leaf_size))) - 1)

	tri_mins = triangles_world.min(axis=1)
	tri_maxs = triangles_world.max(axis=1)
	tri_centroids = triangles_world.mean(axis=1)
	ordered_indices = []
	nodes = []

	def _build_node(triangle_indices):
		nonlocal last_progress_clock
		node_index = len(nodes)
		node_min = np.min(tri_mins[triangle_indices], axis=0)
		node_max = np.max(tri_maxs[triangle_indices], axis=0)
		node = {
			"bbox_min": node_min,
			"bbox_max": node_max,
			"left": -1,
			"right": -1,
			"start": -1,
			"count": 0,
		}
		nodes.append(node)
		if progress_callback is not None and perf_counter() - last_progress_clock >= 0.15:
			progress_callback(progress_start + progress_span * min(len(nodes) / max_node_count, 1.0))
			last_progress_clock = perf_counter()

		if len(triangle_indices) <= max_leaf_size:
			node["start"] = len(ordered_indices)
			node["count"] = int(len(triangle_indices))
			ordered_indices.extend(int(idx) for idx in triangle_indices)
			return node_index

		centroids = tri_centroids[triangle_indices]
		extent = np.ptp(centroids, axis=0)
		split_axis = int(np.argmax(extent))
		sort_order = np.argsort(centroids[:, split_axis], kind="mergesort")
		sorted_indices = triangle_indices[sort_order]
		mid = len(sorted_indices) // 2
		if mid <= 0 or mid >= len(sorted_indices):
			node["start"] = len(ordered_indices)
			node["count"] = int(len(triangle_indices))
			ordered_indices.extend(int(idx) for idx in triangle_indices)
			return node_index

		node["left"] = int(_build_node(sorted_indices[:mid]))
		node["right"] = int(_build_node(sorted_indices[mid:]))
		return node_index

	root_triangle_indices = np.arange(triangle_count, dtype=np.int32)
	_build_node(root_triangle_indices)
	ordered_indices = np.asarray(ordered_indices, dtype=np.int32)
	for node in nodes:
		if node["count"] > 0:
			node["indices"] = ordered_indices[node["start"]: node["start"] + node["count"]]
		else:
			node["indices"] = np.empty((0,), dtype=np.int32)
	if progress_callback is not None:
		progress_callback(progress_end)
	return nodes


def _ray_triangle_intersections_bvh(ray_origin, ray_direction, triangles_world, bvh_nodes, epsilon=1e-6,
										include_negative=False, return_indices=False):
	"""Return sorted ray-triangle hit distances by traversing one mesh BVH."""
	if not bvh_nodes:
		return (np.empty((0,), dtype=np.float64), np.empty((0,), dtype=np.int64)) if return_indices else np.empty((0,), dtype=np.float64)

	hit_values = []
	hit_indices = []
	stack = [0]
	while stack:
		node_index = stack.pop()
		node = bvh_nodes[node_index]
		if _ray_box_intersection(ray_origin, ray_direction, node["bbox_min"], node["bbox_max"]) is None:
			continue

		if node["count"] > 0:
			leaf_hits, leaf_local_indices = _ray_triangle_hit_distances(
				ray_origin=ray_origin,
				ray_direction=ray_direction,
				triangles_world=triangles_world[node["indices"]],
				epsilon=epsilon,
				include_negative=include_negative,
				return_indices=True,
			)
			if leaf_hits.size:
				hit_values.append(leaf_hits)
				hit_indices.append(node["indices"][leaf_local_indices])
			continue

		if node["right"] >= 0:
			stack.append(node["right"])
		if node["left"] >= 0:
			stack.append(node["left"])

	if not hit_values:
		return (np.empty((0,), dtype=np.float64), np.empty((0,), dtype=np.int64)) if return_indices else np.empty((0,), dtype=np.float64)
	values = np.concatenate(hit_values).astype(np.float64, copy=False)
	indices = np.concatenate(hit_indices).astype(np.int64, copy=False)
	order = np.argsort(values, kind="mergesort")
	return (values[order], indices[order]) if return_indices else values[order]


def _ray_box_intersection(ray_origin, ray_direction, box_min, box_max):
	"""Intersect one ray with an axis-aligned box and return the parametric interval.

	This uses the standard slab formulation for AABB intersection.
	"""
	ray_origin = np.asarray(ray_origin, dtype=np.float64)
	ray_direction = np.asarray(ray_direction, dtype=np.float64)
	box_min = np.asarray(box_min, dtype=np.float64)
	box_max = np.asarray(box_max, dtype=np.float64)

	t_min = -np.inf
	t_max = np.inf
	for axis_idx in range(3):
		direction_component = float(ray_direction[axis_idx])
		if abs(direction_component) <= 1e-8:
			if ray_origin[axis_idx] < box_min[axis_idx] or ray_origin[axis_idx] > box_max[axis_idx]:
				return None
			continue

		inv_dir = 1.0 / direction_component
		t0 = (box_min[axis_idx] - ray_origin[axis_idx]) * inv_dir
		t1 = (box_max[axis_idx] - ray_origin[axis_idx]) * inv_dir
		if t0 > t1:
			t0, t1 = t1, t0
		t_min = max(t_min, t0)
		t_max = min(t_max, t1)
		if t_max < t_min:
			return None

	return float(t_min), float(t_max)





def _ray_triangle_hit_distances(ray_origin, ray_direction, triangles_world, epsilon=1e-6,
								include_negative=False, return_indices=False):
	"""Return unsorted hit distances for one ray and many world-space triangles.

	The intersection core follows the same Möller-Trumbore formulation as
	`_one_ray_per_triangle_hit`, specialized for one ray against many triangles.
	"""
	triangles_world = np.asarray(triangles_world, dtype=np.float64)
	if triangles_world.ndim != 3 or triangles_world.shape[1:] != (3, 3):
		raise ValueError("triangles_world must have shape (N, 3, 3).")
	if triangles_world.shape[0] == 0:
		empty = np.empty((0,), dtype=np.float64)
		return (empty, np.empty((0,), dtype=np.int64)) if return_indices else empty

	v0 = triangles_world[:, 0, :]
	v1 = triangles_world[:, 1, :]
	v2 = triangles_world[:, 2, :]
	edge1 = v1 - v0
	edge2 = v2 - v0

	ray_direction = np.asarray(ray_direction, dtype=np.float64)
	ray_origin = np.asarray(ray_origin, dtype=np.float64)
	pvec = np.cross(np.broadcast_to(ray_direction, edge2.shape), edge2)
	det = np.einsum("ij,ij->i", edge1, pvec)
	hit_mask = np.abs(det) > float(epsilon)
	if not np.any(hit_mask):
		empty = np.empty((0,), dtype=np.float64)
		return (empty, np.empty((0,), dtype=np.int64)) if return_indices else empty

	inv_det = np.zeros_like(det, dtype=np.float64)
	inv_det[hit_mask] = 1.0 / det[hit_mask]
	tvec = np.asarray(ray_origin, dtype=np.float64)[np.newaxis, :] - v0
	u = np.einsum("ij,ij->i", tvec, pvec) * inv_det
	hit_mask &= (u >= -epsilon) & (u <= 1.0 + epsilon)
	if not np.any(hit_mask):
		empty = np.empty((0,), dtype=np.float64)
		return (empty, np.empty((0,), dtype=np.int64)) if return_indices else empty

	qvec = np.cross(tvec, edge1)
	v = np.einsum("j,ij->i", ray_direction, qvec) * inv_det
	hit_mask &= (v >= -epsilon) & ((u + v) <= 1.0 + epsilon)
	if not np.any(hit_mask):
		empty = np.empty((0,), dtype=np.float64)
		return (empty, np.empty((0,), dtype=np.int64)) if return_indices else empty

	t_values = np.einsum("ij,ij->i", edge2, qvec) * inv_det
	indices = np.flatnonzero(hit_mask).astype(np.int64, copy=False)
	t_values = t_values[hit_mask]
	if not include_negative:
		forward = t_values >= -epsilon
		t_values, indices = t_values[forward], indices[forward]
	if t_values.size == 0:
		empty = np.empty((0,), dtype=np.float64)
		return (empty, np.empty((0,), dtype=np.int64)) if return_indices else empty
	t_values = t_values.astype(np.float64, copy=False)
	return (t_values, indices) if return_indices else t_values


def _ray_triangle_intersections(ray_origin, ray_direction, triangles_world, epsilon=1e-6, include_negative=False):
	"""Return sorted ray-triangle hit distances for one ray and many world-space triangles."""
	return np.sort(_ray_triangle_hit_distances(
		ray_origin=ray_origin,
		ray_direction=ray_direction,
		triangles_world=triangles_world,
		epsilon=epsilon,
		include_negative=include_negative,
	))


def _crossing_tolerance(t_values):
	"""Return a scale-aware float64 distance tolerance independent of step_mm."""
	values = np.asarray(t_values, dtype=np.float64)
	if not values.size:
		return 0.0
	return max(1e-10, 64.0 * np.finfo(np.float64).eps * max(1.0, float(np.max(np.abs(values)))))


def _merge_surface_crossings(t_values, triangle_indices, face_normals, ray_direction,
								 return_ambiguous=False):
	"""Merge only numerically coincident, coplanar surface hits deterministically.

	Hits at ambiguous noncoplanar edges are represented by the most transverse
	face, with triangle index as a stable tie breaker. Distinct near surfaces are
	retained unless their separation is at float64 roundoff scale.
	"""
	t_values = np.asarray(t_values, dtype=np.float64)
	triangle_indices = np.asarray(triangle_indices, dtype=np.int64)
	if not t_values.size:
		return (t_values, triangle_indices, np.empty(0, dtype=bool)) if return_ambiguous else (t_values, triangle_indices)
	order = np.argsort(t_values, kind="mergesort")
	t_values, triangle_indices = t_values[order], triangle_indices[order]
	merged_t, merged_tri, ambiguous_clusters = [], [], []
	i = 0
	while i < t_values.size:
		j = i + 1
		tol = _crossing_tolerance(t_values[i:j])
		while j < t_values.size and abs(t_values[j] - t_values[i]) <= max(tol, _crossing_tolerance(t_values[i:j + 1])):
			j += 1
		candidates = triangle_indices[i:j]
		if candidates.size > 1:
			normals = np.asarray(face_normals[candidates], dtype=np.float64)
			dots = normals @ np.asarray(ray_direction, dtype=np.float64)
			dot_tolerance = 1e-7 * max(1.0, float(np.linalg.norm(ray_direction)))
			positive = np.any(dots > dot_tolerance)
			negative = np.any(dots < -dot_tolerance)
			# Face normals are stored as normalized float32 values; compare the
			# angular residual directly instead of subtracting nearly equal dot
			# products at a threshold below their representation precision.
			coplanar = np.all(np.linalg.norm(np.cross(normals, normals[0]), axis=1) <= 2e-6)
			ambiguous_clusters.append(
				(not coplanar) and (positive and negative or np.any(np.abs(dots) <= dot_tolerance))
			)
			if coplanar:
				chosen = int(candidates.min())
			else:
				chosen = int(candidates[np.lexsort((candidates, -np.abs(dots)))[0]])
			merged_t.append(float(np.mean(t_values[i:j], dtype=np.float64)))
		else:
			chosen = int(candidates[0])
			merged_t.append(float(t_values[i]))
			ambiguous_clusters.append(False)
		merged_tri.append(chosen)
		i = j
	merged = (np.asarray(merged_t, dtype=np.float64), np.asarray(merged_tri, dtype=np.int64))
	return (*merged, np.asarray(ambiguous_clusters, dtype=bool)) if return_ambiguous else merged


def _solid_intervals_from_crossings(t_values, face_dots):
	"""Reduce valid oriented crossings to positive-length interior intervals."""
	t_values = np.asarray(t_values, dtype=np.float64)
	face_dots = np.asarray(face_dots, dtype=np.float64)
	if not t_values.size:
		return np.empty((0, 2), dtype=np.float64)
	# Outward normals: negative dot enters, positive dot exits. An unresolved
	# leading exit is not evidence that an arbitrary odd hit set is a solid.
	inside = False
	entry = None
	intervals = []
	for t_value, dot in zip(t_values, face_dots):
		if abs(float(dot)) <= 1e-12:
			continue
		if dot < 0.0:
			if not inside:
				entry, inside = float(t_value), True
		elif inside:
			if float(t_value) > entry:
				intervals.append((entry, float(t_value)))
			entry, inside = None, False
	return np.asarray(intervals, dtype=np.float64).reshape((-1, 2))


def _vertex_ambiguous_crossing_mask(ray_origin, ray_direction, t_values, triangle_indices,
									triangles_world, faces, vertex_face_offsets,
									vertex_face_indices, face_normals):
	"""Mark vertex contacts that do not have a coherent transverse transition."""
	mask = np.zeros(len(t_values), dtype=bool)
	direction = np.asarray(ray_direction, dtype=np.float64)
	dot_tolerance = 1e-7 * max(1.0, float(np.linalg.norm(direction)))
	for i, (t_value, triangle_index) in enumerate(zip(t_values, triangle_indices)):
		triangle = np.asarray(triangles_world[int(triangle_index)], dtype=np.float64)
		point = np.asarray(ray_origin, dtype=np.float64) + direction * float(t_value)
		edge0, edge1, rel = triangle[1] - triangle[0], triangle[2] - triangle[0], point - triangle[0]
		d00, d01, d11 = float(edge0 @ edge0), float(edge0 @ edge1), float(edge1 @ edge1)
		d20, d21 = float(rel @ edge0), float(rel @ edge1)
		denom = d00 * d11 - d01 * d01
		if abs(denom) <= 1e-24:
			mask[i] = True
			continue
		v = (d11 * d20 - d01 * d21) / denom
		w = (d00 * d21 - d01 * d20) / denom
		barycentric = np.asarray([1.0 - v - w, v, w])
		at_vertex = int(np.sum(np.abs(barycentric) <= 1e-8)) >= 2
		if not at_vertex:
			continue
		vertex_index = int(faces[int(triangle_index), int(np.argmax(barycentric))])
		lo, hi = int(vertex_face_offsets[vertex_index]), int(vertex_face_offsets[vertex_index + 1])
		incident_face_indices = vertex_face_indices[lo:hi]
		incident_normals = np.asarray(face_normals[incident_face_indices], dtype=np.float64)
		incident_dots = incident_normals @ direction
		mask[i] = (
			not incident_dots.size
			or np.any(np.abs(incident_dots) <= dot_tolerance)
			or (np.any(incident_dots > dot_tolerance) and np.any(incident_dots < -dot_tolerance))
		)
	return mask


def _clip_solid_intervals(intervals, start, end):
	"""Clip geometric interior intervals to the physical half-open ray interval."""
	if not len(intervals) or not float(end) > float(start):
		return np.empty((0, 2), dtype=np.float64)
	lo = np.maximum(intervals[:, 0], float(start))
	hi = np.minimum(intervals[:, 1], float(end))
	valid = hi > lo
	return np.column_stack((lo[valid], hi[valid]))


def _point_on_triangle(point, triangle, tolerance):
	"""Return whether a point lies on a triangle within a scale-aware tolerance."""
	a, b, c = np.asarray(triangle, dtype=np.float64)
	point = np.asarray(point, dtype=np.float64)
	normal = np.cross(b - a, c - a)
	normal_length = float(np.linalg.norm(normal))
	if normal_length <= np.finfo(np.float64).tiny:
		return False
	if abs(float(np.dot(point - a, normal))) > tolerance * normal_length:
		return False
	v0, v1, v2 = c - a, b - a, point - a
	d00, d01, d11 = float(v0 @ v0), float(v0 @ v1), float(v1 @ v1)
	d20, d21 = float(v2 @ v0), float(v2 @ v1)
	denominator = d00 * d11 - d01 * d01
	if denominator <= np.finfo(np.float64).tiny:
		return False
	u = (d11 * d20 - d01 * d21) / denominator
	v = (d00 * d21 - d01 * d20) / denominator
	bary_tolerance = tolerance / max(float(np.sqrt(d00)), float(np.sqrt(d11)), 1.0)
	return u >= -bary_tolerance and v >= -bary_tolerance and u + v <= 1.0 + bary_tolerance


def _point_in_closed_mesh(point, triangles, tolerance):
	"""Classify a point against a closed triangle mesh, including its boundary."""
	triangles = np.asarray(triangles, dtype=np.float64)
	point = np.asarray(point, dtype=np.float64)
	if any(_point_on_triangle(point, triangle, tolerance) for triangle in triangles):
		return True

	vectors = triangles - point[np.newaxis, np.newaxis, :]
	lengths = np.linalg.norm(vectors, axis=2)
	a, b, c = vectors[:, 0], vectors[:, 1], vectors[:, 2]
	numerator = np.einsum("ij,ij->i", a, np.cross(b, c))
	denominator = (
		lengths[:, 0] * lengths[:, 1] * lengths[:, 2]
		+ np.einsum("ij,ij->i", a, b) * lengths[:, 2]
		+ np.einsum("ij,ij->i", b, c) * lengths[:, 0]
		+ np.einsum("ij,ij->i", c, a) * lengths[:, 1]
	)
	winding = float(np.sum(2.0 * np.arctan2(numerator, denominator), dtype=np.float64))
	return abs(winding) > 2.0 * np.pi


def _solid_intervals_from_topology(ray_origin, ray_direction, t_values, triangles):
	"""Recover closed-solid intervals by classifying spans around ambiguous crossings.

	The generalized winding number handles nonconvex closed meshes. Points on
	the triangle surface are explicitly owned by the solid, so a ray coincident
	with a face or edge retains its positive-length boundary interval while an
	isolated tangent point still contributes no interval.
	"""
	t_values = np.asarray(t_values, dtype=np.float64)
	if t_values.size < 2:
		return np.empty((0, 2), dtype=np.float64)
	t_values = np.sort(t_values, kind="mergesort")
	unique = [float(t_values[0])]
	for value in t_values[1:]:
		if abs(float(value) - unique[-1]) > _crossing_tolerance([value, unique[-1]]):
			unique.append(float(value))
	tolerance = max(1e-12, 1e-10 * max(1.0, float(np.ptp(np.asarray(triangles, dtype=np.float64), axis=(0, 1)).max())))
	intervals = []
	for start, end in zip(unique[:-1], unique[1:]):
		if not end > start:
			continue
		midpoint = np.asarray(ray_origin, dtype=np.float64) + np.asarray(ray_direction, dtype=np.float64) * (start + (end - start) * 0.5)
		if _point_in_closed_mesh(midpoint, triangles, tolerance):
			intervals.append((start, end))
	return np.asarray(intervals, dtype=np.float64).reshape((-1, 2))


def _rays_single_triangle_hit_distances(ray_origins, ray_directions, triangle_world, epsilon=1e-6):
	"""Return one hit distance per ray for one triangle, or `nan` when there is no hit.

	This is the many-rays/one-triangle variant of the Möller-Trumbore test used
	by the projected mesh backend.
	"""
	ray_origins = np.asarray(ray_origins, dtype=np.float64)
	ray_directions = np.asarray(ray_directions, dtype=np.float64)
	triangle_world = np.asarray(triangle_world, dtype=np.float64)
	if ray_origins.ndim != 2 or ray_origins.shape[1] != 3:
		raise ValueError("ray_origins must have shape (N, 3).")
	if ray_directions.shape != ray_origins.shape:
		raise ValueError("ray_directions must have the same shape as ray_origins.")
	if triangle_world.shape != (3, 3):
		raise ValueError("triangle_world must have shape (3, 3).")

	n_rays = ray_origins.shape[0]
	t_out = np.full(n_rays, np.nan, dtype=np.float64)
	if n_rays == 0:
		return t_out

	v0 = triangle_world[0]
	v1 = triangle_world[1]
	v2 = triangle_world[2]
	edge1 = v1 - v0
	edge2 = v2 - v0

	pvec = np.cross(ray_directions, edge2[np.newaxis, :])
	det = np.sum(edge1[np.newaxis, :] * pvec, axis=1)
	hit_mask = np.abs(det) > float(epsilon)
	if not np.any(hit_mask):
		return t_out

	inv_det = np.zeros_like(det, dtype=np.float64)
	inv_det[hit_mask] = 1.0 / det[hit_mask]
	tvec = ray_origins - v0[np.newaxis, :]
	u = np.sum(tvec * pvec, axis=1) * inv_det
	hit_mask &= (u >= -epsilon) & (u <= 1.0 + epsilon)
	if not np.any(hit_mask):
		return t_out

	qvec = np.cross(tvec, edge1[np.newaxis, :])
	v = np.sum(ray_directions * qvec, axis=1) * inv_det
	hit_mask &= (v >= -epsilon) & ((u + v) <= 1.0 + epsilon)
	if not np.any(hit_mask):
		return t_out

	t_values = np.sum(edge2[np.newaxis, :] * qvec, axis=1) * inv_det
	hit_mask &= t_values >= -epsilon
	t_out[hit_mask] = t_values[hit_mask].astype(np.float64, copy=False)
	return t_out


def _transform_points(transform_matrix, points_xyz):
	"""Apply one homogeneous transform to an array of 3D points."""
	points_xyz = np.asarray(points_xyz, dtype=np.float64)
	if points_xyz.ndim != 2 or points_xyz.shape[1] != 3:
		raise ValueError("points_xyz must have shape (N, 3).")
	points_h = np.ones((points_xyz.shape[0], 4), dtype=np.float64)
	points_h[:, :3] = points_xyz
	return (points_h @ np.asarray(transform_matrix, dtype=np.float64).T)[:, :3]


def _centered_cell_indices(coordinates, size):
	"""Assign centered half-open cells without rounding across a face.

	``searchsorted`` compares against exactly represented half-integer faces,
	avoiding the ``q + 0.5`` rounding error for values adjacent to a face.
	"""
	faces = np.arange(int(size) + 1, dtype=np.float64) - 0.5
	return np.searchsorted(faces, np.asarray(coordinates, dtype=np.float64), side="right") - 1


class XRaySampleSource(ABC):
	"""Abstract RTG source that can provide attenuation samples in world coordinates."""

	@abstractmethod
	def bounds_world(self):
		"""Return source world bounds as `(min_xyz, max_xyz)`."""

	@abstractmethod
	def sample_attenuation_world(self, points_world, physics_model):
		"""Return attenuation coefficients sampled at `points_world`."""

	def ray_integral_world(self, ray_origins, ray_directions, t_starts, t_ends, physics_model, step_mm,
	                      progress_callback=None, progress_fraction=(0.0, 1.0),
	                      geometry=None, reference_transform=None, hit_ray_indices=None, detector_shape_hw=None):
		"""Optionally return direct line-integral contributions for full rays.

		Sources with analytic or surface-based behaviour can override this hook and
		return a tuple `(integrals, work_item_count)`. Point-sampled volumetric
		sources should keep the default `None` and will be integrated by ray
		marching in `XRayProjector`.
		"""
		return None

	def uses_direct_integral(self):
		"""Return True when this source provides direct line integrals via ray_integral_world.

		Override in subclasses that implement ray_integral_world. The projector uses
		this to classify sources into 'direct' (analytic/Siddon) vs 'marched' buckets
		without relying on method-identity comparisons.
		"""
		return False

	def resolve_physics_model(self, physics_model):
		"""Return the effective physics model used by this source."""
		return physics_model


class VolumetricXRaySource(XRaySampleSource):
	"""Adapt a `Volumetric` object into a world-space X-ray attenuation source."""

	def __init__(self, volumetric, global_transform=None, interpolation="linear", fill_value=None, scalar_preprocessor=None,
	             scalar_scale=1.0, scalar_bias=0.0, attenuation_multiplier=1.0, volume_backend="sampling",
	             material_response_config=None,
	             material_response_override_enabled=False, material_response_override_mode="linear",
	             material_response_override_bone_threshold_hu=None,
	             material_response_override_bone_threshold_softness=None,
	             material_window_override_center=None, material_window_override_width=None,
	             material_window_override_mode="hard", material_window_override_softness=None):
		"""Store volumetric data and transformation used for world-space sampling."""
		if not isinstance(volumetric, Volumetric):
			raise TypeError("volumetric must be an instance of Volumetric.")

		self.volumetric = volumetric
		self.global_transform = np.eye(4, dtype=np.float64) if global_transform is None else np.asarray(global_transform, dtype=np.float64)
		if self.global_transform.shape != (4, 4):
			raise ValueError("global_transform must be a 4x4 homogeneous matrix.")
		geometry = getattr(volumetric, "volume_geometry", None)
		if not isinstance(geometry, RegularGridGeometry) or geometry.kind is not GeometryKind.G1:
			status = getattr(getattr(volumetric, "geometry_status", None), "value", "unknown")
			raise GeometryError(f"X-ray volumetric projection requires an explicit regular orthogonal G1 affine (geometry status: {status})")
		if tuple(int(n) for n in volumetric.m_volume.shape) != geometry.shape_zyx:
			raise GeometryError("volume storage shape does not match its authoritative regular-grid geometry")
		self.geometry = geometry
		self._index_to_world = compose_intrinsic_affine(geometry, self.global_transform)
		self._world_to_index = np.linalg.inv(self._index_to_world)

		self.interpolation = str(interpolation).lower()
		default_fill = float(getattr(volumetric, 'm_min', -1000.0))
		self.fill_value = float(default_fill if fill_value is None else fill_value)
		# Preserve native storage where SciPy's float32 sampling output has been
		# verified to match the legacy float32 input path. Float64 and other
		# supported host dtypes retain the established conversion behavior.
		source_volume = np.asarray(self.volumetric.m_volume)
		if source_volume.dtype in (np.dtype(np.int16), np.dtype(np.uint16), np.dtype(np.float32)):
			self._volume = source_volume
		else:
			self._volume = source_volume.astype(np.float32, copy=False)
		self.scalar_preprocessor = scalar_preprocessor
		self.scalar_scale = float(scalar_scale)
		self.scalar_bias = float(scalar_bias)
		self.attenuation_multiplier = float(attenuation_multiplier)
		self.volume_backend = str(volume_backend).lower()
		self.material_response_config = (
			set_xray_material_response_config(self, material_response_config)
			if material_response_config is not None
			else XRayMaterialResponseConfig(
				enabled=bool(material_response_override_enabled),
				mode=str(material_response_override_mode).lower(),
				bone_threshold_hu=material_response_override_bone_threshold_hu,
				bone_threshold_softness=(
					250.0 if material_response_override_bone_threshold_softness is None
					else float(material_response_override_bone_threshold_softness)
				),
				window_center=material_window_override_center,
				window_width=material_window_override_width,
				window_mode=str(material_window_override_mode).lower(),
				window_softness=(
					150.0 if material_window_override_softness is None
					else float(material_window_override_softness)
				),
			).normalized()
		)
		if self.volume_backend not in {"sampling", "siddon"}:
			raise ValueError("volume_backend must be 'sampling' or 'siddon'.")
		self._scalar_stats = None
		self._scalar_stats_config = None
		self._refresh_scalar_stats()

	def _refresh_scalar_stats(self):
		"""Estimate preprocessing statistics only for the current active configuration."""
		preprocessor = self.scalar_preprocessor
		if preprocessor is None or not preprocessor.is_active():
			self._scalar_stats = None
			self._scalar_stats_config = None
			return None

		config = (
			id(preprocessor),
			str(preprocessor.mode).lower(),
			float(preprocessor.input_low_percentile),
			float(preprocessor.input_high_percentile),
		)
		if config != self._scalar_stats_config:
			# Keep percentile statistics in legacy float32 scalar semantics even
			# when the source adapter retains int16 or uint16 storage.
			stats_volume = self._volume.astype(np.float32, copy=False)
			self._scalar_stats = preprocessor.estimate_volume_stats(stats_volume)
			self._scalar_stats_config = config
		return self._scalar_stats

	def resolve_physics_model(self, physics_model):
		"""Return one source-local physics override layered on the global model."""
		config = getattr(self, "material_response_config", None)
		if isinstance(config, XRayMaterialResponseConfig):
			return config.apply_to_physics_model(physics_model)
		return XRayMaterialResponseConfig().apply_to_physics_model(physics_model)

	def bounds_world(self):
		"""Return a conservative float64 AABB of the transformed centered-cell support.

		The AABB is only a broad-phase bound. Exact source intervals are clipped in
		index space by :meth:`clip_ray_intervals`.
		"""
		shape_xyz = np.asarray(self._volume.shape[::-1], dtype=np.int64)
		if np.any(shape_xyz == 0):
			return None
		lower = np.full(3, -0.5, dtype=np.float64)
		upper = shape_xyz.astype(np.float64) - 0.5
		corners = np.array([
			[self._index_to_world[0, 3] + self._index_to_world[0, :3] @ [x, y, z],
			 self._index_to_world[1, 3] + self._index_to_world[1, :3] @ [x, y, z],
			 self._index_to_world[2, 3] + self._index_to_world[2, :3] @ [x, y, z]]
			for x in (lower[0], upper[0])
			for y in (lower[1], upper[1])
			for z in (lower[2], upper[2])
		], dtype=np.float64)
		# Ray inputs retain their float32 representation, but the broad-phase
		# intersection promotes those values and the bounds to float64. Do not
		# inflate the physical interval to compensate for intermediate arithmetic.
		return corners.min(axis=0), corners.max(axis=0)

	def clip_ray_intervals(self, ray_origins_world, ray_directions_world, t_starts, t_ends):
		"""Intersect physical ray intervals with this volume's half-open cell support.

		Ray parameter values remain world millimeters because index-space
		directions are transformed without normalization.
		"""
		origins = np.asarray(ray_origins_world, dtype=np.float64)
		directions = np.asarray(ray_directions_world, dtype=np.float64)
		starts = np.asarray(t_starts, dtype=np.float64).copy()
		ends = np.asarray(t_ends, dtype=np.float64).copy()
		if origins.ndim != 2 or origins.shape[1] != 3 or directions.shape != origins.shape:
			raise ValueError("ray origins and directions must have matching shape (N, 3)")
		if starts.shape != (len(origins),) or ends.shape != starts.shape:
			raise ValueError("ray intervals must have shape (N,)")
		shape_xyz = np.asarray(self._volume.shape[::-1], dtype=np.int64)
		valid = bool(np.all(shape_xyz > 0)) & np.isfinite(starts) & np.isfinite(ends) & (ends > starts)
		if not np.any(valid):
			return starts, ends, np.zeros(len(origins), dtype=bool)
		q0 = (origins - self._index_to_world[:3, 3]) @ self._world_to_index[:3, :3].T
		qd = directions @ self._world_to_index[:3, :3].T
		lower = np.full(3, -0.5, dtype=np.float64)
		upper = shape_xyz.astype(np.float64) - 0.5
		for axis in range(3):
			parallel = qd[:, axis] == 0.0
			valid &= ~parallel | ((q0[:, axis] >= lower[axis]) & (q0[:, axis] < upper[axis]))
			moving = ~parallel
			if np.any(moving):
				a = (lower[axis] - q0[moving, axis]) / qd[moving, axis]
				b = (upper[axis] - q0[moving, axis]) / qd[moving, axis]
				starts[moving] = np.maximum(starts[moving], np.minimum(a, b))
				ends[moving] = np.minimum(ends[moving], np.maximum(a, b))
			valid &= ends > starts
		return starts, ends, valid

	def _prepare_cubic_coefficients(self):
		"""Prepare one historical constant-mode spline field for a projection.

		The returned float64 coefficient array is caller-owned and is not retained
		by the source, so its lifetime can be bounded to one projection.
		"""
		if self.interpolation != "cubic" or np.any(np.asarray(self._volume.shape) == 0):
			return None
		return spline_filter(self._volume, order=3, output=np.float64, mode="constant")

	def sample_scalar_world(self, points_world):
		"""Sample scalar values using the source's configured reconstruction."""
		return self._sample_scalar_world(points_world)

	def _sample_scalar_world(self, points_world, cubic_coefficients=None):
		"""Sample scalar values using centered-cell support and configured reconstruction.

		Points inside the outer half cells use edge-extended interpolation. Points
		outside the half-open physical support return the configured scalar fill.
		"""
		points_world = np.asarray(points_world, dtype=np.float64)
		points_voxel = (points_world - self._index_to_world[:3, 3]) @ self._world_to_index[:3, :3].T
		shape_xyz = np.asarray(self._volume.shape[::-1], dtype=np.int64)
		inside = np.all(
			(points_voxel >= -0.5) & (points_voxel < shape_xyz.astype(np.float64) - 0.5),
			axis=1,
		)
		if np.any(shape_xyz == 0):
			inside[:] = False
			return (np.full(len(points_world), self.fill_value, dtype=np.float32)
				* self.scalar_scale + self.scalar_bias).astype(np.float32, copy=False)
		order = {"nearest": 0, "linear": 1, "cubic": 3}.get(self.interpolation, 1)
		if order == 0:
			indices_xyz = np.column_stack([
				_centered_cell_indices(points_voxel[inside, axis], shape_xyz[axis])
				for axis in range(3)
			]).astype(np.intp, copy=False)
			sampled_inside = self._volume[indices_xyz[:, 2], indices_xyz[:, 1], indices_xyz[:, 0]].astype(
				np.float32, copy=False,
			)
		else:
			clamped = np.clip(points_voxel[inside], 0.0, shape_xyz.astype(np.float64) - 1.0)
			use_coefficients = order == 3 and cubic_coefficients is not None
			sampled_inside = map_coordinates(
				cubic_coefficients if use_coefficients else self._volume,
				[clamped[:, 2], clamped[:, 1], clamped[:, 0]],
				order=order,
				mode='constant' if order == 3 else 'nearest',
				output=np.float32,
				prefilter=not use_coefficients,
			).astype(np.float32, copy=False)
		sampled = np.full(len(points_world), self.fill_value, dtype=np.float32)
		sampled[inside] = sampled_inside
		if self.scalar_preprocessor is None:
			return sampled * self.scalar_scale + self.scalar_bias
		sampled = self.scalar_preprocessor.apply(sampled, self._refresh_scalar_stats())
		return sampled * self.scalar_scale + self.scalar_bias

	def sample_attenuation_world(self, points_world, physics_model):
		"""Sample attenuation coefficients at world points."""
		return self._sample_attenuation_world(points_world, physics_model)

	def _sample_attenuation_world(self, points_world, physics_model, cubic_coefficients=None):
		"""Sample attenuation, returning exactly zero outside physical support."""
		source_physics_model = self.resolve_physics_model(physics_model)
		points_world = np.asarray(points_world, dtype=np.float64)
		scalar = (self.sample_scalar_world(points_world) if cubic_coefficients is None else
			self._sample_scalar_world(points_world, cubic_coefficients=cubic_coefficients))
		mu = source_physics_model.scalar_to_mu(scalar)
		shape_xyz = np.asarray(self._volume.shape[::-1], dtype=np.int64)
		if np.any(shape_xyz == 0):
			return np.zeros(len(points_world), dtype=np.float32)
		index = (points_world - self._index_to_world[:3, 3]) @ self._world_to_index[:3, :3].T
		inside = np.all((index >= -0.5) & (index < shape_xyz.astype(np.float64) - 0.5), axis=1)
		return np.where(inside, mu * self.attenuation_multiplier, 0.0).astype(np.float32, copy=False)

	def _siddon_integral_vectorized(
		self,
		ray_origins_world,
		ray_directions_world,
		t_starts,
		t_ends,
		physics_model,
		progress_callback=None,
		progress_fraction=(0.0, 1.0),
	):
		"""Analytically integrate attenuation using the Siddon exact voxel-traversal algorithm.

		For every active ray the method computes the exact chord length inside each
		traversed voxel by collecting all voxel-boundary plane crossings along each
		axis, sorting them, and accumulating ``mu * chord_length`` per segment.
		The result is fully independent of any step-size parameter.

		This is an in-project vectorized implementation of the Siddon idea rather
		than a copied external routine. See
		`docs/THIRD_PARTY_ATTRIBUTION.md` for the bibliographic reference that
		should accompany publications or releases.

		Assumptions
		-----------
		* ``global_transform`` is a rigid (rotation + translation) transform so
		  the ray parameter ``t`` stays in world-millimetres after the local-space
		  change of coordinates.
		* The volume grid is an axis-aligned lattice in the local frame returned
		  by ``Volumetric.get_volume_geometry()``.

		Args:
			ray_origins_world:    (N, 3) float32 ray origins in world space.
			ray_directions_world: (N, 3) float32 unit ray directions in world mm.
			t_starts:             (N,) float32 entry parametric distances (mm).
			t_ends:               (N,) float32 exit parametric distances (mm).
			physics_model:        ``XRayPhysicsModel`` instance.
			progress_callback:    Optional callable receiving progress in [0, 1].
			progress_fraction:    (start, end) fraction of the overall progress bar
			                      assigned to this source.

		Returns:
			(N,) float32 line integrals in the same order as the input rays.
		"""
		N = int(ray_origins_world.shape[0])
		if N == 0:
			return np.empty((0,), dtype=np.float32)
		scalar_stats = self._refresh_scalar_stats()
		integrals = np.zeros(N, dtype=np.float32)

		# The host RegularGridGeometry affine is authoritative; scene placement
		# has already been composed into _index_to_world at source creation.
		vol_shape = self._volume.shape  # (Nz, Ny, Nx)
		Nz, Ny, Nx = int(vol_shape[0]), int(vol_shape[1]), int(vol_shape[2])
		if Nx == 0 or Ny == 0 or Nz == 0:
			return integrals
		o_v = (ray_origins_world.astype(np.float64) - self._index_to_world[:3, 3]) @ self._world_to_index[:3, :3].T
		d_v = ray_directions_world.astype(np.float64) @ self._world_to_index[:3, :3].T
		t_starts, t_ends, support_hit = self.clip_ray_intervals(
			ray_origins_world, ray_directions_world, t_starts, t_ends,
		)

		# --- Pre-build grid-boundary arrays --------------------------------
		# Samples lie at integer indices; cell boundaries lie at half-integers.
		kx = np.arange(Nx + 1, dtype=np.float64) - 0.5
		ky = np.arange(Ny + 1, dtype=np.float64) - 0.5
		kz = np.arange(Nz + 1, dtype=np.float64) - 0.5
		n_cross = (Nx + 1) + (Ny + 1) + (Nz + 1)  # max plane crossings per ray

		# Adaptive chunk size: target ~16 MB for t_all (float64 = 8 bytes)
		chunk_size = max(64, min(1024, int(16 * 1024 * 1024 // max(n_cross * 8, 1))))

		_INF = np.float64(1e30)

		n_chunks = (N + chunk_size - 1) // chunk_size
		_last_progress_clock = perf_counter()

		for ci in range(n_chunks):
			if progress_callback is not None and perf_counter() - _last_progress_clock >= 0.15:
				_last_progress_clock = perf_counter()
				frac = float(ci) / float(max(n_chunks, 1))
				progress_callback(
					progress_fraction[0] + (progress_fraction[1] - progress_fraction[0]) * frac
				)

			cs = ci * chunk_size
			ce = min(cs + chunk_size, N)
			n  = ce - cs

			ov = o_v[cs:ce]                         # (n, 3)
			dv = d_v[cs:ce]                         # (n, 3)
			ts = t_starts[cs:ce].astype(np.float64) # (n,)
			te = t_ends[cs:ce].astype(np.float64)   # (n,)
			valid_ray = support_hit[cs:ce]
			ts = np.where(valid_ray, ts, 0.0)
			te = np.where(valid_ray, te, 0.0)

			# X-axis boundary crossings: tx[i,k] = (kx[k] - ov[i,0]) / dv[i,0]
			# np.errstate suppresses harmless div-by-zero / NaN warnings that arise
			# because np.where evaluates both branches before applying the mask.
			dv_x = dv[:, 0:1]  # (n, 1)
			with np.errstate(divide='ignore', invalid='ignore'):
				tx = np.where(
					(dv_x != 0.0),
					(kx[np.newaxis, :] - ov[:, 0:1]) / dv_x,
					_INF,
				)  # (n, Nx+1)

			# Y-axis boundary crossings
			dv_y = dv[:, 1:2]
			with np.errstate(divide='ignore', invalid='ignore'):
				ty = np.where(
					(dv_y != 0.0),
					(ky[np.newaxis, :] - ov[:, 1:2]) / dv_y,
					_INF,
				)  # (n, Ny+1)

			# Z-axis boundary crossings
			dv_z = dv[:, 2:3]
			with np.errstate(divide='ignore', invalid='ignore'):
				tz = np.where(
					(dv_z != 0.0),
					(kz[np.newaxis, :] - ov[:, 2:3]) / dv_z,
					_INF,
				)  # (n, Nz+1)

			# Merge all boundary t-values plus the ray entry and exit endpoints.
			# Shape: (n, n_cross + 2)
			t_all = np.concatenate(
				[tx, ty, tz, ts[:, np.newaxis], te[:, np.newaxis]], axis=1
			)

			# Discard crossings outside the active ray segment → push to +INF.
			ts_b = ts[:, np.newaxis]
			te_b = te[:, np.newaxis]
			t_all = np.where((t_all >= ts_b) & (t_all <= te_b), t_all, _INF)

			# Sort ascending; +INF values migrate to the right end.
			t_all.sort(axis=1)

			# Adjacent pairs define voxel chord segments.
			t_left  = t_all[:, :-1]           # (n, n_cross+1)
			t_right = t_all[:, 1:]            # (n, n_cross+1)
			dl    = t_right - t_left          # chord lengths in world-mm
			t_mid = 0.5 * (t_left + t_right)  # midpoint parameter

			# Valid segment: positive chord length and not in the +INF tail.
			seg_valid = (dl > 0.0) & (t_mid < _INF * 0.5)

			if not np.any(seg_valid):
				continue

			# Voxel indices at segment midpoints (in voxel-index space x,y,z).
			pt_x = ov[:, 0:1] + t_mid * dv[:, 0:1]  # (n, n_cross+1)
			pt_y = ov[:, 1:2] + t_mid * dv[:, 1:2]
			pt_z = ov[:, 2:3] + t_mid * dv[:, 2:3]

			# Floor + cast: +INF slots produce garbage int values but are masked
			# by `seg_valid`; suppress the unavoidable invalid-cast warning.
			ix = _centered_cell_indices(pt_x, Nx).astype(np.int32, casting='unsafe')
			iy = _centered_cell_indices(pt_y, Ny).astype(np.int32, casting='unsafe')
			iz = _centered_cell_indices(pt_z, Nz).astype(np.int32, casting='unsafe')

			idx_valid = (
				(ix >= 0) & (ix < Nx) &
				(iy >= 0) & (iy < Ny) &
				(iz >= 0) & (iz < Nz)
			)
			valid = seg_valid & idx_valid

			if not np.any(valid):
				continue

			# Index the original layout directly. This supports strided arrays and
			# avoids both a flattening copy and overflow in linear-index arithmetic.
			ix_safe = np.where(valid, ix, 0)
			iy_safe = np.where(valid, iy, 0)
			iz_safe = np.where(valid, iz, 0)
			scalar_values = self._volume[iz_safe, iy_safe, ix_safe].astype(np.float32, copy=False)

			if self.scalar_preprocessor is not None:
				scalar_values = self.scalar_preprocessor.apply(scalar_values, scalar_stats)
			scalar_values = scalar_values * self.scalar_scale + self.scalar_bias

			source_physics_model = self.resolve_physics_model(physics_model)
			mu = source_physics_model.scalar_to_mu(scalar_values) * self.attenuation_multiplier

			# Integrate: accumulate mu * dl for valid segments.
			mu_dl = np.where(valid, mu.astype(np.float64) * dl, 0.0)
			integrals[cs:ce] = mu_dl.sum(axis=1, dtype=np.float64).astype(np.float32)

		return integrals

	def uses_direct_integral(self):
		"""Return True only when the Siddon backend is active."""
		return self.volume_backend == "siddon"

	def ray_integral_world(
		self, ray_origins, ray_directions, t_starts, t_ends, physics_model, step_mm,
		progress_callback=None, progress_fraction=(0.0, 1.0),
		geometry=None, reference_transform=None, hit_ray_indices=None, detector_shape_hw=None,
	):
		"""Return Siddon line integrals when the 'siddon' volume backend is active.

		When ``volume_backend == 'sampling'`` this method returns ``None`` and
		the projector falls back to the standard vectorised slab-marching loop.
		"""
		if self.volume_backend != "siddon":
			return None
		integrals = self._siddon_integral_vectorized(
			ray_origins_world=ray_origins,
			ray_directions_world=ray_directions,
			t_starts=t_starts,
			t_ends=t_ends,
			physics_model=physics_model,
			progress_callback=progress_callback,
			progress_fraction=progress_fraction,
		)
		return integrals, int(ray_origins.shape[0])


@dataclass
class ProjectedTrianglePixelStack:
	"""Store one memory-compact per-pixel stack of mesh-triangle intersection samples."""

	detector_shape_hw: tuple[int, int]
	pixel_offsets: np.ndarray
	sample_t: np.ndarray
	sample_triangle_index: np.ndarray

	@property
	def sample_count(self):
		"""Return the total number of stored per-pixel intersection samples."""
		return int(self.sample_t.shape[0])

	def pixel_sample_slice(self, pixel_index):
		"""Return the half-open slice bounds inside the flat sample arrays for one pixel."""
		start = int(self.pixel_offsets[int(pixel_index)])
		end = int(self.pixel_offsets[int(pixel_index) + 1])
		return start, end

class MeshXRaySource(XRaySampleSource):
	"""Adapt one closed triangle mesh into a simplified solid or shell X-ray source."""

	def __init__(self, mesh, global_transform=None, scalar_value=2000.0, mode="solid", shell_thickness_mm=1.0,
	             scalar_scale=1.0, scalar_bias=0.0, attenuation_multiplier=1.0, backend="analytic_bvh",
	             material_response_config=None,
	             material_response_override_enabled=False, material_response_override_mode="linear",
	             material_response_override_bone_threshold_hu=None,
	             material_response_override_bone_threshold_softness=None,
	             material_window_override_center=None, material_window_override_width=None,
	             material_window_override_mode="hard", material_window_override_softness=None):
		"""Store mesh geometry and one simplified material model for X-ray projection.

		The current implementation assumes triangle faces define either:
		- one closed solid of constant attenuation (`mode="solid"`), or
		- one thin radiopaque shell (`mode="shell"`).
		"""
		if not isinstance(mesh, Mesh):
			raise TypeError("mesh must be an instance of Mesh.")

		self.mesh = mesh
		self.global_transform = np.eye(4, dtype=np.float64) if global_transform is None else np.asarray(global_transform, dtype=np.float64)
		if self.global_transform.shape != (4, 4):
			raise ValueError("global_transform must be a 4x4 homogeneous matrix.")

		self.scalar_value = float(scalar_value)
		self.mode = str(mode).strip().lower()
		self.shell_thickness_mm = max(1e-4, float(shell_thickness_mm))
		self.scalar_scale = float(scalar_scale)
		self.scalar_bias = float(scalar_bias)
		self.attenuation_multiplier = float(attenuation_multiplier)
		self.backend = str(backend).strip().lower()
		self.material_response_config = (
			set_xray_material_response_config(self, material_response_config)
			if material_response_config is not None
			else XRayMaterialResponseConfig(
				enabled=bool(material_response_override_enabled),
				mode=str(material_response_override_mode).lower(),
				bone_threshold_hu=material_response_override_bone_threshold_hu,
				bone_threshold_softness=(
					250.0 if material_response_override_bone_threshold_softness is None
					else float(material_response_override_bone_threshold_softness)
				),
				window_center=material_window_override_center,
				window_width=material_window_override_width,
				window_mode=str(material_window_override_mode).lower(),
				window_softness=(
					150.0 if material_window_override_softness is None
					else float(material_window_override_softness)
				),
			).normalized()
		)
		self.projected_min_abs_cos = max(0.0, min(1.0, float(getattr(self.mesh, "xray_projected_min_abs_cos", 0.0))))
		self.debug_export_dir = getattr(self.mesh, "xray_debug_export_dir", None)
		self.debug_compare_analytic = bool(getattr(self.mesh, "xray_debug_compare_analytic", True))
		if self.mode not in {"solid", "shell"}:
			raise ValueError("mode must be either 'solid' or 'shell'.")
		if self.backend not in {"analytic_bvh", "projected_intersection_list"}:
			raise ValueError("backend must be either 'analytic_bvh' or 'projected_intersection_list'.")

		vertices_world = _transform_points(self.global_transform, np.asarray(self.mesh.m_vertices, dtype=np.float32))
		faces = np.asarray(self.mesh.m_faces, dtype=np.int32)
		self._vertices_world = vertices_world
		self._faces = faces
		flat_vertex_ids = faces.reshape(-1)
		flat_face_ids = np.repeat(np.arange(len(faces), dtype=np.int64), 3)
		order = np.argsort(flat_vertex_ids, kind="stable")
		vertex_face_counts = np.bincount(flat_vertex_ids, minlength=len(vertices_world))
		self._vertex_face_offsets = np.concatenate(([0], np.cumsum(vertex_face_counts, dtype=np.int64)))
		self._vertex_face_indices = flat_face_ids[order]
		self._triangles_world = vertices_world[faces] if faces.size else np.empty((0, 3, 3), dtype=np.float32)
		if getattr(self.mesh, "m_vnormals", None) is not None and np.asarray(self.mesh.m_vnormals).shape == self._vertices_world.shape:
			vertex_normals_world = _transform_points(
				np.block([
					[self.global_transform[:3, :3], np.zeros((3, 1), dtype=np.float32)],
					[np.zeros((1, 3), dtype=np.float32), np.ones((1, 1), dtype=np.float32)],
				]),
				np.asarray(self.mesh.m_vnormals, dtype=np.float32),
			)
			vertex_normals_world /= np.maximum(np.linalg.norm(vertex_normals_world, axis=1, keepdims=True), 1e-8)
			self._vertex_normals_world = vertex_normals_world.astype(np.float32, copy=False)
		else:
			self._vertex_normals_world = np.empty((0, 3), dtype=np.float32)
		self._triangle_vertex_normals_world = (
			self._vertex_normals_world[faces]
			if self._vertex_normals_world.shape[0] == self._vertices_world.shape[0] and faces.size
			else np.empty((0, 3, 3), dtype=np.float32)
		)
		if self._triangles_world.shape[0] > 0:
			face_normals = np.cross(
				self._triangles_world[:, 1, :] - self._triangles_world[:, 0, :],
				self._triangles_world[:, 2, :] - self._triangles_world[:, 0, :],
			)
			face_normals /= np.maximum(np.linalg.norm(face_normals, axis=1, keepdims=True), 1e-8)
			self._face_normals_world = face_normals.astype(np.float64, copy=False)
		else:
			self._face_normals_world = np.empty((0, 3), dtype=np.float64)
		# BVH is built lazily on first use (not needed for projected_intersection_list backend).
		self._bvh_nodes = None
		self._projected_stack_cache = {}
		self._projected_stack_diagnostics = {}
		# Persistent thread pool — reused across projection calls to amortise
		# OS thread-creation overhead (~150 ms/thread on Windows).
		self._thread_pool: "ThreadPoolExecutor | None" = None
		self._thread_pool_workers: int = 0

	def resolve_physics_model(self, physics_model):
		"""Return one source-local physics override layered on the global model."""
		config = getattr(self, "material_response_config", None)
		if isinstance(config, XRayMaterialResponseConfig):
			return config.apply_to_physics_model(physics_model)
		return XRayMaterialResponseConfig().apply_to_physics_model(physics_model)

	def _ensure_bvh(self, progress_callback=None, progress_fraction=(0.0, 1.0)):
		"""Build the BVH on first call; no-op on subsequent calls."""
		if self._bvh_nodes is not None:
			if progress_callback is not None:
				progress_callback(float(progress_fraction[1]))
			return
		_t_bvh = perf_counter()
		_log.info("MeshXRaySource: building BVH for %d triangles …", self._triangles_world.shape[0])
		self._bvh_nodes = _build_triangle_bvh(
			self._triangles_world, max_leaf_size=8, progress_callback=progress_callback,
			progress_fraction=progress_fraction,
		)
		self._last_bvh_build_s = float(perf_counter() - _t_bvh)
		_log.info("MeshXRaySource: BVH built in %.3f s (%d nodes)",
		          self._last_bvh_build_s, len(self._bvh_nodes))

	def bounds_world(self):
		"""Return the world-space AABB of the transformed mesh vertices."""
		if self._vertices_world.size == 0:
			zero = np.zeros(3, dtype=np.float64)
			return zero.copy(), zero.copy()
		return self._vertices_world.min(axis=0), self._vertices_world.max(axis=0)

	def sample_attenuation_world(self, points_world, physics_model):
		"""Mesh sources are integrated analytically per ray and do not support point sampling."""
		points_world = np.asarray(points_world, dtype=np.float32)
		return np.zeros(points_world.shape[0], dtype=np.float32)

	def _projected_stack_cache_key(self, geometry, reference_transform):
		"""Build one hashable cache key for the projected mesh stack."""
		reference_transform = np.eye(4, dtype=np.float64) if reference_transform is None else np.asarray(reference_transform, dtype=np.float64)
		return (
			tuple(int(v) for v in geometry.detector_shape_hw),
			np.asarray(geometry.detector_origin_ref, dtype=np.float64).tobytes(),
			np.asarray(geometry.detector_u_ref, dtype=np.float64).tobytes(),
			np.asarray(geometry.detector_v_ref, dtype=np.float64).tobytes(),
			np.asarray(reference_transform, dtype=np.float64).tobytes(),
			None if geometry.source_position_ref is None else np.asarray(geometry.source_position_ref, dtype=np.float64).tobytes(),
			None if geometry.ray_direction_ref is None else np.asarray(geometry.ray_direction_ref, dtype=np.float64).tobytes(),
		)

	def _detector_projection_context(self, geometry, reference_transform):
		"""Return world-space detector data reused by the projected intersection backend."""
		reference_transform = np.eye(4, dtype=np.float64) if reference_transform is None else np.asarray(reference_transform, dtype=np.float64)
		detector_origin_world = _transform_point(reference_transform, geometry.detector_origin_ref)
		detector_u_world = _transform_direction(reference_transform, geometry.detector_u_ref)
		detector_v_world = _transform_direction(reference_transform, geometry.detector_v_ref)
		detector_normal_world = _normalize_vector(np.cross(detector_u_world, detector_v_world))
		u_scale_sq = max(float(np.dot(detector_u_world, detector_u_world)), 1e-12)
		v_scale_sq = max(float(np.dot(detector_v_world, detector_v_world)), 1e-12)
		context = {
			"detector_origin_world": detector_origin_world,
			"detector_u_world": detector_u_world,
			"detector_v_world": detector_v_world,
			"detector_normal_world": detector_normal_world,
			"detector_shape_hw": (int(geometry.detector_shape_hw[0]), int(geometry.detector_shape_hw[1])),
			"u_scale_sq": u_scale_sq,
			"v_scale_sq": v_scale_sq,
			"reference_transform": reference_transform,
		}
		if geometry.is_cone_beam():
			context["projection_mode"] = "cone"
			context["source_world"] = _transform_point(reference_transform, geometry.source_position_ref)
		else:
			context["projection_mode"] = "parallel"
			context["ray_direction_world"] = _normalize_vector(
				_transform_direction(reference_transform, geometry.ray_direction_ref)
			)
		return context

	def _project_points_to_detector_pixels(self, points_world, context):
		"""Project world-space points onto detector pixel coordinates."""
		points_world = np.asarray(points_world, dtype=np.float64)
		normal = context["detector_normal_world"]
		detector_origin_world = context["detector_origin_world"]

		if context["projection_mode"] == "cone":
			source_world = context["source_world"]
			line_dirs = points_world - source_world[np.newaxis, :]
			denom = np.sum(line_dirs * normal[np.newaxis, :], axis=1)
			valid = np.abs(denom) > 1e-8
			lambda_plane = np.full(points_world.shape[0], np.nan, dtype=np.float64)
			lambda_plane[valid] = (
				np.dot(detector_origin_world - source_world, normal) / denom[valid]
			)
			projected_points = source_world[np.newaxis, :] + line_dirs * lambda_plane[:, np.newaxis]
		else:
			back_dir = -context["ray_direction_world"]
			denom = float(np.dot(back_dir, normal))
			valid = np.full(points_world.shape[0], abs(denom) > 1e-8, dtype=bool)
			lambda_plane = np.full(points_world.shape[0], np.nan, dtype=np.float64)
			if abs(denom) > 1e-8:
				lambda_plane[:] = np.sum((detector_origin_world[np.newaxis, :] - points_world) * normal[np.newaxis, :], axis=1) / denom
			projected_points = points_world + back_dir[np.newaxis, :] * lambda_plane[:, np.newaxis]

		delta = projected_points - detector_origin_world[np.newaxis, :]
		cols = np.sum(delta * context["detector_u_world"][np.newaxis, :], axis=1) / context["u_scale_sq"]
		rows = np.sum(delta * context["detector_v_world"][np.newaxis, :], axis=1) / context["v_scale_sq"]
		uv_pixels = np.stack([cols, rows], axis=1).astype(np.float64, copy=False)
		return uv_pixels, projected_points.astype(np.float64, copy=False), valid

	def _triangle_shell_gain(self, triangle_index, hit_points_world, ray_directions):
		"""Return one shell path-length gain per hit point based on local surface normal."""
		hit_points_world = np.asarray(hit_points_world, dtype=np.float64)
		ray_directions = np.asarray(ray_directions, dtype=np.float64)
		if hit_points_world.shape != ray_directions.shape:
			raise ValueError("hit_points_world and ray_directions must have the same shape.")
		if hit_points_world.ndim != 2 or hit_points_world.shape[1] != 3:
			raise ValueError("hit_points_world must have shape (N, 3).")
		if hit_points_world.shape[0] == 0:
			return np.empty((0,), dtype=np.float32)
		normals = np.repeat(self._face_normals_world[triangle_index][np.newaxis, :], hit_points_world.shape[0], axis=0)
		cos_incidence = np.abs(np.sum(normals * ray_directions, axis=1))
		cos_floor = 0.08
		return (1.0 / np.maximum(cos_incidence, cos_floor)).astype(np.float32, copy=False)

	def _save_projected_debug_maps(self, detector_shape_hw, hit_ray_indices, projected_raw_counts,
	                               projected_merged_counts, projected_odd_mask, projected_path_lengths,
	                               projected_max_shell_gain, projected_min_abs_cos,
	                               analytic_merged_counts=None, analytic_path_lengths=None, backend_name=None):
		"""Save projected-backend diagnostic maps for one mesh when debug export is enabled."""
		debug_export_dir = getattr(self, "debug_export_dir", None)
		if debug_export_dir is None:
			return
		debug_export_dir = str(debug_export_dir).strip()
		if not debug_export_dir:
			return

		os.makedirs(debug_export_dir, exist_ok=True)
		height, width = int(detector_shape_hw[0]), int(detector_shape_hw[1])
		n_pixels = height * width
		hit_ray_indices = np.asarray(hit_ray_indices, dtype=np.int32)

		def _full_map_from_hits(hit_values):
			full_map = np.zeros(n_pixels, dtype=np.float32)
			full_map[hit_ray_indices] = np.asarray(hit_values, dtype=np.float32)
			return full_map.reshape(height, width)

		def _safe_max(image):
			max_value = float(np.max(np.asarray(image, dtype=np.float32)))
			return max(1.0, max_value)

		def _safe_label(label_text):
			return "".join(ch if ch.isalnum() or ch in {"-", "_"} else "_" for ch in str(label_text))

		label_prefix = _safe_label(getattr(self.mesh, "label", "mesh"))
		base_name = f"{label_prefix}_{backend_name or self.backend}_{self.mode}"

		projected_raw_count_map = _full_map_from_hits(projected_raw_counts)
		projected_merged_count_map = _full_map_from_hits(projected_merged_counts)
		projected_odd_mask_map = _full_map_from_hits(projected_odd_mask)
		projected_path_length_map = _full_map_from_hits(projected_path_lengths)
		projected_max_shell_gain_map = _full_map_from_hits(projected_max_shell_gain)
		projected_min_abs_cos_map = _full_map_from_hits(projected_min_abs_cos)

		save_projection_png(
			projected_raw_count_map,
			os.path.join(debug_export_dir, f"{base_name}_projected_raw_hit_count.png"),
			fixed_range=(0.0, _safe_max(projected_raw_count_map)),
			invert=False,
		)
		save_projection_png(
			projected_merged_count_map,
			os.path.join(debug_export_dir, f"{base_name}_projected_merged_hit_count.png"),
			fixed_range=(0.0, _safe_max(projected_merged_count_map)),
			invert=False,
		)
		save_projection_png(
			projected_odd_mask_map,
			os.path.join(debug_export_dir, f"{base_name}_projected_odd_mask.png"),
			fixed_range=(0.0, 1.0),
			invert=False,
		)
		save_projection_png(
			projected_path_length_map,
			os.path.join(debug_export_dir, f"{base_name}_projected_path_length.png"),
			fixed_range=(0.0, _safe_max(projected_path_length_map)),
			invert=False,
		)
		save_projection_png(
			projected_max_shell_gain_map,
			os.path.join(debug_export_dir, f"{base_name}_projected_max_shell_gain.png"),
			fixed_range=(0.0, _safe_max(projected_max_shell_gain_map)),
			invert=False,
		)
		save_projection_png(
			projected_min_abs_cos_map,
			os.path.join(debug_export_dir, f"{base_name}_projected_min_abs_cos.png"),
			fixed_range=(0.0, 1.0),
			invert=False,
		)

		if analytic_merged_counts is None or analytic_path_lengths is None:
			return

		analytic_merged_count_map = _full_map_from_hits(analytic_merged_counts)
		analytic_path_length_map = _full_map_from_hits(analytic_path_lengths)
		count_mismatch_map = (projected_merged_count_map != analytic_merged_count_map).astype(np.float32)
		path_length_abs_diff_map = np.abs(projected_path_length_map - analytic_path_length_map).astype(np.float32, copy=False)

		save_projection_png(
			analytic_merged_count_map,
			os.path.join(debug_export_dir, f"{base_name}_analytic_merged_hit_count.png"),
			fixed_range=(0.0, _safe_max(analytic_merged_count_map)),
			invert=False,
		)
		save_projection_png(
			analytic_path_length_map,
			os.path.join(debug_export_dir, f"{base_name}_analytic_path_length.png"),
			fixed_range=(0.0, _safe_max(analytic_path_length_map)),
			invert=False,
		)
		save_projection_png(
			count_mismatch_map,
			os.path.join(debug_export_dir, f"{base_name}_hit_count_mismatch.png"),
			fixed_range=(0.0, 1.0),
			invert=False,
		)
		save_projection_png(
			path_length_abs_diff_map,
			os.path.join(debug_export_dir, f"{base_name}_path_length_abs_diff.png"),
			fixed_range=(0.0, _safe_max(path_length_abs_diff_map)),
			invert=False,
		)

	def _triangle_projected_pixel_hits(self, triangle_index, context, precomputed_uv=None):
		"""Return pixel indices, ray parameters and shell gains hit by one projected triangle."""
		height, width = context["detector_shape_hw"]
		triangle_world = self._triangles_world[triangle_index]
		if precomputed_uv is not None:
			triangle_uv = precomputed_uv
		else:
			triangle_uv, _projected_points, valid = self._project_points_to_detector_pixels(triangle_world, context)
			if not np.all(valid):
				return np.empty((0,), dtype=np.int32), np.empty((0,), dtype=np.float64), np.empty((0,), dtype=np.float32)

		uv_min = np.min(triangle_uv, axis=0)
		uv_max = np.max(triangle_uv, axis=0)
		col_min = max(0, int(np.ceil(uv_min[0])))
		col_max = min(width - 1, int(np.floor(uv_max[0])))
		row_min = max(0, int(np.ceil(uv_min[1])))
		row_max = min(height - 1, int(np.floor(uv_max[1])))
		if col_max < col_min or row_max < row_min:
			return np.empty((0,), dtype=np.int32), np.empty((0,), dtype=np.float64), np.empty((0,), dtype=np.float32)

		cols = np.arange(col_min, col_max + 1, dtype=np.float64)
		rows = np.arange(row_min, row_max + 1, dtype=np.float64)
		col_grid, row_grid = np.meshgrid(cols, rows)
		pixel_points_2d = np.stack([col_grid, row_grid], axis=-1)

		a = triangle_uv[0].astype(np.float64, copy=False)
		b = triangle_uv[1].astype(np.float64, copy=False)
		c = triangle_uv[2].astype(np.float64, copy=False)
		area = (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0])
		if abs(float(area)) <= 1e-8:
			return np.empty((0,), dtype=np.int32), np.empty((0,), dtype=np.float64), np.empty((0,), dtype=np.float32)

		e0 = (pixel_points_2d[..., 0] - b[0]) * (c[1] - b[1]) - (pixel_points_2d[..., 1] - b[1]) * (c[0] - b[0])
		e1 = (pixel_points_2d[..., 0] - c[0]) * (a[1] - c[1]) - (pixel_points_2d[..., 1] - c[1]) * (a[0] - c[0])
		e2 = (pixel_points_2d[..., 0] - a[0]) * (b[1] - a[1]) - (pixel_points_2d[..., 1] - a[1]) * (b[0] - a[0])
		winding_sign = 1.0 if area < 0.0 else -1.0
		e0 *= winding_sign
		e1 *= winding_sign
		e2 *= winding_sign
		# Top-left rasterisation convention: each projected-edge pixel is owned by
		# exactly one adjacent triangle, eliminating shared-edge duplicate hits.
		if area > 0:
			# CCW in standard 2D – edges traverse B→C, C→A, A→B
			tl_e0 = _is_top_left_edge_2d(b, c)
			tl_e1 = _is_top_left_edge_2d(c, a)
			tl_e2 = _is_top_left_edge_2d(a, b)
		else:
			# CW in standard 2D – edges effectively traverse C→B, A→C, B→A
			tl_e0 = _is_top_left_edge_2d(c, b)
			tl_e1 = _is_top_left_edge_2d(a, c)
			tl_e2 = _is_top_left_edge_2d(b, a)
		eps_e0 = np.float32(0.0) if tl_e0 else np.float32(1e-8)
		eps_e1 = np.float32(0.0) if tl_e1 else np.float32(1e-8)
		eps_e2 = np.float32(0.0) if tl_e2 else np.float32(1e-8)
		inside_mask = (
			(e0 >= eps_e0)
			& (e1 >= eps_e1)
			& (e2 >= eps_e2)
		)
		if not np.any(inside_mask):
			return np.empty((0,), dtype=np.int32), np.empty((0,), dtype=np.float64), np.empty((0,), dtype=np.float32)

		hit_rows = row_grid[inside_mask].astype(np.int32, copy=False)
		hit_cols = col_grid[inside_mask].astype(np.int32, copy=False)
		pixel_indices = (hit_rows * width + hit_cols).astype(np.int32, copy=False)
		pixel_centers_world = (
			context["detector_origin_world"][np.newaxis, :]
			+ context["detector_u_world"][np.newaxis, :] * hit_cols[:, np.newaxis]
			+ context["detector_v_world"][np.newaxis, :] * hit_rows[:, np.newaxis]
		)

		if context["projection_mode"] == "cone":
			source_world = context["source_world"]
			ray_origins = np.repeat(source_world[np.newaxis, :], pixel_centers_world.shape[0], axis=0)
			ray_directions = pixel_centers_world - source_world[np.newaxis, :]
			ray_directions /= np.maximum(np.linalg.norm(ray_directions, axis=1, keepdims=True), 1e-8)
		else:
			ray_origins = pixel_centers_world
			ray_directions = np.repeat(context["ray_direction_world"][np.newaxis, :], pixel_centers_world.shape[0], axis=0)

		t_values = _rays_single_triangle_hit_distances(
			ray_origins=ray_origins,
			ray_directions=ray_directions,
			triangle_world=triangle_world,
		)
		valid_hits = np.isfinite(t_values)
		if not np.any(valid_hits):
			return np.empty((0,), dtype=np.int32), np.empty((0,), dtype=np.float32), np.empty((0,), dtype=np.float32)
		# shell_gain is only used in shell mode; skip the costly barycentric
		# interpolation entirely when computing a solid mesh projection.
		if self.mode == "shell":
			hit_points_world = ray_origins[valid_hits] + ray_directions[valid_hits] * t_values[valid_hits][:, np.newaxis]
			shell_gain = self._triangle_shell_gain(
				triangle_index=triangle_index,
				hit_points_world=hit_points_world,
				ray_directions=ray_directions[valid_hits],
			)
		else:
			shell_gain = np.empty(int(valid_hits.sum()), dtype=np.float32)
		return (
			pixel_indices[valid_hits],
			t_values[valid_hits].astype(np.float64, copy=False),
			shell_gain.astype(np.float32, copy=False),
		)

	def _vectorized_rasterize(self, vis_idx, tri_uvs_vis, context):
		"""Rasterise all visible triangles in a single vectorised NumPy pass.

		Replaces the per-triangle Python loop with five bulk operations:
		  1. Expand every triangle's integer bbox into candidate (col, row) pixels.
		  2. Run the 2-D inside test (edge functions + top-left rule) for all candidates.
		  3. Build world rays for every inside candidate.
		  4. One-ray-per-triangle Möller-Trumbore for all inside candidates at once.
		  5. Assemble flat output arrays.

		The rasterization strategy is local to this plugin, while step 4 reuses the
		classic Möller-Trumbore intersection test documented in the attribution file.

		Returns:
			(pixel_indices, t_values, tri_indices) — three flat arrays.
		"""
		height, width = context["detector_shape_hw"]
		N_vis = len(vis_idx)
		_e32i = np.empty(0, dtype=np.int32)
		_e64 = np.empty(0, dtype=np.float64)
		if N_vis == 0:
			self._last_raster_counts = {"raster_candidates": 0, "inside_candidates": 0, "intersection_count": 0}
			return _e32i.copy(), _e64.copy(), _e32i.copy()

		# ── 1. Integer bbox for every visible triangle ────────────────────────
		bbox_min  = tri_uvs_vis.min(axis=1)   # (N_vis, 2)
		bbox_max  = tri_uvs_vis.max(axis=1)   # (N_vis, 2)
		col_lo = np.clip(np.ceil(bbox_min[:, 0]).astype(np.int32), 0, width  - 1)
		col_hi = np.clip(np.floor(bbox_max[:, 0]).astype(np.int32), 0, width  - 1)
		row_lo = np.clip(np.ceil(bbox_min[:, 1]).astype(np.int32), 0, height - 1)
		row_hi = np.clip(np.floor(bbox_max[:, 1]).astype(np.int32), 0, height - 1)
		n_cols    = (col_hi - col_lo + 1).astype(np.int32)   # (N_vis,)
		n_rows    = (row_hi - row_lo + 1).astype(np.int32)   # (N_vis,)
		bbox_area = n_cols * n_rows                           # (N_vis,) candidates per triangle

		# ── 2. Expand every bbox into candidate (col, row, tri) triples ───────
		total_cands = int(bbox_area.sum())
		self._last_raster_counts = {"raster_candidates": total_cands, "inside_candidates": 0, "intersection_count": 0}
		if total_cands == 0:
			return _e32i.copy(), _e64.copy(), _e32i.copy()
		cand_tri = np.repeat(np.arange(N_vis, dtype=np.int32), bbox_area)   # (C,)
		cum = np.empty(N_vis + 1, dtype=np.int64)
		cum[0] = 0
		np.cumsum(bbox_area, out=cum[1:])
		offset   = np.arange(total_cands, dtype=np.int64) - cum[cand_tri]
		ncols_c  = n_cols[cand_tri].astype(np.int64)
		cand_col = (col_lo[cand_tri] + offset % ncols_c).astype(np.int32)    # (C,)
		cand_row = (row_lo[cand_tri] + offset // ncols_c).astype(np.int32)   # (C,)

		# ── 3. Vectorised 2-D inside test (matches _triangle_projected_pixel_hits) ──
		uvA = tri_uvs_vis[cand_tri, 0, :]   # (C, 2)
		uvB = tri_uvs_vis[cand_tri, 1, :]   # (C, 2)
		uvC = tri_uvs_vis[cand_tri, 2, :]   # (C, 2)
		px  = cand_col.astype(np.float64)   # (C,)
		py  = cand_row.astype(np.float64)   # (C,)

		# Signed 2-D area per triangle (broadcast to candidates via cand_tri index).
		v_area = (
			(tri_uvs_vis[:, 1, 0] - tri_uvs_vis[:, 0, 0]) * (tri_uvs_vis[:, 2, 1] - tri_uvs_vis[:, 0, 1])
			- (tri_uvs_vis[:, 1, 1] - tri_uvs_vis[:, 0, 1]) * (tri_uvs_vis[:, 2, 0] - tri_uvs_vis[:, 0, 0])
		)  # (N_vis,)
		area_c = v_area[cand_tri]            # (C,)

		# Edge functions — identical formulas to _triangle_projected_pixel_hits.
		e0 = (px - uvB[:, 0]) * (uvC[:, 1] - uvB[:, 1]) - (py - uvB[:, 1]) * (uvC[:, 0] - uvB[:, 0])
		e1 = (px - uvC[:, 0]) * (uvA[:, 1] - uvC[:, 1]) - (py - uvC[:, 1]) * (uvA[:, 0] - uvC[:, 0])
		e2 = (px - uvA[:, 0]) * (uvB[:, 1] - uvA[:, 1]) - (py - uvA[:, 1]) * (uvB[:, 0] - uvA[:, 0])
		winding = np.where(area_c < 0, 1.0, -1.0)
		e0 = e0 * winding
		e1 = e1 * winding
		e2 = e2 * winding

		# Vectorised top-left rule — mirrors _is_top_left_edge_2d exactly.
		def _tl(p, q):
			dy = q[:, 1] - p[:, 1]
			return (dy > 0.0) | ((np.abs(dy) <= 1e-8) & (q[:, 0] - p[:, 0] < 0.0))

		uvA_l = tri_uvs_vis[:, 0, :]
		uvB_l = tri_uvs_vis[:, 1, :]
		uvC_l = tri_uvs_vis[:, 2, :]
		ccw_l = v_area > 0                                          # (N_vis,) True = CCW
		tl0 = np.where(ccw_l, _tl(uvB_l, uvC_l), _tl(uvC_l, uvB_l))  # (N_vis,)
		tl1 = np.where(ccw_l, _tl(uvC_l, uvA_l), _tl(uvA_l, uvC_l))
		tl2 = np.where(ccw_l, _tl(uvA_l, uvB_l), _tl(uvB_l, uvA_l))
		_eps = 1e-12
		inside = (
			(e0 >= np.where(tl0[cand_tri], 0.0, _eps))
			& (e1 >= np.where(tl1[cand_tri], 0.0, _eps))
			& (e2 >= np.where(tl2[cand_tri], 0.0, _eps))
			& (np.abs(area_c) > 1e-8)
		)
		self._last_raster_counts["inside_candidates"] = int(np.count_nonzero(inside))
		if not np.any(inside):
			return _e32i.copy(), _e64.copy(), _e32i.copy()

		# ── 4. Build world rays for inside candidates ─────────────────────────
		in_col     = cand_col[inside]                       # (M,)
		in_row     = cand_row[inside]                       # (M,)
		in_tri_loc = cand_tri[inside]                       # (M,) local index into vis_idx
		in_tri_gbl = vis_idx[in_tri_loc]                    # (M,) global triangle index
		pixel_centers_world = (
			context["detector_origin_world"]
			+ context["detector_u_world"] * in_col[:, np.newaxis].astype(np.float64)
			+ context["detector_v_world"] * in_row[:, np.newaxis].astype(np.float64)
		)
		M = in_col.shape[0]
		if context["projection_mode"] == "cone":
			src      = context["source_world"].astype(np.float64)
			ray_orig = np.broadcast_to(src, (M, 3)).copy()
			ray_dir  = pixel_centers_world - src
			ray_dir /= np.maximum(np.linalg.norm(ray_dir, axis=1, keepdims=True), 1e-8)
		else:
			ray_orig = pixel_centers_world.copy()
			rdir     = context["ray_direction_world"].astype(np.float64)
			ray_dir  = np.broadcast_to(rdir, (M, 3)).copy()

		# ── 5. Vectorised one-ray-per-triangle Möller-Trumbore ────────────────
		tris_w = self._triangles_world[in_tri_gbl]          # (M, 3, 3)
		t_vals = _one_ray_per_triangle_hit(ray_orig, ray_dir, tris_w)
		valid  = np.isfinite(t_vals)
		if not np.any(valid):
			self._last_raster_counts["intersection_count"] = 0
			return _e32i.copy(), _e64.copy(), _e32i.copy()

		# ── 6. Assemble output ────────────────────────────────────────────────
		out_pixel = (in_row[valid] * width + in_col[valid]).astype(np.int32)
		out_t     = t_vals[valid].astype(np.float64)
		out_tri   = in_tri_gbl[valid].astype(np.int32)
		n_hits    = int(valid.sum())
		self._last_raster_counts["intersection_count"] = n_hits
		# Shell path length is computed from reduced geometric crossings during
		# integration; per-sample gains here were unused and costly to assemble.
		return out_pixel, out_t, out_tri

	def build_projected_intersection_stack(self, geometry, reference_transform=None, progress_callback=None,
	                                       progress_fraction=(0.0, 1.0), use_cache=True):
		"""Build one compact per-pixel stack of projected mesh-triangle intersections."""
		cache_key = self._projected_stack_cache_key(geometry, reference_transform)
		if use_cache and cache_key in self._projected_stack_cache:
			_log.info("build_projected_intersection_stack: returning cached stack")
			cached_diagnostics = self._projected_stack_diagnostics.get(cache_key, {})
			self._last_stack_timing = {
				"uv_projection_s": 0.0, "rasterize_s": 0.0, "csr_s": 0.0,
				"total_s": 0.0, "cache_hit": True,
				"triangle_count": int(self._triangles_world.shape[0]),
				"detector_shape_hw": tuple(int(value) for value in self._projected_stack_cache[cache_key].detector_shape_hw),
				**cached_diagnostics,
			}
			return self._projected_stack_cache[cache_key]

		context = self._detector_projection_context(geometry, reference_transform)
		height, width = context["detector_shape_hw"]
		triangle_count = int(self._triangles_world.shape[0])
		progress_start = float(progress_fraction[0])
		progress_end = float(progress_fraction[1])
		progress_span = max(0.0, progress_end - progress_start)

		# Signal immediately so the progress bar appears before any heavy work.
		if progress_callback is not None:
			progress_callback(progress_start)

		# Vectorised UV pre-projection: project all N×3 vertices in a single NumPy
		# call instead of N separate function calls (each handling only 3 points).
		# Also pre-filters triangles that project entirely outside the detector so
		# the parallel loop can skip them without any per-pixel work.
		_t_proj = perf_counter()
		all_uvs_flat, _, all_valid_flat = self._project_points_to_detector_pixels(
			self._triangles_world.reshape(-1, 3), context
		)
		tri_uvs = all_uvs_flat.reshape(triangle_count, 3, 2).astype(np.float64, copy=False)
		tri_all_valid = all_valid_flat.reshape(triangle_count, 3).all(axis=1)
		bbox_min_uv = tri_uvs.min(axis=1)  # (N, 2)
		bbox_max_uv = tri_uvs.max(axis=1)  # (N, 2)
		tri_visible = (
			tri_all_valid
			& (bbox_max_uv[:, 0] >= -0.5) & (bbox_min_uv[:, 0] <= float(width)  - 0.5)
			& (bbox_max_uv[:, 1] >= -0.5) & (bbox_min_uv[:, 1] <= float(height) - 0.5)
		)
		# Pixel-centre filter: pixel at column c has its centre at u=c (integer).
		# A bbox [min_u, max_u] contains at least one integer centre iff
		#   floor(max_u) >= ceil(min_u)  (same in v).
		# Triangles that fail this test produce zero hits even after the full
		# edge-function test — skip them completely.
		tri_visible &= (
			(np.floor(bbox_max_uv[:, 0]) >= np.ceil(bbox_min_uv[:, 0]))
			& (np.floor(bbox_max_uv[:, 1]) >= np.ceil(bbox_min_uv[:, 1]))
		)
		n_visible = int(tri_visible.sum())
		_log.info(
			"build_projected_intersection_stack: UV pre-projection done in %.3f s: "
			"%d/%d triangles with pixel centres in projected bbox (%d skipped as sub-pixel)",
			perf_counter() - _t_proj, n_visible, triangle_count, triangle_count - n_visible,
		)
		if progress_callback is not None:
			progress_callback(progress_start + 0.1 * progress_span)

		_log.info(
			"build_projected_intersection_stack: rasterising %d/%d visible triangles "
			"onto %dx%d detector …",
			n_visible, triangle_count, width, height,
		)
		_t_raster = perf_counter()
		vis_idx = np.where(tri_visible)[0]
		all_pixel_indices, all_t_values, all_tri_indices = \
			self._vectorized_rasterize(vis_idx, tri_uvs[vis_idx], context)
		if progress_callback is not None:
			progress_callback(progress_start + 0.85 * progress_span)
		_log.info(
			"build_projected_intersection_stack: rasterisation done in %.3f s (%d hits)",
			perf_counter() - _t_raster, len(all_t_values),
		)

		# Build CSR offsets with np.argsort + np.bincount.
		_t_csr = perf_counter()
		if len(all_pixel_indices) > 0:
			sort_order            = np.argsort(all_pixel_indices, kind="stable")
			sample_pixel_sorted   = all_pixel_indices[sort_order]
			sample_t              = all_t_values[sort_order]
			sample_triangle_index = all_tri_indices[sort_order]
			pixel_hit_counts      = np.bincount(sample_pixel_sorted, minlength=height * width).astype(np.int32)
		else:
			sample_t              = np.empty(0, dtype=np.float64)
			sample_triangle_index = np.empty(0, dtype=np.int32)
			pixel_hit_counts      = np.zeros(height * width, dtype=np.int32)

		pixel_offsets = np.zeros(pixel_hit_counts.shape[0] + 1, dtype=np.int64)
		pixel_offsets[1:] = np.cumsum(pixel_hit_counts, dtype=np.int64)

		total_hits = int(pixel_offsets[-1])
		_t_stack_end = perf_counter()
		_log.info(
			"build_projected_intersection_stack: CSR stack built in %.3f s (%d total hits)",
			_t_stack_end - _t_csr, total_hits,
		)
		self._last_stack_timing = {
			"uv_projection_s": float(_t_raster - _t_proj),
			"rasterize_s": float(_t_csr - _t_raster),
			"csr_s": float(_t_stack_end - _t_csr),
			"total_s": float(_t_stack_end - _t_proj),
			"cache_hit": False,
			"triangle_count": triangle_count,
			"visible_triangle_count": n_visible,
			"detector_shape_hw": (height, width),
			**getattr(self, "_last_raster_counts", {}),
		}
		self._projected_stack_diagnostics[cache_key] = {
			key: value for key, value in self._last_stack_timing.items()
			if key in {"raster_candidates", "inside_candidates", "intersection_count", "visible_triangle_count"}
		}

		stack = ProjectedTrianglePixelStack(
			detector_shape_hw=(height, width),
			pixel_offsets=pixel_offsets.astype(np.int32, copy=False),
			sample_t=sample_t,
			sample_triangle_index=sample_triangle_index,
		)
		if use_cache:
			self._projected_stack_cache[cache_key] = stack
		if progress_callback is not None:
			progress_callback(progress_end)
		return stack

	def uses_direct_integral(self):
		"""Mesh sources always compute integrals analytically per ray."""
		return True

	def _projected_fallback_reason(self, geometry, reference_transform):
		"""Identify detector projection singularities requiring signed BVH crossings."""
		if self.backend != "projected_intersection_list" or geometry is None or not self._vertices_world.size:
			return None
		reference_transform = np.eye(4, dtype=np.float32) if reference_transform is None else np.asarray(reference_transform)
		if geometry.is_cone_beam():
			origin = _transform_point(reference_transform, geometry.source_position_ref)
			normal = _normalize_vector(np.cross(
				_transform_direction(reference_transform, geometry.detector_u_ref),
				_transform_direction(reference_transform, geometry.detector_v_ref),
			))
			if np.all(origin >= self._vertices_world.min(axis=0)) and np.all(origin <= self._vertices_world.max(axis=0)):
				return "runtime focal point lies inside mesh bounds"
			plane_distance = (self._vertices_world - origin) @ normal
		else:
			origin = _transform_point(reference_transform, geometry.detector_origin_ref)
			normal = _normalize_vector(np.cross(
				_transform_direction(reference_transform, geometry.detector_u_ref),
				_transform_direction(reference_transform, geometry.detector_v_ref),
			))
			plane_distance = (self._vertices_world - origin) @ normal
		if float(np.min(plane_distance)) <= 1e-7 and float(np.max(plane_distance)) >= -1e-7:
			return "mesh intersects the projection singularity plane"
		return None

	def _ray_integral_mesh_intervals(self, ray_origins, ray_directions, t_starts, t_ends,
										physics_model, geometry, reference_transform,
										hit_ray_indices, detector_shape_hw, progress_callback,
										progress_fraction, ownership_t_starts=None,
										ownership_t_ends=None):
		"""Integrate shell crossings or complete solid intervals before clipping."""
		count = len(ray_origins)
		ownership_t_starts = t_starts if ownership_t_starts is None else np.asarray(ownership_t_starts, dtype=np.float64)
		ownership_t_ends = t_ends if ownership_t_ends is None else np.asarray(ownership_t_ends, dtype=np.float64)
		values = np.zeros(count, dtype=np.float32)
		physics = self.resolve_physics_model(physics_model)
		mu = float(np.asarray(physics.scalar_to_mu(np.array([
			self.scalar_value * self.scalar_scale + self.scalar_bias], dtype=np.float32)), dtype=np.float32)[0])
		mu *= self.attenuation_multiplier
		if mu <= 0.0 or not count:
			self._last_integral_timing = {"effective_backend": self.backend, "fallback_reason": None}
			return values, 0

		fallback_reason = self._projected_fallback_reason(geometry, reference_transform)
		effective_backend = "analytic_bvh" if fallback_reason else self.backend
		progress_start, progress_end = map(float, progress_fraction)
		# Leave 100 percent to the transport coordinator, which emits it only
		# after source contributions have been assembled into the capture.
		if progress_end >= 1.0:
			progress_end = 0.99
		progress_span = max(0.0, progress_end - progress_start)
		stack_progress_end = progress_start + 0.3 * progress_span
		integration_progress_start = stack_progress_end
		last_progress = progress_start
		def report_progress(fraction):
			nonlocal last_progress
			if progress_callback is None:
				return
			fraction = min(progress_end, max(last_progress, float(fraction)))
			last_progress = fraction
			progress_callback(fraction)
		report_progress(progress_start)
		stack = None
		bvh_prepare_s = 0.0
		if effective_backend == "projected_intersection_list":
			if geometry is None or hit_ray_indices is None or detector_shape_hw is None:
				raise ValueError("Projected mesh backend requires geometry, detector_shape_hw and hit_ray_indices.")
			stack = self.build_projected_intersection_stack(
				geometry, reference_transform, progress_callback=report_progress,
				progress_fraction=(progress_start, stack_progress_end), use_cache=True,
			)
			report_progress(stack_progress_end)
		else:
			# A singularity fallback does not consume any cached projected-stack
			# timings from an earlier request on this source.
			self._last_stack_timing = {}
			bvh_start = perf_counter()
			self._ensure_bvh(progress_callback=report_progress,
				progress_fraction=(progress_start, stack_progress_end))
			bvh_prepare_s = float(perf_counter() - bvh_start)
			report_progress(integration_progress_start)

		work = 0
		start_time = perf_counter()
		debug_enabled = self.debug_export_dir is not None and bool(str(self.debug_export_dir).strip())
		debug_arrays = [np.zeros(count, dtype=np.float32) for _ in range(6)] if debug_enabled else None
		analytic_arrays = None
		if debug_enabled and effective_backend == "projected_intersection_list" and self.debug_compare_analytic:
			self._ensure_bvh()
			analytic_arrays = [np.zeros(count, dtype=np.float32) for _ in range(2)]
		last_progress_clock = perf_counter()
		integration_span = max(0.0, progress_end - integration_progress_start)
		for i, (origin, direction) in enumerate(zip(ray_origins, ray_directions)):
			if progress_callback is not None and perf_counter() - last_progress_clock >= 0.15:
				report_progress(integration_progress_start + integration_span * i / count)
				last_progress_clock = perf_counter()
			if effective_backend == "projected_intersection_list":
				pixel = int(hit_ray_indices[i])
				lo, hi = int(stack.pixel_offsets[pixel]), int(stack.pixel_offsets[pixel + 1])
				t_all = np.asarray(stack.sample_t[lo:hi], dtype=np.float64)
				tri_all = np.asarray(stack.sample_triangle_index[lo:hi], dtype=np.int64)
			else:
				t_all, tri_all = _ray_triangle_intersections_bvh(
					origin, direction, self._triangles_world, self._bvh_nodes,
					include_negative=True, return_indices=True,
				)
				if not t_all.size:
					continue
			if not t_all.size:
				continue
			raw_count = int(t_all.size)
			t_all, tri_all, ambiguous = _merge_surface_crossings(
				t_all, tri_all, self._face_normals_world, direction, return_ambiguous=True,
			)
			topology_intervals = None
			if self.mode == "solid" and t_all.size:
				vertex_ambiguous = _vertex_ambiguous_crossing_mask(
					origin, direction, t_all, tri_all, self._triangles_world, self._faces,
					self._vertex_face_offsets, self._vertex_face_indices, self._face_normals_world,
				)
				if np.any(ambiguous | vertex_ambiguous):
					topology_intervals = _solid_intervals_from_topology(
						origin, direction, t_all, self._triangles_world,
					)
				else:
					t_all, tri_all = t_all[~ambiguous], tri_all[~ambiguous]
			dots = np.asarray(self._face_normals_world[tri_all] @ np.asarray(direction, dtype=np.float64), dtype=np.float64)
			if self.mode == "shell":
				# Shell crossings own the closed physical interval [start, end]. This
				# permits a point broad-phase contact without inflating planar bounds.
				endpoint_tolerance = np.maximum(
					1e-10,
					64.0 * np.finfo(np.float64).eps * np.maximum(1.0, np.abs(t_all)),
				)
				owned = (
					(t_all >= float(ownership_t_starts[i]) - endpoint_tolerance)
					& (t_all <= float(ownership_t_ends[i]) + endpoint_tolerance)
				)
				if self.projected_min_abs_cos > 0.0:
					owned &= np.abs(dots) >= self.projected_min_abs_cos
				path = float(self.shell_thickness_mm * np.sum(
					1.0 / np.maximum(np.abs(dots[owned]), 0.08), dtype=np.float64,
				))
				values[i] = np.float32(mu * path)
				work += int(np.sum(owned))
			else:
				intervals = (
					topology_intervals
					if topology_intervals is not None
					else _solid_intervals_from_crossings(t_all, dots)
				)
				clipped = _clip_solid_intervals(intervals, ownership_t_starts[i], ownership_t_ends[i])
				path = float(np.sum(clipped[:, 1] - clipped[:, 0], dtype=np.float64)) if len(clipped) else 0.0
				values[i] = np.float32(mu * path)
				work += int(t_all.size)
			if debug_arrays is not None:
				debug_arrays[0][i] = raw_count
				debug_arrays[1][i] = t_all.size
				debug_arrays[2][i] = float(t_all.size % 2)
				debug_arrays[3][i] = path
				debug_arrays[4][i] = float(np.max(1.0 / np.maximum(np.abs(dots), 0.08))) if dots.size else 0.0
				debug_arrays[5][i] = float(np.min(np.abs(dots))) if dots.size else 1.0
			if analytic_arrays is not None:
				analytic_t, analytic_tri = _ray_triangle_intersections_bvh(
					origin, direction, self._triangles_world, self._bvh_nodes,
					include_negative=True, return_indices=True,
				)
				analytic_t, analytic_tri, analytic_ambiguous = _merge_surface_crossings(
					analytic_t, analytic_tri, self._face_normals_world, direction,
					return_ambiguous=True,
				)
				analytic_topology_intervals = None
				if self.mode == "solid" and analytic_t.size:
					analytic_ambiguous |= _vertex_ambiguous_crossing_mask(
						origin, direction, analytic_t, analytic_tri,
						self._triangles_world, self._faces, self._vertex_face_offsets,
						self._vertex_face_indices, self._face_normals_world,
					)
					if np.any(analytic_ambiguous):
						analytic_topology_intervals = _solid_intervals_from_topology(
							origin, direction, analytic_t, self._triangles_world,
						)
					else:
						analytic_t, analytic_tri = analytic_t[~analytic_ambiguous], analytic_tri[~analytic_ambiguous]
				analytic_dots = self._face_normals_world[analytic_tri] @ np.asarray(direction, dtype=np.float64)
				analytic_arrays[0][i] = analytic_t.size
				if self.mode == "shell":
					endpoint_tolerance = np.maximum(
						1e-10,
						64.0 * np.finfo(np.float64).eps * np.maximum(1.0, np.abs(analytic_t)),
					)
					analytic_owned = (
						(analytic_t >= ownership_t_starts[i] - endpoint_tolerance)
						& (analytic_t <= ownership_t_ends[i] + endpoint_tolerance)
					)
					if self.projected_min_abs_cos > 0.0:
						analytic_owned &= np.abs(analytic_dots) >= self.projected_min_abs_cos
					analytic_arrays[1][i] = self.shell_thickness_mm * np.sum(
						1.0 / np.maximum(np.abs(analytic_dots[analytic_owned]), 0.08), dtype=np.float64,
					)
				else:
					analytic_intervals = _clip_solid_intervals(
						(
							analytic_topology_intervals
							if analytic_topology_intervals is not None
							else _solid_intervals_from_crossings(analytic_t, analytic_dots)
						),
						ownership_t_starts[i], ownership_t_ends[i],
					)
					analytic_arrays[1][i] = np.sum(
						analytic_intervals[:, 1] - analytic_intervals[:, 0], dtype=np.float64,
					) if len(analytic_intervals) else 0.0
		self._last_integral_timing = {
			"integration_s": float(perf_counter() - start_time),
			"bvh_prepare_s": bvh_prepare_s,
			"effective_backend": effective_backend,
			"fallback_reason": fallback_reason,
		}
		if debug_arrays is not None and detector_shape_hw is not None and hit_ray_indices is not None:
			self._save_projected_debug_maps(
				detector_shape_hw, hit_ray_indices, *debug_arrays,
				analytic_arrays[0] if analytic_arrays is not None else None,
				analytic_arrays[1] if analytic_arrays is not None else None,
				backend_name=effective_backend,
			)
		report_progress(progress_end)
		return values, work

	def ray_integral_world(self, ray_origins, ray_directions, t_starts, t_ends, physics_model, step_mm,
	                      progress_callback=None, progress_fraction=(0.0, 1.0),
	                      geometry=None, reference_transform=None, hit_ray_indices=None, detector_shape_hw=None,
	                      ownership_t_starts=None, ownership_t_ends=None):
		"""Return one simplified per-ray integral by intersecting rays with mesh triangles."""
		# Diagnostics belong to this invocation. Keep valid geometry caches intact,
		# while clearing only the per-occurrence observations before any early return.
		self._last_integral_timing = {
			"integration_s": 0.0, "bvh_prepare_s": 0.0,
			"effective_backend": self.backend, "fallback_reason": None,
		}
		self._last_stack_timing = {}
		self._last_bvh_built_this_call_s = 0.0
		ray_origins = np.asarray(ray_origins, dtype=np.float64)
		ray_directions = np.asarray(ray_directions, dtype=np.float64)
		t_starts = np.asarray(t_starts, dtype=np.float64)
		t_ends = np.asarray(t_ends, dtype=np.float64)
		n_rays = ray_origins.shape[0]
		integrals = np.zeros(n_rays, dtype=np.float32)
		if n_rays == 0 or self._triangles_world.shape[0] == 0:
			return integrals, 0

		# Reuse the current physics model by mapping one synthetic scalar value into
		# a constant attenuation coefficient for the whole mesh material.
		source_physics_model = self.resolve_physics_model(physics_model)
		mu_value = float(np.asarray(
			source_physics_model.scalar_to_mu(np.array([self.scalar_value * self.scalar_scale + self.scalar_bias], dtype=np.float32)),
			dtype=np.float32,
		)[0]) * self.attenuation_multiplier
		if mu_value <= 0.0:
			return integrals, 0
		bvh_was_cached = self._bvh_nodes is not None
		result = self._ray_integral_mesh_intervals(
			ray_origins, ray_directions, t_starts, t_ends, physics_model, geometry,
			reference_transform, hit_ray_indices, detector_shape_hw, progress_callback,
			progress_fraction, ownership_t_starts, ownership_t_ends,
		)
		if not bvh_was_cached and self._bvh_nodes is not None:
			self._last_bvh_built_this_call_s = float(getattr(self, "_last_bvh_build_s", 0.0))
		return result
