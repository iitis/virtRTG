"""Vectorized primary attenuation integration for prepared X-ray ray batches."""

from __future__ import annotations

from dataclasses import dataclass
from time import perf_counter

import numpy as np

from .xraySource import MeshXRaySource, VolumetricXRaySource, XRaySampleSource


TRANSPORT_BATCH_SIZE = 4096


@dataclass
class XRayTransportResult:
	"""Hold flattened primary integrals and integration diagnostics.

	Integral arrays use detector C-order flattening and contain one value per
	pixel, including zeroes for pixels excluded by clipping or exposure. Keeping
	this representation avoids scattering hit-ray results back to detector maps
	inside the projector and preserves its existing accumulation order.
	"""

	total_primary_integral: np.ndarray
	per_source_primary_integrals: list[np.ndarray]
	total_work_count: int
	traced_pixels: int
	phase_timings: dict
	per_source_stats: list


class XRayTransportModel:
	"""Integrate attenuation over already generated and clipped world-space rays."""

	def __init__(self, sample_sources: list[XRaySampleSource]):
		"""Retain the selected source adapters in their scene order."""
		self.sample_sources = sample_sources

	def integrate(
		self,
		*,
		geometry,
		physics_model,
		reference_transform,
		ray_origins,
		ray_directions,
		t_starts,
		t_ends,
		hit_mask,
		hit_indices,
		detector_shape_hw,
		step_mm,
		progress_callback=None,
		ownership_t_starts=None,
		ownership_t_ends=None,
		mesh_candidate_mask=None,
	) -> XRayTransportResult:
		"""Integrate direct and sampled sources over prepared rays.

		Ray origins/directions and interval bounds are full detector-flattened
		arrays. ``hit_mask`` and ascending C-order ``hit_indices`` describe the
		already clipped rays. Direct adapters receive only the indexed hit rows;
		sampled adapters retain the existing batched depth-step loop.
		"""
		completion_callback = progress_callback
		last_progress = 0.0
		if completion_callback is not None:
			def report_intermediate(value):
				"""Keep backend progress monotonic and below coordinator completion."""
				nonlocal last_progress
				last_progress = min(float(np.nextafter(1.0, 0.0)), max(last_progress, float(value)))
				completion_callback(last_progress)
			progress_callback = report_intermediate
		pixel_count = int(ray_origins.shape[0])
		ownership_t_starts = t_starts if ownership_t_starts is None else ownership_t_starts
		ownership_t_ends = t_ends if ownership_t_ends is None else ownership_t_ends
		mesh_candidate_mask = (
			hit_mask if mesh_candidate_mask is None else np.asarray(mesh_candidate_mask, dtype=bool)
		)
		projection_flat = np.zeros(pixel_count, dtype=np.float32)
		per_source_projection_flat = [
			np.zeros(pixel_count, dtype=np.float32)
			for _ in self.sample_sources
		]
		total_sample_count = 0
		traced_pixels = int(np.sum(hit_mask))
		mesh_candidate_indices = np.flatnonzero(mesh_candidate_mask)
		phase_timings: dict = {}
		per_source_stats: list = [
			{
				"source_index": source_index,
				"label": source_display_label(source),
				"source_type": type(source).__name__,
				"elapsed_s": 0.0,
				"work_count": 0,
			}
			for source_index, source in enumerate(self.sample_sources)
		]

		if traced_pixels > 0 or mesh_candidate_indices.size > 0:
			direct_sources = [(i, s) for i, s in enumerate(self.sample_sources) if s.uses_direct_integral()]
			volume_sources = [
				(i, s) for i, s in enumerate(self.sample_sources)
				if isinstance(s, VolumetricXRaySource) and not s.uses_direct_integral()
			]
			generic_sources = [(i, s) for i, s in enumerate(self.sample_sources)
				if not isinstance(s, VolumetricXRaySource) and not s.uses_direct_integral()]
			has_after_direct = bool(volume_sources or generic_sources)
			direct_progress_end = (0.6 if has_after_direct else 1.0) if direct_sources else 0.0
			volume_progress_end = 0.85 if volume_sources and generic_sources else 1.0
			_t_direct_start = perf_counter()
			for direct_execution_index, (scene_source_index, source) in enumerate(direct_sources):
				source_physics_model = source.resolve_physics_model(physics_model)
				source_work_count = 0
				source_executed = False
				_t_src_start = perf_counter()
				source_hit_indices = (
					mesh_candidate_indices if isinstance(source, MeshXRaySource) else hit_indices
				)
				source_traced_pixels = int(len(source_hit_indices))
				# Keep mesh adapters on their established single call so the
				# projected-intersection backend builds its detector stack only once.
				direct_batch_size = (
					TRANSPORT_BATCH_SIZE if isinstance(source, VolumetricXRaySource)
					else max(1, source_traced_pixels)
				)
				for batch_start in range(0, source_traced_pixels, direct_batch_size):
					indices = np.asarray(
						source_hit_indices[batch_start:batch_start + direct_batch_size], dtype=np.intp,
					)
					starts = np.asarray(t_starts[indices], dtype=np.float64)
					ends = np.asarray(t_ends[indices], dtype=np.float64)
					clip_support = getattr(source, "clip_ray_intervals", None)
					# Siddon clips its arbitrary caller interval internally; avoid
					# repeating the same volume support intersection here.
					if callable(clip_support) and not isinstance(source, VolumetricXRaySource):
						starts, ends, active = clip_support(ray_origins[indices], ray_directions[indices], starts, ends)
						indices = indices[active]
						starts, ends = starts[active], ends[active]
					if not len(indices):
						continue
					progress_start = direct_progress_end * (direct_execution_index + batch_start / max(source_traced_pixels, 1)) / max(len(direct_sources), 1)
					progress_end = direct_progress_end * (
						direct_execution_index + min(batch_start + direct_batch_size, source_traced_pixels) / max(source_traced_pixels, 1)
					) / max(len(direct_sources), 1)
					mesh_ownership = ({
						"ownership_t_starts": np.asarray(ownership_t_starts[indices], dtype=np.float64),
						"ownership_t_ends": np.asarray(ownership_t_ends[indices], dtype=np.float64),
					} if isinstance(source, MeshXRaySource)
						and type(source).ray_integral_world is MeshXRaySource.ray_integral_world else {})
					result = source.ray_integral_world(
						ray_origins=ray_origins[indices], ray_directions=ray_directions[indices],
						t_starts=starts, t_ends=ends, physics_model=source_physics_model,
						step_mm=step_mm, progress_callback=progress_callback,
						progress_fraction=(progress_start, progress_end),
						geometry=geometry, reference_transform=reference_transform,
						hit_ray_indices=indices, detector_shape_hw=detector_shape_hw,
						**mesh_ownership,
					)
					source_executed = True
					values, work = result
					values = np.asarray(values, dtype=np.float32)
					per_source_projection_flat[scene_source_index][indices] += values
					source_work_count += int(work)
				total_sample_count += source_work_count
				stat = per_source_stats[scene_source_index]
				stat["elapsed_s"] = float(perf_counter() - _t_src_start)
				stat["work_count"] = source_work_count
				if source_executed and isinstance(source, VolumetricXRaySource):
					stat["volume_backend"] = source.volume_backend
					stat["interpolation"] = source.interpolation
				if source_executed and isinstance(source, MeshXRaySource):
					mesh_timing = getattr(source, "_last_integral_timing", {})
					stat["backend"] = source.backend
					stat["effective_backend"] = mesh_timing.get("effective_backend", source.backend)
					stat["fallback_reason"] = mesh_timing.get("fallback_reason")
					stat["mode"] = source.mode
					stat["triangle_count"] = int(source._triangles_world.shape[0])
					if hasattr(source, "_last_bvh_built_this_call_s"):
						stat["bvh_build_s"] = float(source._last_bvh_built_this_call_s)
					if hasattr(source, "_last_stack_timing"):
						stat["stack_build_s"] = float(source._last_stack_timing.get("total_s", 0.0))
						stat["stack_uv_projection_s"] = float(source._last_stack_timing.get("uv_projection_s", 0.0))
						stat["stack_rasterize_s"] = float(source._last_stack_timing.get("rasterize_s", 0.0))
						stat["stack_csr_s"] = float(source._last_stack_timing.get("csr_s", 0.0))
						stat["projected_stack_cache_hit"] = bool(source._last_stack_timing.get("cache_hit", False))
						for count_name in (
							"triangle_count", "visible_triangle_count", "raster_candidates",
							"inside_candidates", "intersection_count",
						):
							if count_name in source._last_stack_timing:
								stat[count_name] = int(source._last_stack_timing[count_name])
					if hasattr(source, "_last_integral_timing"):
						stat["integration_s"] = float(source._last_integral_timing.get("integration_s", 0.0))
						stat["bvh_prepare_s"] = float(source._last_integral_timing.get("bvh_prepare_s", 0.0))
				if progress_callback is not None:
					direct_fraction = direct_progress_end * (direct_execution_index + 1) / max(len(direct_sources), 1)
					progress_callback(min(direct_fraction, 0.99) if direct_fraction >= 1.0 else direct_fraction)
			phase_timings["direct_sources_total"] = float(perf_counter() - _t_direct_start)

			_t_marching_start = perf_counter()
			for volume_execution_index, (scene_source_index, source) in enumerate(volume_sources):
				source_physics_model = source.resolve_physics_model(physics_model)
				source_work_count = 0
				_t_source = perf_counter()
				cubic_coefficients = None
				cubic_coefficients_ready = False
				can_prepare_cubic = (
					type(source).sample_attenuation_world is VolumetricXRaySource.sample_attenuation_world
					and type(source).sample_scalar_world is VolumetricXRaySource.sample_scalar_world
					and "sample_attenuation_world" not in source.__dict__
					and "sample_scalar_world" not in source.__dict__
				)
				batch_count = (traced_pixels + TRANSPORT_BATCH_SIZE - 1) // TRANSPORT_BATCH_SIZE
				for batch_index, batch_start in enumerate(range(0, traced_pixels, TRANSPORT_BATCH_SIZE)):
					indices = np.asarray(
						hit_indices[batch_start:batch_start + TRANSPORT_BATCH_SIZE], dtype=np.intp,
					)
					starts, ends, active = source.clip_ray_intervals(
						ray_origins[indices], ray_directions[indices],
						t_starts[indices], t_ends[indices],
					)
					indices, starts, ends = indices[active], starts[active], ends[active]
					if not len(indices):
						if progress_callback is not None:
							batch_fraction = (batch_index + 1) / batch_count
							source_fraction = (volume_execution_index + batch_fraction) / max(len(volume_sources), 1)
							progress_callback(direct_progress_end + (volume_progress_end - direct_progress_end) * source_fraction)
						continue
					lengths = ends - starts
					batch_integral = np.zeros(len(indices), dtype=np.float64)
					quotients = lengths / float(step_mm)
					nearest = np.rint(quotients)
					exact_multiple = np.abs(quotients - nearest) <= (
						8.0 * np.finfo(np.float64).eps * np.maximum(1.0, np.abs(quotients))
					)
					counts = np.where(exact_multiple, nearest, np.ceil(quotients)).astype(np.int64)
					counts = np.where(lengths > 0.0, np.maximum(counts, 1), 0)
					segment_count = int(counts.max(initial=0))
					if (segment_count and source.interpolation == "cubic" and can_prepare_cubic
							and not cubic_coefficients_ready):
						cubic_coefficients = source._prepare_cubic_coefficients()
						cubic_coefficients_ready = True
					segment_stride = max(1, segment_count // 20)
					for segment_index in range(segment_count):
						active_local = np.flatnonzero(counts > segment_index)
						if not active_local.size:
							continue
						local_start = starts[active_local] + segment_index * float(step_mm)
						weight = np.minimum(float(step_mm), ends[active_local] - local_start)
						positive = weight > 0.0
						active_local = active_local[positive]
						weight = weight[positive]
						if not active_local.size:
							continue
						local_start = local_start[positive]
						midpoint = local_start + 0.5 * weight
						active_indices = indices[active_local]
						points = ray_origins[active_indices].astype(np.float64) + (
							midpoint[:, None] * ray_directions[active_indices].astype(np.float64)
						)
						if cubic_coefficients is not None:
							mu_values = source._sample_attenuation_world(
								points, source_physics_model, cubic_coefficients=cubic_coefficients,
							)
						else:
							mu_values = source.sample_attenuation_world(points, source_physics_model)
						mu = np.asarray(mu_values, dtype=np.float64)
						increment = mu * weight
						batch_integral[active_local] += increment
						source_work_count += len(active_indices)
						if (progress_callback is not None and segment_count
								and ((segment_index + 1) % segment_stride == 0 or segment_index + 1 == segment_count)):
							batch_fraction = (batch_index + (segment_index + 1) / segment_count) / batch_count
							source_fraction = (volume_execution_index + batch_fraction) / max(len(volume_sources), 1)
							progress_callback(direct_progress_end + (volume_progress_end - direct_progress_end) * source_fraction)
					per_source_projection_flat[scene_source_index][indices] += batch_integral.astype(np.float32)
					if progress_callback is not None and segment_count == 0:
						batch_fraction = (batch_index + 1) / batch_count
						source_fraction = (volume_execution_index + batch_fraction) / max(len(volume_sources), 1)
						progress_callback(direct_progress_end + (volume_progress_end - direct_progress_end) * source_fraction)
				total_sample_count += source_work_count
				stat = per_source_stats[scene_source_index]
				stat.update({
					"elapsed_s": float(perf_counter() - _t_source),
					"work_count": source_work_count,
					"volume_shape": tuple(int(x) for x in source._volume.shape),
					"interpolation": source.interpolation,
					"volume_backend": source.volume_backend,
				})
			# March generic adapters from their own bounded intervals. Their AABB is
			# part of the XRaySampleSource contract and makes the sample phase local.
			if generic_sources and traced_pixels > 0:
				generic_start = volume_progress_end if volume_sources else direct_progress_end
				for generic_execution_index, (scene_source_index, source) in enumerate(generic_sources):
					_t_generic_source = perf_counter()
					source_work_count = 0
					starts, ends = np.asarray(t_starts, dtype=np.float64), np.asarray(t_ends, dtype=np.float64)
					source_hit = np.asarray(hit_mask, dtype=bool).copy()
					clip_support = getattr(source, "clip_ray_intervals", None)
					if callable(clip_support):
						starts, ends, source_hit = clip_support(ray_origins, ray_directions, starts, ends)
						source_hit &= hit_mask
					else:
						bounds = source.bounds_world()
						if bounds is None or bounds[0] is None or bounds[1] is None:
							source_hit[:] = False
						else:
							bounds_start, bounds_end, bounds_hit = _ray_aabb_intersections(
								ray_origins, ray_directions, bounds[0], bounds[1],
							)
							starts = np.maximum(starts, bounds_start)
							ends = np.minimum(ends, bounds_end)
							source_hit &= bounds_hit
					# Point contacts are useful broad-phase candidates for discrete
					# meshes, but sampled adapters integrate only positive-length spans.
					starts = np.asarray(starts, dtype=np.float64)
					ends = np.asarray(ends, dtype=np.float64)
					source_hit &= np.isfinite(starts) & np.isfinite(ends) & (ends > starts)
					counts = np.zeros(len(starts), dtype=np.int64)
					active_intervals = np.flatnonzero(source_hit)
					lengths = ends[active_intervals] - starts[active_intervals]
					quotients = lengths / float(step_mm)
					nearest = np.rint(quotients)
					exact_multiple = np.abs(quotients - nearest) <= (
						8.0 * np.finfo(np.float64).eps * np.maximum(1.0, np.abs(quotients))
					)
					active_counts = np.maximum(1, np.where(exact_multiple, nearest, np.ceil(quotients)).astype(np.int64))
					counts[active_intervals] = active_counts
					segment_count = int(counts.max(initial=0))
					segment_stride = max(1, segment_count // 20)
					for segment_index in range(segment_count):
						active = np.flatnonzero(source_hit & (counts > segment_index))
						local_start = starts[active] + segment_index * float(step_mm)
						weight = np.minimum(float(step_mm), ends[active] - local_start)
						positive = weight > 0.0
						active, local_start, weight = active[positive], local_start[positive], weight[positive]
						if active.size:
							points = ray_origins[active].astype(np.float64) + (
								(local_start + 0.5 * weight)[:, None] * ray_directions[active].astype(np.float64)
							)
							mu = np.asarray(source.sample_attenuation_world(
								points, source.resolve_physics_model(physics_model)), dtype=np.float64)
							per_source_projection_flat[scene_source_index][active] += (mu * weight).astype(np.float32)
							source_work_count += len(active)
						if progress_callback is not None and segment_count and (
								(segment_index + 1) % segment_stride == 0 or segment_index + 1 == segment_count):
							source_fraction = (generic_execution_index + (segment_index + 1) / segment_count) / max(len(generic_sources), 1)
							progress_callback(generic_start + (1.0 - generic_start) * source_fraction)
					total_sample_count += source_work_count
					stat = per_source_stats[scene_source_index]
					stat["elapsed_s"] = float(perf_counter() - _t_generic_source)
					stat["work_count"] = source_work_count
			phase_timings["marching_total"] = float(perf_counter() - _t_marching_start)

			for source_integrals in per_source_projection_flat:
				projection_flat += source_integrals

		if completion_callback is not None:
			# Report completion only after all source contributions are assembled.
			# Empty captures skip the transport work branch but still complete.
			completion_callback(1.0)

		return XRayTransportResult(
			total_primary_integral=projection_flat,
			per_source_primary_integrals=per_source_projection_flat,
			total_work_count=total_sample_count,
			traced_pixels=traced_pixels,
			phase_timings=phase_timings,
			per_source_stats=per_source_stats,
		)


def source_display_label(source):
	"""Return the same stable display label used for one projection occurrence."""
	label = getattr(source, "projection_label", None)
	if label is None:
		underlying = getattr(source, "mesh", None) or getattr(source, "volumetric", None)
		label = getattr(underlying, "label", None) if underlying is not None else None
	if label is None:
		label = type(source).__name__
	return str(label)


def _ray_aabb_intersections(ray_origins, ray_directions, box_min, box_max):
	"""Return forward-agnostic ray intervals through one source world AABB."""
	origins = np.asarray(ray_origins, dtype=np.float64)
	directions = np.asarray(ray_directions, dtype=np.float64)
	minimum = np.asarray(box_min, dtype=np.float64)
	maximum = np.asarray(box_max, dtype=np.float64)
	starts = np.full(len(origins), -np.inf, dtype=np.float64)
	ends = np.full(len(origins), np.inf, dtype=np.float64)
	hit = np.ones(len(origins), dtype=bool)
	for axis in range(3):
		parallel = directions[:, axis] == 0.0
		hit &= ~(parallel & ((origins[:, axis] < minimum[axis]) | (origins[:, axis] > maximum[axis])))
		safe_direction = np.where(parallel, 1.0, directions[:, axis])
		near = (minimum[axis] - origins[:, axis]) / safe_direction
		far = (maximum[axis] - origins[:, axis]) / safe_direction
		starts = np.maximum(starts, np.where(parallel, -np.inf, np.minimum(near, far)))
		ends = np.minimum(ends, np.where(parallel, np.inf, np.maximum(near, far)))
		hit &= ends >= starts
	return starts, ends, hit
