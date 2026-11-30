"""Evaluation functions of the October analysis, importable by the revision scripts.

The ``_v_*`` modules are unchanged copies of functions from the released October scripts;
``procedures.py`` turns the steps that sat inside their main() into functions, and ``registry.py``
records the reported values.  Usage from a script in review_analysis/scripts: ``import evalchain as ec``.
"""
from . import paths
from .paths import remap, load_inventory, load_controls, RECORDED, C03, C04, ANALYSIS
# functions copied from the October scripts
from ._v_frc_core import calculate_frc, halfbit, cutoff_from_curve, _geometry
from ._v_study_io import load_triplet, phase_input, native_slice, fixed_rois, crop
from ._v_gt_support import load_truth
from ._v_evaluate_final import (weights, phasefield, smooth, public_status, gt_metrics, aligned_display,
                                all_crossings, stats, label, readcsv, selfcheck, WINDOWS)
from ._v_evaluate_averages import unwrap_self, phase_metrics, frc_from_halves
from ._v_aggregate_curves import aggregate
from ._v_evaluate_archive import objload
from ._v_evaluate_fullonly import read_object
# October procedures rewritten as functions
from .procedures import (GRID146, PIXEL_NM, NBINS, RING_16, RING_36, BAND_C, BAND_F, STATUS_PUBLIC, RANK_CLASS,
                         ring_table, fixed_ring_values, ring_index_for_period, run_spec, engine_of, resampler,
                         evaluate_triplet_116, evaluate_fullonly_116, load_control_116, evaluate_control,
                         native_c297_individual, native_c297_metrics, native_c297_mean, spectral_fidelity,
                         curve_record, mean_curve_crossing, mean_image_group, b30_region_members)
from . import registry

__version__ = '1.0.0'
# agreement required when reproducing recorded values of the October analysis
TOLERANCE = dict(correlation=1e-9, rmse_rad=1e-9, crossing_nm=0.02, status='exact')
