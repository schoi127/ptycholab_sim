"""Project locations used by the revision analysis.

Two environment variables, the same as for the rest of the repository, point to the data:
PTYCHOLAB_SIM_ROOT (simulation project root with campaigns/c03... and campaigns/c04...) and
PTYCHO_PAPER_ROOT (analysis root with local_frc_study/ and _workspace/).  Outputs of the revision
analysis go to PTYCHO_REVISION_OUT, by default revision_oe/results/ next to these scripts.
"""
from pathlib import Path
import copy
import json
import os

_REPO = Path(__file__).resolve().parents[4]
SIM_ROOT = Path(os.environ.setdefault('PTYCHOLAB_SIM_ROOT', str(_REPO / 'simulation_reconstruction')))
OE = Path(os.environ.setdefault('PTYCHO_PAPER_ROOT', str(_REPO / 'evaluation_analysis')))
FINAL = OE / '_workspace/analysis_final_reference_20260929'
LEGACY = OE / 'local_frc_study/20260923-064349'
DISCUSSION = OE / '_workspace/discussion_resolution_gap_20260930'
ANALYSIS = Path(os.environ.get('PTYCHO_REVISION_OUT', str(OE / 'revision_oe' / 'results')))
C03 = SIM_ROOT / 'campaigns/c03_930nm_validation_20260910'
C04 = SIM_ROOT / 'campaigns/c04_oe_revision_20261111'
# Mount points under which the run records store data paths; to_project() maps them into SIM_ROOT.
RECORDED_VOLUMES = ('/Volumes/T9/', '/Volumes/T9_SHARED/')

RECORDED = dict(
    all_final_metrics=FINAL / 'tables/all_final_metrics.csv',
    frc_curves=FINAL / 'tables/frc_curves.csv',
    gt_spectral_correlation=FINAL / 'tables/gt_spectral_correlation.csv',
    fullonly_B_gt_metrics=FINAL / 'tables/fullonly_B_gt_metrics.csv',
    control_metrics=FINAL / 'revision_2/tables/control_metrics.csv',
    control_frc_curves=FINAL / 'revision_2/tables/control_frc_curves.csv',
    mean_metrics=FINAL / 'revision_2/tables/mean_metrics.csv',
    native_gt_metrics=FINAL / 'revision_5/tables/native_gt_metrics.csv',
    frc_metrics_rev5=FINAL / 'revision_5/tables/frc_metrics.csv',
    s2_spectral_fidelity_curves=DISCUSSION / 's2_spectral_fidelity_curves.csv',
    recommended_controls=FINAL / 'revision_2/reports/recommended_controls.json',
    rev3_dataset_manifest=FINAL / 'revision_3/tables/dataset_manifest.csv',
    run_inventory=LEGACY / 'metadata/run_inventory.json',
)


def to_project(p):
    """Map a recorded data path into SIM_ROOT.

    Everything below the recorded project folder ptycholab_v10 is placed below SIM_ROOT; other
    strings are returned unchanged.
    """
    if not p.startswith(RECORDED_VOLUMES):
        return p
    i = p.find('/ptycholab_v10')
    while i >= 0:
        j = i + len('/ptycholab_v10')
        if j == len(p) or p[j] == '/':
            return str(SIM_ROOT).rstrip('/') + p[j:]
        i = p.find('/ptycholab_v10', j)
    return p


def remap(obj):
    """Deep copy of a record with every recorded data path moved into SIM_ROOT (see to_project)."""
    if isinstance(obj, str):
        return to_project(obj)
    if isinstance(obj, dict):
        return {k: remap(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [remap(v) for v in obj]
    return copy.copy(obj)


def load_inventory(scope='primary_c03', eligible_EO=True):
    """Runs of the first-analysis run inventory, with data paths moved into SIM_ROOT."""
    inv = json.loads(RECORDED['run_inventory'].read_text())
    runs = [r for r in inv['runs'] if (scope is None or r['scope'] == scope)
            and (eligible_EO is None or bool(r['eligible_EO']) == eligible_EO)]
    return remap(runs)


def load_controls():
    """The 30 angular-spread/photon-count controls (15 A triplets + 15 pseedB full-only), remapped."""
    m = json.loads(RECORDED['recommended_controls'].read_text())
    return remap(m['recommended_offset_controls'])
