# Code for "Resolution assessment beyond Fourier ring correlation in simulated laboratory X-ray ptychography"

This repository contains the Python code and the run configuration files behind the manuscript "Resolution assessment beyond Fourier ring correlation in simulated laboratory X-ray ptychography" (manuscript submitted to Optics Express). The simulation is modeled on the published conditions of a laboratory hard-X-ray ptychography experiment with a liquid-metal-jet source, including the source spectrum, the angular spread and drift of the source, detector pixel integration and photon counting. The reconstructions use rPIE with the known angular-spread blur, and the evaluation compares the half-data Fourier ring correlation (FRC) of each reconstruction with its phase error with respect to the ground truth (GT).

The repository has two parts. Each part keeps the directory layout of its original project root, because the scripts locate each other and their inputs through relative paths.

1. `simulation_reconstruction/` contains the forward model, the initial-probe and phantom generators, the scripts that wrote the forward and reconstruction configurations and job specifications, the job runner, the CPU/GPU rPIE reconstruction code, and the configuration files of all 60 forward runs and 60 reconstruction runs of the paper.
2. `evaluation_analysis/` contains resampling to the common 116 nm grid, phase extraction, half-data FRC with the half-bit threshold and crossing rule, GT phase errors, ensemble aggregation, the angular-spread and photon-count comparisons, the native-grid evaluation, ring-resolved spectral correlations and the spatial-averaging analysis, together with the dataset manifests that bind the evaluation to the runs.

`MANIFEST.csv` lists every code and configuration file (43 Python files, 304 YAML configuration files and 6 CSV dataset manifests) with its sha256, size in bytes, pipeline stage, role and the paper items that depend on it.

## Revision of the manuscript (November 2026)

The revised manuscript adds new noise realizations and one-off reconstruction experiments (campaign `c04_oe_revision_20261111`) and several analyses requested in review. The forward model and the GPU reconstruction are the versions already in this repository; the revision changed only configurations. The added files are:

| Path | Content |
|:--|:--|
| `simulation_reconstruction/campaigns/c04_oe_revision_20261111/jobs/a100/configs/` | Reconstruction (119) and forward (59) configurations of the revision runs, each derived from a c03 configuration by changing only the keys listed in its header and in `config_diffs.csv`. |
| `.../c04_oe_revision_20261111/jobs/a100/run_manifest.csv` | Run list of the reconstruction server with the status, start and end of every job (218 done, 6 not run). |
| `.../c04_oe_revision_20261111/05_sidecars/truth_positions/` | True scan positions used by the reconstructions that start from them (arms T1 and T2). |
| `.../c04_oe_revision_20261111/jobs/postcheck.py` | Technical acceptance of a finished job: iterations completed, finite arrays, requested setting applied. |
| `simulation_reconstruction/campaigns/c02_batey930_20260907/00_geometry/mode_count_crosscheck.json` | Mode counts of the partially coherent illumination read by the coherence table. |
| `evaluation_analysis/review_analysis/scripts/` | Analysis code of the revision (below). |
| `evaluation_analysis/local_frc_study/metadata/run_inventory.json`, `_workspace/.../controls_and_averages/reports/recommended_controls.json` | Run records of the first analysis that bind the evaluation to the September runs. |
| `evaluation_analysis/_workspace/.../tables/*.csv` and `revision_*/tables/*.csv` (13 tables) | Result tables of the first analysis, read by the revision scripts for cross-checks against the submitted values. |

Run stages of the campaign: P1a-P1c, new half-data reconstructions and realizations of the existing conditions; P3, the two photon-count levels at 150 and 181.818 µrad; P4, the angular-spread series; P5, new realizations of the reference star condition; P2a-P2d, the one-off experiments (true positions with and without position refinement, nominal positions without refinement, 2000 iterations, angular-spread kernel off); R0, server reruns of three first-analysis datasets.

### Analysis code of the revision

`evaluation_analysis/review_analysis/scripts/` uses the same environment variables as the rest of the repository and writes its outputs below `PTYCHO_REVISION_OUT` (default `evaluation_analysis/review_analysis/results/`). `evalchain/` collects the evaluation functions of the first analysis (verbatim copies of functions of the released scripts in `evaluation_analysis/`) for import by the other scripts.

- `confirm/rederive_confirm.py --out <folder>` computes the statistics of the new realizations that decide the statements of Sections 3.1-3.3: membership and fixed order of the realizations of each condition (`rederive_members.py`), half-data FRC crossings with their rank classes, fixed-ring FRC values, circular phase errors, C_GT and C_res', order-statistic medians and bootstrap intervals, the stratified rank permutation test of the photon-count effect, Spearman's rho over the 13 angular widths, and the fine-band analysis of the 417 nm ring with registration. `confirm/rederive_p2.py --out <folder>` computes the one-off experiments. Both read the reconstructions below `PTYCHOLAB_SIM_ROOT` and the run list above.
- Analyses on the data of the first analysis: sub-pixel registration (`run_registration.py <condition>`, `run_registration_bands.py`, `write_registration_tables.py`, `run_ring_fidelity.py`; Sec. 2.5, Supplement 1, S7), FRC sensitivity to smoothing and to the choice of realizations (`run_frc_sensitivity.py`), coherence length, mode number and pinhole tables (`coherence_table.py`; Sec. 2.2), quantities of the ground truth alone (`gt_only_quantities.py`), half-data FRC of the phantoms by region (`phantom_frc_regions.py`, `phantom_object_summary.py`; Sec. 3.4), the angular-series rank correlation (`angular_rank_correlation.py`), convergence over the saved checkpoints and the drift diagnosis (`convergence_checkpoints.py`, `drift_diagnosis.py`; Supplement 1, S8) and the phase-wrap flags (`count_wrap_flags.py`).

The statistics of the new realizations reported in the paper were first computed by a separate evaluation program that also handled the run control of the analysis (frozen inputs, logging); that run-control code is not part of this repository. The scripts in `confirm/` were run on the same data alongside it: run again from this repository on the original data, they reproduce all 9,669 values of the decision statistics and all 824 values of the one-off experiments exactly. Not covered by `confirm/` are a few descriptive tables of that program: the FRC variants with other smoothing, the registration of mean images, the null test with unrelated ground truths for the new realizations and the region analysis of the new phantom realizations. Figure scripts and the generator that wrote the revision configurations are not included; the configurations are given as written.

## Layout

```text
simulation_reconstruction/                         simulation project root (PTYCHOLAB_SIM_ROOT)
  core/
    batey_lmj_ptycho_forward_benchmark_v6_sweep.py  forward model (50 of the 60 forward datasets)
    batey_lmj_rpie_reconstruct_benchmark_v6_4.py    CPU rPIE engine: configuration, I/O, initialization (loaded by rpie_gpu.py)
    gpu/rpie_gpu.py                                 GPU reconstruction: rPIE with blur-aware Richardson-Lucy projection and position refinement
    gpu/run_gpu.py                                  command-line entry point of the reconstruction
    gpu/png_writer.py                               checkpoint image writer (run-time dependency of rpie_gpu.py)
  provenance/forward_engine_5af73dfd/
    batey_lmj_ptycho_forward_benchmark_v6_sweep.py  earlier forward-engine version (the 10 forward datasets at 30-90 urad)
  campaigns/c02_batey930_20260907/                  earlier campaign: initial probe and start of the configuration template chain
    jobs/probe_model_from_geometry.py               geometry-only initial probe
    00_geometry/baseline_v1.yaml                    baseline configuration of the earlier campaign
    configs/forward/paperfov_n72/nohalo__d060.yaml  template from which the 30-90 urad configurations were derived
  campaigns/c03_930nm_validation_20260910/          campaign that produced all datasets of the paper
    jobs/                                           configuration and job generators, job runner and submission helpers
    configs/forward/                                forward configurations passed to the forward model (60) and forward templates
    configs/recon/                                  reconstruction configurations passed to run_gpu.py (60) and the reconstruction template
    20_forward/<run>/used_config.yaml               configuration written by the forward model into each run folder (60)
    30_recon/<run>/<full|even|odd>/used_reconstruction_config.yaml
                                                    configuration written by the reconstruction into each output folder (120)
evaluation_analysis/                                analysis root (PTYCHO_PAPER_ROOT)
  local_frc_study/scripts/                          frc_core, gt_support, study_io (libraries); inventory_runs (dataset binding)
  _workspace/paper_evaluation/
    scripts/                                        evaluate_final (library and base evaluation), evaluate_fullonly_and_checks
    audit/evaluate_archive.py                       HDF5 reader objload() used by evaluate_controls.py
    region_metrics/scripts/                         evaluate_regions
    controls_and_averages/scripts/, reports/        evaluate_averages, evaluate_controls, finalize_average_provenance,
                                                    prepare_control_manifest
    c210_extended_scan/scripts/                     evaluate_c210, check_c210_coordinates
    roi_sampling/scripts/                           evaluate_roi_sampling, select_supported_width
    native_grid_metrics/scripts/                    aggregate_curves, evaluate_native_gt
    controls_and_averages/tables/,                  dataset manifests (CSV)
    c210_extended_scan/tables/, dataset_manifests/tables/
    postprocess_assessment/scripts/                 postprocess_core, evaluate_assessment, summarize_assessment, spectral_validation,
                                                    filter_response
  _workspace/spectral_fidelity_check/               verify_s2_spectral_fidelity
```

## Environment variables

The code finds the project roots, the run outputs and the interpreter for job command lines through four environment variables. Each has a default inside this repository, so none of them has to be set for the code to locate its files and inputs in a fresh copy (output folders that some scripts expect to exist are listed under Running the pipeline); set them to absolute paths without a trailing slash when the code or the run outputs are elsewhere.

| Variable | Meaning | Default |
|---|---|---|
| `PTYCHOLAB_SIM_ROOT` | Simulation project root: the folder that contains `core/` and `campaigns/` and receives the forward and reconstruction outputs. Used by the simulation, reconstruction and evaluation code and by every `${PTYCHOLAB_SIM_ROOT}` path in the configuration files and dataset manifests. | `simulation_reconstruction/` of this repository |
| `PTYCHOLAB_SIM_DATA_ROOT` | Base folder for the forward outputs of the 30 × 30 runs. When the run-family folder `campaigns/c03_930nm_validation_20260910/20_forward/<run family>` does not exist yet, `b30_make_manifest.py` creates `<PTYCHOLAB_SIM_DATA_ROOT>/c03/20_forward/<run family>` and links the run-family folder to it. | value of `PTYCHOLAB_SIM_ROOT` |
| `PTYCHOLAB_SIM_PYTHON` | Interpreter that the generators write into the job command lines executed by the runner. Scripts that start the runner themselves use the interpreter they run under. | interpreter running the generator |
| `PTYCHO_PAPER_ROOT` | Analysis root: the folder that contains `local_frc_study/` and `_workspace/`. The evaluation libraries, the dataset binding `run_inventory.json`, the regression baselines of earlier studies, the base arrays read by `verify_s2_spectral_fidelity.py` and the historical run index are found through it. | `evaluation_analysis/` of this repository |

Path values in the configuration files and in the dataset manifests are written as `${PTYCHOLAB_SIM_ROOT}/...`; the array paths recorded in two JSON columns of `dataset_manifest.csv` are written as `${PTYCHO_PAPER_ROOT}/...` and are not read by the code. Every script that takes a path from one of these files or from a job specification applies `os.path.expandvars` before use, after setting an unset variable to its default. The forward model expands all string values of its configuration when it loads it, `rpie_gpu.py` does the same for every configuration that the reconstruction loads, the generators do the same for the templates they read, and the runner and `fix_and_enqueue.py` expand the path fields and command-line elements of every job specification they read; any other `$NAME` or `${NAME}` in these values is therefore replaced as well when a variable of that name is set. The placeholders are replaced literally: a variable value that ends in a slash puts `//` into the expanded paths, which still resolve to the same files but can change the text of the generated configurations and the job identifiers computed from it. With the variables pointing to the locations used for the original runs, the scripts resolve the same paths, and the generators write the same job command lines and the same configurations as the versions used for the runs, except that the forward configurations carry shortened decision identifiers (see Differences from the versions used for the runs).

Stage scripts of the evaluation write their tables and arrays into their own stage folder and find most inputs relative to it, whereas the libraries and the inputs listed above are found through `PTYCHO_PAPER_ROOT` (except that `inventory_runs.py` writes `run_inventory.json`, and `select_supported_width.py` reads it, relative to their own location). Point `PTYCHO_PAPER_ROOT` to the `evaluation_analysis/` folder whose scripts you run (the default does this), and point `PTYCHOLAB_SIM_ROOT` to the folder that holds the run outputs.

## Requirements

Python 3.10 or later and the packages in `requirements.txt` (NumPy, SciPy, h5py, PyYAML, Matplotlib, scikit-image, tqdm). The GPU reconstruction (`core/gpu/rpie_gpu.py`) additionally needs CuPy for CUDA 12.x and an NVIDIA GPU. The job runner (`campaign_runner.py`) uses `/proc` and `fcntl` and runs on Linux only.

The simulations and reconstructions were run on Linux x86-64 with Python 3.10.19, CUDA 12.1 and an NVIDIA A100 80GB GPU (CuPy 14.2.0); the evaluation was run on macOS arm64 with Python 3.14.4. The package versions of both environments are listed in `requirements.txt`. All files compile with Python 3.10, 3.13 and 3.14.

## Datasets and run configurations

### Paper conditions and run families

The code and the configuration files use internal run-family names. The correspondence with the names used in the paper is:

| Paper condition | Run family (internal) | Realizations | Forward configurations written by | Forward engine | Reconstruction configurations written by |
|---|---|---|---|---|---|
| Reference star condition | `cc_S2_offset_d120_mid` | `seed1`-`seed3`; additional ensemble `seed1_pseedB`-`seed3_pseedB` | `jobs/cc/cc_make_manifest.py` (template `nohalo__d120.yaml`) | `core/` | `jobs/make_family_rl_jobs.py` |
| Broader-spread, lower-count condition | `cc_S3_offset_d182_lo` | `seed1`-`seed5` (Realizations 1-5 are seeds 2, 4, 5, 1, 3); additional ensemble `_pseedB` | `jobs/cc/cc_make_manifest.py` (template `nohalo__d120.yaml`) | `core/` | `jobs/make_family_rl_jobs.py` |
| Extended-scan star | `b30_star_d120_mid` | `seed1`-`seed3`; additional ensemble `_pseedB` | `jobs/b30/b30_make_manifest.py` (template `nohalo__d120.yaml`) | `core/` | `jobs/make_family_rl_jobs.py` |
| Cellular phantom | `b30_N1_cells_d120_mid` | `seed1`, `seed2`; additional ensemble `_pseedB` | `jobs/b30/b30_make_manifest.py` (image: `jobs/b30/b30_make_objects.py`) | `core/` | `jobs/make_family_rl_jobs.py` |
| Curvilinear phantom | `b30_N2_curves_d120_mid` | `seed1`, `seed2`; additional ensemble `_pseedB` | `jobs/b30/b30_make_manifest.py` (image: `jobs/b30/b30_make_objects.py`) | `core/` | `jobs/make_family_rl_jobs.py` |
| Angular-spread series, 30, 45, 60, 75, 90 µrad | `cal_paperfov/nohalo/d030` ... `d090` | Realization 1 = `dXXX` (full data and both halves); Realization 2 = `dXXX_pseedB` (full data) | no preserved script: derived from `campaigns/c02_batey930_20260907/configs/forward/paperfov_n72/nohalo__d060.yaml`, submitted with `jobs/fix_and_enqueue.py` | `provenance/forward_engine_5af73dfd/` | `jobs/make_cal_paperfov_rl_jobs.py` |
| Angular-spread series, 120, 150, 181.818, 220 µrad | `cal_paperfov/nohalo/d120`, `d150`, `d182`, `d220` | as above | `jobs/make_calpf_ext_forward.py` (template `nohalo__d090.yaml`) | `core/` | `jobs/make_calpf_ext_rl_jobs.py` |
| Angular-spread series, 105, 135, 165, 200 µrad | `cal_paperfov/nohalo/d105`, `d135`, `d165`, `d200` | as above | `jobs/make_calpf_conditional_forward.py --kind grid` (template `nohalo__d090.yaml`) | `core/` | `jobs/make_calpf_ext_rl_jobs.py` |
| Photon-count comparison, lower count at 150 and 181.818 µrad | `cal_paperfov/nohalo/d150lo`, `d182lo` | as above | `jobs/make_calpf_conditional_forward.py --kind pblo` (templates `nohalo__d150.yaml`, `nohalo__d182.yaml`) | `core/` | `jobs/make_calpf_ext_rl_jobs.py` |

The higher-count cases of the photon-count comparison are the 150 and 181.818 µrad runs of the angular-spread series (`d150`, `d182`). `seedK` is the internal photon-count seed number, and realizations are numbered by seed except in the broader-spread, lower-count condition. Its primary subset (Realizations 1-3) consists of seeds 2, 4 and 5 and is selected with `evaluate_averages.py --s3-selected 2,4,5`. `_pseedB` marks a full-data run with an independent photon-count seed; these runs form the additional ensembles of the star and phantom conditions (Fig. S4) and Realization 2 of each angular-spread and photon-count condition (Table 4, Figs. 4-5, S6). Each run without `_pseedB` (the A arm) was reconstructed from the full data and from both half datasets; each `_pseedB` run (the B arm) from the full data only.

In the evaluation code the same datasets appear as `S2` (reference star condition), `S3` (broader-spread, lower-count condition), `B30_star` (extended-scan star), `N1` (cellular phantom) and `N2` (curvilinear phantom), with the groups `all_A` (primary ensemble), `all_B` (additional ensemble) and `selected_A` (primary subset). The control identifiers `d030` ... `d220`, `d150lo` and `d182lo` with the variants `A_triplet` and `B_fullonly` are the angular-spread and photon-count conditions. The peripheral regions `R0`-`R7` (displayed as `M0`-`M7`) are Peripheral regions 1-8, and `C210`/`C103` is the central region of the extended-scan star.

The angular FWHM of 120 µrad of the reference star condition is a working value that was chosen in a preliminary step of the simulation campaign, as described in the paper; the code of that step is not part of this repository.

### Configuration files

All configuration files are in `simulation_reconstruction/campaigns/` at their original locations.

- **Forward configurations passed to the forward model** (60): `c03_930nm_validation_20260910/configs/forward/<run family>/seedK[_pseedB].yaml` for the star and phantom conditions and `configs/forward/cal_paperfov/nohalo__dXXX[_pseedB].yaml` for the angular-spread and photon-count conditions.
- **Forward configurations as used** (60): `20_forward/<run>/used_config.yaml`, written by the forward model into each run folder. It equals the configuration passed to the model with the model defaults filled in (the inactive `mixed_state` default keys added and `sweep.enabled: false` removed).
- **Reconstruction configurations passed to `run_gpu.py`** (60): `configs/recon/T8_<run family>_seedK[_pseedB].yaml` for the star and phantom conditions and `configs/recon/T5_calpf_nohalo_dXXX[_pseedB].yaml` for the angular-spread and photon-count conditions.
- **Reconstruction configurations as used** (120): `30_recon/<run>/<full|even|odd>/used_reconstruction_config.yaml`, written by the reconstruction into each output folder; the same file is written into `full/`, `even/` and `odd/` of an A-arm run, and into `full/` of a B-arm run. It differs from the configuration passed to `run_gpu.py` only in `gpu.quiet_progress`, which the `--quiet-progress` flag sets.
- **Reconstruction template**: `configs/recon/T1_L4rl_posrefine.yaml`. All 60 reconstruction configurations derive from it; the generators stop if any key other than the input paths and dataset list, the frame exclusion of the B arm, the checkpoint interval and the output folder differs from it.
- **Forward templates**: `configs/forward/cal_paperfov/nohalo__d120.yaml` (template of the reference star, broader-spread, extended-scan and phantom configurations), `nohalo__d090.yaml` (template of the 105-220 µrad configurations), `nohalo__d150.yaml` and `nohalo__d182.yaml` (templates of the lower-count cases). These four are also run configurations of the angular-spread series. `configs/forward/cal_paperfov/halo__d090.yaml` is the template of a specimen variant with an additional random phase screen that is not part of the paper; `make_calpf_ext_forward.py` and `make_calpf_conditional_forward.py --kind grid` read the templates of both variants in one loop and stop if it is missing.
- **Earlier-campaign configurations**: `c02_batey930_20260907/configs/forward/paperfov_n72/nohalo__d060.yaml`, the configuration from which the 30-90 µrad configurations were derived, and `c02_batey930_20260907/00_geometry/baseline_v1.yaml`, the baseline configuration at the start of the template chain. The comments of the baseline record the sources of the model constants. The baseline is not itself a run configuration: it differs from `nohalo__d060.yaml` in 18 keys, among them the partial-coherence parameterization, the detection-efficiency factor, the star geometry, the stability parameters and the seeds.

The model inputs and settings of Tables 1, 2 and S2 of the paper that are set in the configurations can be read from these files. Derived values quoted in Section S2.1 and Table S2 (the factors of the detection-efficiency factor, the digitized bound on the position corrections, the effective spectral weights and the low-pass transfer) come from derivation scripts and calculations that are not part of this repository.

### Dataset manifests

The dataset manifests bind every evaluated dataset to its run folders, truth files and configuration files.

- `evaluation_analysis/_workspace/paper_evaluation/dataset_manifests/tables/dataset_manifest.csv`: the 30 runs of the star and phantom conditions (A and B arms).
- `.../dataset_manifests/tables/selected_control_manifest.csv`: the 30 runs of the angular-spread series and the photon-count comparison. It is a copy of the table that `prepare_control_manifest.py` writes into `controls_and_averages/tables/` as the record of the control selection, and no script reads it: `evaluate_controls.py` reads the same selection from `controls_and_averages/reports/recommended_controls.json`, which `prepare_control_manifest.py` writes together with the table; the recorded file is included, but it cannot be regenerated (see What is not included).
- `.../dataset_manifests/tables/c210_dataset_manifest.csv`: the central-region binding of the extended-scan star.
- `.../controls_and_averages/tables/dataset_manifest.csv`, `.../c210_extended_scan/tables/dataset_manifest.csv` and `.../c210_extended_scan/tables/c210_dataset_manifest.csv` hold the same content at the locations from which `evaluate_c210.py`, `aggregate_curves.py`, `evaluate_native_gt.py` and `check_c210_coordinates.py` read them. When the evaluation chain is run from the beginning, `finalize_average_provenance.py` rewrites the first file, the copy step before `evaluate_c210.py` (see Part 2) replaces the second, and `evaluate_c210.py` rewrites the third.

The hash columns of the manifests (for example `forward_config_sha256` and `reconstruction_config_sha256`) record the configuration files as they were used for the runs, before the path values were written as `${...}` placeholders and before the decision identifiers in the notes of the forward configurations were shortened. The recorded forward-configuration hashes of the 50 runs outside the 30-90 µrad series therefore cannot be recomputed from the released files, even with the original paths in place of the placeholders.

## Running the pipeline

### Part 1: simulation and reconstruction

The forward model and the reconstruction can be run directly on a released configuration. Both write their outputs, including a new `used_config.yaml` or `used_reconstruction_config.yaml` with expanded paths, into the folder given by `output.out_root` of the configuration; to keep the released copies, work in a copy of `simulation_reconstruction/` and point `PTYCHOLAB_SIM_ROOT` to it.

```bash
cd simulation_reconstruction

# initial probe, read by every reconstruction configuration
python campaigns/c02_batey930_20260907/jobs/probe_model_from_geometry.py \
    --out campaigns/c02_batey930_20260907/00_geometry/probe_model/probe_geom_model.h5

# phantom images of the cellular and curvilinear phantoms (see Notes and known limitations)
python campaigns/c03_930nm_validation_20260910/jobs/b30/b30_make_objects.py

# one forward run
python core/batey_lmj_ptycho_forward_benchmark_v6_sweep.py \
    campaigns/c03_930nm_validation_20260910/configs/forward/cc_S2_offset_d120_mid/seed1.yaml

# reconstruction of the A arm (full data and both halves) and of the B arm (full data only)
CUDA_VISIBLE_DEVICES=0 python core/gpu/run_gpu.py \
    campaigns/c03_930nm_validation_20260910/configs/recon/T8_cc_S2_offset_d120_mid_seed1.yaml \
    --datasets h5_full h5_half_A h5_half_B --device 0 --quiet-progress
CUDA_VISIBLE_DEVICES=0 python core/gpu/run_gpu.py \
    campaigns/c03_930nm_validation_20260910/configs/recon/T8_cc_S2_offset_d120_mid_seed1_pseedB.yaml \
    --datasets h5_full --device 0 --quiet-progress
```

The 10 forward runs at 30-90 µrad were computed with `provenance/forward_engine_5af73dfd/batey_lmj_ptycho_forward_benchmark_v6_sweep.py`, which is called in the same way. For the runs of the paper, the generators wrote the configurations and the job specifications and submitted the specifications to the job runner, which launched every forward and reconstruction job. Most generators submit through `jobs/_enqueue.py` (`--enqueue`). The 30-90 µrad reconstruction generator appends its specifications directly to `jobs/queue.jsonl`, and the job specifications of the ten forward runs at 30-90 µrad, whose configurations have no preserved generator, were checked and submitted with `jobs/fix_and_enqueue.py`. The calls used for the runs were as follows; the exact arguments of the first `cc_make_manifest.py` and `b30_make_manifest.py` calls (stage pilot) and of the `make_calpf_ext_forward.py`, `fix_and_enqueue.py` and `make_cal_paperfov_rl_jobs.py` calls were not recorded. In a fresh copy, create the folder `qa/` before the first `cc_make_manifest.py` call, which writes its experiment manifest there without creating the folder.

```bash
cd simulation_reconstruction/campaigns/c03_930nm_validation_20260910

# job runner (Linux; jobs directory jobs/; slot limits can be changed while it runs through jobs/limits.json)
python jobs/campaign_runner.py --daemon
python jobs/campaign_runner.py --status

# forward configurations and job submission
mkdir -p qa                                                               # output folder of cc_make_manifest.py
python jobs/cc/cc_make_manifest.py --write --stage pilot --enqueue       # then --stage rest
python jobs/b30/b30_make_manifest.py --enqueue                            # first call (stage pilot); then --stage star_rest and --stage objects
python jobs/make_calpf_ext_forward.py --enqueue --rungs d120 d150 d182 d220
python jobs/make_calpf_conditional_forward.py --kind grid --enqueue
python jobs/make_calpf_conditional_forward.py --kind pblo --arm nohalo --rung d150 --enqueue   # and --rung d182
python jobs/fix_and_enqueue.py <forward_job_specs.jsonl> --campaign c03_930nm_validation_20260910

# reconstruction configurations and job submission (after the forward runs)
python jobs/make_family_rl_jobs.py --family cc_S2_offset_d120_mid --cases seed1 --emit both --priority 10 --enqueue
python jobs/make_cal_paperfov_rl_jobs.py --emit both --enqueue
python jobs/make_calpf_ext_rl_jobs.py --rungs nohalo/d120 --emit both --enqueue
```

`make_family_rl_jobs.py` was called once per run family and seed, with priorities between 5 and 35; the priority sets the order in which the runner starts the jobs and enters neither the configurations nor the job identifiers. `make_calpf_ext_rl_jobs.py` was called five times, each time with a group of rungs; the first call is shown, and the other four groups also contained rungs of the phase-screen variant (`halo`), which is not part of the paper. The reconstruction generators read the forward job identifiers from `jobs/queue.jsonl` (the 30-220 µrad generators also read `jobs/state.json`); the runner writes both files when the forward jobs are submitted and run. All three reconstruction generators load `rpie_gpu.py` and therefore need CuPy even for a dry run, and they write their configurations only together with `--enqueue`. Without `--write` or `--enqueue` the generators only print what they would do.

### Part 2: evaluation

The evaluation reads the reconstructions and truth maps of the runs from `PTYCHOLAB_SIM_ROOT` and writes tables, arrays and reports into the stage folders of `evaluation_analysis/`. The stages were run in this order:

```bash
cd evaluation_analysis
python local_frc_study/scripts/inventory_runs.py          # dataset binding: metadata/run_inventory.json

cd _workspace/paper_evaluation
python scripts/evaluate_final.py                                            # base evaluation of the primary runs
python scripts/evaluate_fullonly_and_checks.py                              # additional (B-arm) ensembles
python audit/evaluate_archive.py                                            # tables/archive_postanalysis.csv (regression reference)
python region_metrics/scripts/evaluate_regions.py
python controls_and_averages/reports/prepare_control_manifest.py
python controls_and_averages/scripts/evaluate_controls.py
python controls_and_averages/scripts/evaluate_averages.py --s3-selected 2,4,5
python controls_and_averages/scripts/finalize_average_provenance.py
# copy controls_and_averages/tables, controls_and_averages/arrays, controls_and_averages/arrays_control and
# controls_and_averages/arrays_source_flux into c210_extended_scan/ (no script)
python c210_extended_scan/scripts/evaluate_c210.py
python c210_extended_scan/scripts/check_c210_coordinates.py
python roi_sampling/scripts/evaluate_roi_sampling.py
python roi_sampling/scripts/select_supported_width.py
python roi_sampling/scripts/evaluate_roi_sampling.py --selected-support-extension
python ../spectral_fidelity_check/verify_s2_spectral_fidelity.py
python native_grid_metrics/scripts/aggregate_curves.py
python native_grid_metrics/scripts/evaluate_native_gt.py
mkdir -p postprocess_assessment/{figures_supp,tables,reports,arrays}   # output folders of the post-processing scripts
python postprocess_assessment/scripts/filter_response.py
python postprocess_assessment/scripts/spectral_validation.py
python postprocess_assessment/scripts/evaluate_assessment.py
python postprocess_assessment/scripts/summarize_assessment.py
```

The stages that use the evaluation library import `evaluate_final.py`, directly or through `postprocess_core.py`, and `evaluate_final.py` adds `local_frc_study/scripts/` under `PTYCHO_PAPER_ROOT` to the module search path, so no `PYTHONPATH` setting is needed. Four steps of the original chain are not scripts in this repository:

1. Stage folders were seeded by copying the outputs of earlier stages. Before `evaluate_c210.py` ran, `c210_extended_scan/` received copies of `controls_and_averages/tables/`, `controls_and_averages/arrays/`, `controls_and_averages/arrays_control/` and `controls_and_averages/arrays_source_flux/`; `aggregate_curves.py` reads four of these copies (`individual_frc_curves.csv`, `dataset_manifest.csv`, `control_frc_curves.csv`, `control_summary.json`) and `evaluate_native_gt.py` reads `dataset_manifest.csv`. In the same way, `native_grid_metrics/` received copies of the `c210_extended_scan` tables and arrays, and the published tables were taken from `dataset_manifests/tables/`, a copy of `native_grid_metrics/tables/` apart from figure-annotation tables. The copies change no values.
2. A later step (`update_frc_bands.py`, not included) rewrote the A-arm mean-image arrays and `mean_metrics.csv` in `c210_extended_scan/` in place. It changed only FRC band fields: in the arrays it replaced the keys `band_min`, `band_max` and `band_valid` by `band_sd_*`, `seed_frc_ma3_*` and an outside-band flag, and in `mean_metrics.csv` it rewrote the column `mean_FRC_outside_individual_band_bins`. The fields used by the paper are unchanged, but arrays and tables regenerated with this repository carry the earlier band fields.
3. Table S4 (`m_pattern_ranges_figure.csv`) and the geometry arrays of Fig. S11 (`arrays_geometry/M*_w103_geometry.npz`) were extracted from outputs of `evaluate_roi_sampling.py` by a step that was not preserved; their values equal those of its `roi_geometry.csv` and arrays.
4. The main() of `evaluate_archive.py` reads audit inventories that were made by tools not included here; its output `archive_postanalysis.csv` serves only as a regression reference in `evaluate_controls.py`. A later step (`finalize_numerical_sources.py`, not included) appended extremum coordinates to `roi_geometry_revision5.csv`; the region centres that the post-processing reads from it were not changed.

Several stages also need inputs that are not part of this repository (see What is not included): `inventory_runs.py` reads the historical run index; `evaluate_final.py`, `evaluate_fullonly_and_checks.py`, `evaluate_regions.py` and `evaluate_c210.py` read regression baselines or cached arrays of earlier studies; `evaluate_c210.py` and `evaluate_roi_sampling.py` read the frozen region protocols when they start; `evaluate_controls.py` needs `archive_postanalysis.csv` and `recommended_controls.json`, which the main() of `evaluate_archive.py` and `prepare_control_manifest.py` make from the audit inventories and from the run-metadata inventory, respectively; and `spectral_validation.py` and `evaluate_assessment.py` read the post-processing input inventory.

The dataset binding also covers runs outside the paper. `inventory_runs.py` binds the 40 runs that the original campaign predefined as its core set (scope `primary_c03`): 16 of them are runs of the paper, and 24 are not (run families `cc_S1_center_d120_mid`, `cc_S4_center_d182_lo`, `cc_S5_center_d182_mid`, `cc_O1_bb_d120_mid`, `cc_O1_bb_d182_lo`, `cc_O2_ms_d120_mid`, `cc_O2_ms_d182_lo` and `cal_center_nohalo/d120`, whose configurations are not included; `cc_make_manifest.py` writes those of the `cc_` families). `inventory_runs.py` compares the forward configurations of seed 1 of these `cc_` run families and stops if one of them is missing, `evaluate_final.py` evaluates the core runs that are present, and the matched-seed contrasts at the end of `evaluate_fullonly_and_checks.py` need seeds 1-3 of `cc_S1_center_d120_mid`, `cc_S4_center_d182_lo` and `cc_S5_center_d182_mid`.

### Where the paper's numbers come from

| Paper item | Script(s) |
|---|---|
| Table 3, 116 nm rows and individual ranges; RMSE/MAE columns of Table S1; Table S3; mean images of Figs. 3(a-f), S3 and S11 | `controls_and_averages/scripts/evaluate_averages.py` (inputs from `evaluate_regions.py`, `evaluate_final.py`) |
| Table 3, native rows; Fig. 6 | `native_grid_metrics/scripts/evaluate_native_gt.py` |
| Table 4; Figs. 4, 5, S5 and S6, including the FRC curves of Figs. 4, 5 and S5 | `controls_and_averages/scripts/evaluate_controls.py` (selection by `prepare_control_manifest.py`) |
| FRC columns of Table S1; FRC curves of Figs. S1, S2, S9 and S12(g,h) | `native_grid_metrics/scripts/aggregate_curves.py` (per-realization curves from `evaluate_averages.py` and, for the regions, `evaluate_roi_sampling.py`) |
| Fig. 3(g-i); Fig. S10; ring correlations of Section 3.1 | `_workspace/spectral_fidelity_check/verify_s2_spectral_fidelity.py` (crossing values, and the individual FRC curves of Fig. S10, from `aggregate_curves.py`) |
| Additional ensembles (Fig. S4) | `scripts/evaluate_fullonly_and_checks.py`, then the same chain as above |
| Table S4; geometry of Fig. S11 | `roi_sampling/scripts/evaluate_roi_sampling.py` (extracted by a step that was not preserved; see above) |
| Enlarged 131 × 131 peripheral fields (Fig. S9, Section S5) | `roi_sampling/scripts/select_supported_width.py`, then `evaluate_roi_sampling.py --selected-support-extension` |
| Table S5 | `roi_sampling/scripts/evaluate_roi_sampling.py` (central-region FRC curves), `c210_extended_scan/scripts/evaluate_c210.py` (annular metrics), `native_grid_metrics/scripts/aggregate_curves.py` (aggregation) |
| Figs. S8 and S12 (images and annular metrics) | `c210_extended_scan/scripts/evaluate_c210.py`; angular profiles of Fig. S8 from `check_c210_coordinates.py` |
| Section S6; Table S6; Figs. S13, S14 | `postprocess_assessment/scripts/` (`postprocess_core.py`, `evaluate_assessment.py`, `summarize_assessment.py`, `spectral_validation.py`, `filter_response.py`) |

All FRC values and crossings are computed with `local_frc_study/scripts/frc_core.py`.

## What is not included

- **Data.** Raw and reconstructed data are not part of this repository: the forward outputs (detector frames of the full and half datasets, open-beam image, `simulation_summary.json`, count statistics, positions, removed positions, stability timeline), the truth maps (`truth_object_maps.h5`), the reconstructions (`reconstruction.h5` of the full data and both halves), the initial probe file `probe_geom_model.h5` (regenerated by `probe_model_from_geometry.py`), the phantom images `N1_cells.npy` and `N2_curves.npy`, and the arrays and tables written by the evaluation stages. They can be obtained from the authors upon reasonable request.
- **Figure-generation code and manuscript tooling.**
- **Code of the auxiliary source-flux comparisons (Fig. S7).** Their forward configurations and launcher, their reconstruction configurations and the forward-engine version used for them are not included. The evaluation scripts still contain the branches that evaluated these runs (`evaluate_controls.py`, `prepare_control_manifest.py`, and the `_flux` case names in `evaluate_assessment.py`).
- **Run records and further inputs.** The runner's job records, the experiment manifests and configuration indexes that the forward generators read and update (they create new ones when none exist), the frozen region protocols `C210_PROTOCOL.json` and `ROI_PROTOCOL.json`, the regression baselines and cached arrays of earlier studies read by `evaluate_final.py`, `evaluate_fullonly_and_checks.py` (`local_frc_study/metadata/analysis_runs.json` and the arrays it lists), `evaluate_regions.py` and `evaluate_c210.py`, the historical run index read by `inventory_runs.py` (`paper_audit/evidence/HISTORICAL_RUN_INDEX.csv` under `PTYCHO_PAPER_ROOT`), the run-metadata inventory `controls_and_averages/reports/star_config_evidence.json` read by `prepare_control_manifest.py`, the audit inventories read by the main() of `evaluate_archive.py`, and the post-processing input inventory `postprocess_assessment/tables/reconstruction_input_inventory.csv` read by `evaluate_assessment.py` and `spectral_validation.py`. Without the run-metadata inventory the control selection `recommended_controls.json` cannot be regenerated (the recorded file is included), and without the audit inventories the input `archive_postanalysis.csv` of `evaluate_controls.py` cannot be made, so `evaluate_controls.py`, which produces Table 4 and Figs. 4, 5, S5 and S6, cannot be run.
- **Auxiliary scripts outside the computational chain.** Batch scripts that issued the generator calls and ran intermediate checks, the hook that the runner called after each job to delete intermediate checkpoint files (the final reconstructions read by the evaluation were not touched), archive-audit tools, the two later steps named above, and the scripts that derived model inputs. The configurations, job specifications and results are fully determined by the generators, the runner and the engines in this repository.

## Differences from the versions used for the runs

The files in this repository differ from the versions that produced the published datasets and numbers only in path handling, comments and descriptive text, and in the names of three status labels. Absolute paths of the original computers were replaced by the environment variables described above (in the code) or by `${...}` placeholders (in the configuration files and dataset manifests). `remap()` in `inventory_runs.py`, which maps paths recorded in the historical run index and in archived run records into `PTYCHOLAB_SIM_ROOT`, now finds the project folder `ptycholab_v10` in a recorded path instead of comparing it with the root folders of the original computers; for every path recorded on those computers the result is the same, and paths below `PTYCHOLAB_SIM_ROOT` are kept. The interpreter written into job command lines is taken from `PTYCHOLAB_SIM_PYTHON`, and comments, docstrings and descriptive text (log messages and free-text provenance fields written to output files) were edited, with non-English text translated into English. Decision identifiers in the notes of the forward configurations and in the generators are given as campaign and decision numbers only (for example `C03-082`), and three status labels of the averaging step were renamed (`author_confirmed`, `author_confirmed_posthoc`, `GT_only_author_scope`; see Notes and known limitations). Numerical code, numerical parameters and keys, and every configuration value other than paths and free-text notes, are unchanged. The CPU rPIE engine, `run_gpu.py`, the initial-probe generator and 11 of the evaluation scripts are byte-identical to the versions used for the runs. This has the following consequences when the code is run again:

- The forward model records the md5 and sha256 of its own file in `simulation_summary.json`, and `inventory_runs.py` records its sha256 in `run_inventory.json`; the released versions record their own hashes, which differ from those in the archived outputs. The configuration hashes in the dataset manifests refer to the configuration files as used for the runs.
- The generators compute job identifiers from the configurations they write, with paths expanded. Every forward configuration that the generators write carries a shortened decision identifier (`C03-082` or `C03-086`, directly or through its template), so it differs from the archived configuration, and its job identifier, which hashes the configuration bytes, differs from the recorded one. The reconstruction configurations and their job identifiers are unchanged, but their job specifications name the new forward identifiers as dependencies when the forward jobs were submitted by the released generators. The released configuration files keep the line breaks of the archived notes, whereas the generators and the forward model write the shortened notes with the line breaks chosen by the YAML writer, so regenerated configurations and new `used_config.yaml` files can also differ from the released files in these line breaks. For a job specification without an identifier, the runner derives one from the bytes of the configuration and input files it names, so a released configuration with `${...}` placeholders submitted directly receives a different identifier. For the same reason, `b30_make_manifest.py` refuses to proceed when it finds an experiment manifest from the original runs, whose recorded template and engine hashes differ from the released files.
- `rpie_gpu.py` verifies the md5 of the CPU rPIE engine before loading it; the engine is unchanged, so the check holds. The variables in configuration files are expanded by `rpie_gpu.py`; the command line of the CPU engine itself, which none of the 60 reconstructions used, does not expand them.
- Free-text provenance fields written by a few evaluation steps (for example the protocol descriptions in `averaging_protocol.json` and `evaluation_protocol.json`) and by `make_calpf_ext_forward.py` (`index_ext.json`) differ in wording from the archived outputs.

## Notes and known limitations

- Running a generator with `--write` or `--enqueue` rewrites the configuration files at their locations in this repository with expanded absolute paths. `cc_make_manifest.py` also writes configurations of run families that are not part of the paper, and `make_calpf_ext_forward.py` and `make_calpf_conditional_forward.py --kind grid` also write those of the phase-screen variant (`halo`). `make_calpf_conditional_forward.py` refuses to overwrite the configuration of a run whose forward output already exists if the existing text, with variables expanded, differs from the text it would write. The released configurations of the 105-200 µrad runs equal the generated text, whereas those of the lower-count runs (`d150lo`, `d182lo` and their `_pseedB` runs) differ from it in the line breaks of two notes; remove such a configuration file before regenerating it.
- `b30_make_objects.py` reads two development objects for a distinctness check and fails without them; they are not included. The phantom images used for the runs are part of the data.
- `fix_and_enqueue.py` defaults to the earlier campaign (`--campaign c02_batey930_20260907`); pass `--campaign c03_930nm_validation_20260910` for the runs of the paper.
- `evaluate_final.py` main() reads the regression baselines of earlier studies without checking that they exist, `evaluate_controls.py` reads `tables/archive_postanalysis.csv` when it starts, and `check_c210_coordinates.py` rewrites `c210_summary.json` in place. `evaluate_roi_sampling.py` is run twice, and `evaluate_averages.py` builds the primary subset of the broader-spread, lower-count condition only with `--s3-selected 2,4,5`. `verify_s2_spectral_fidelity.py` imports the private helper `_geometry` of `frc_core.py`.
- The main() of `evaluate_archive.py` maps recorded paths into `PTYCHOLAB_SIM_ROOT` at the first occurrence of `/ptycholab_v10/` and is not used for the paper. Two post-processing scripts set `MPLCONFIGDIR=/tmp/ptycho_ma116_mpl` when the variable is unset.
- Some text written by the code is out of date. The forward model's module docstring and the notes it writes into `simulation_summary.json` describe odd/even sub-frame half datasets and placeholder optical constants, whereas the runs used binomial thinning and tabulated optical constants (xraydb 4.5.8) given as numbers in the configurations; `rpie_gpu.py` writes a matching half-split note and names the half outputs `even` and `odd`. `make_calpf_ext_rl_jobs.py` names another generator in the header line of the configurations it writes.
- Comments, configuration notes and some status values carry internal identifiers: decision numbers, campaign and run-family names, and references to internal documents that are not part of this repository. The status values `author_confirmed`, which the averaging step writes into `averaging_protocol.json` and `summary.json`, and `author_confirmed_posthoc`, found in the dataset manifests, denote the post-hoc selection of the primary subset of the broader-spread, lower-count condition by the authors (Supplement 1, Section S1), and `GT_only_author_scope` marks the phantom datasets, which are evaluated against GT only. The archived evaluation outputs carry earlier names of these three labels.

## License

License: to be added by the authors.
