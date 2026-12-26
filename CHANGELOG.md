# Changelog

All notable changes to GoodVibes are recorded here. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/); versions follow
[Semantic Versioning](https://semver.org/). Output that the compatibility
goldens under `tests/compatibility/` pin is only changed deliberately, and
every such change is listed under **Output changes**.

## [Unreleased]

### Added
- A `charge` column in `--csv` / `--parquet` and `to_dataframe`, next to
  `multiplicity`: each structure's total charge as parsed from the output
  (Gaussian, ORCA, Q-Chem, xtb, ASE extxyz). `ThermoResult` has a matching
  `charge` field (issue #137).
- `filetype` in the `--- # FORMAT` block of a legacy `--graph` PES file:
  `filetype : svg` (or a list such as `png,svg`, or `pdf`) writes
  `Rxn_profile_<name>.<ext>` for each type, SVG with its text kept as
  text. It defaults to png as before and saves even without `dpi`.
  (`--pes-plot` and `goodvibes-profile plot -o` already pick the format
  from the file extension, SVG included.)
- `goodvibes.kinetics`, a small kinetics module (no microkinetics):
  - `eyring_rate`, `barrier_for_rate`, `rate_ratio` and `half_life`;
  - `energy_span(levels, transition_states)`: the Kozuch–Shaik energy span
    model. It gives an `EnergySpan` with the TDTS and TDI, the span (with
    ΔG_r added when the TDTS comes before the TDI), the TOF and each state's
    degree of TOF control;
  - `step_table`: one row per transition state (from, to, barrier, barrier
    from the lowest point before it, step energy, k, half-life);
  - `mikimo_rows` / `write_mikimo_csv`: the `reaction_data.csv` input of
    mikimo, with the points renamed to its `INT0, TS1, …, Prod` convention.

  `Profile.energy_span()`, `Profile.step_table()` and
  `Profile.write_mikimo()` apply them to a document's series at its
  temperature, and `goodvibes-profile kinetics DOC [--span] [--mikimo FILE]
  [-o steps.csv|.md] [--json]` from the shell.
- `goodvibes.si`: a per-structure Supporting Information table (E, the
  single point when one was applied, ZPE, H, T·S, T·qh-S, G, qh-G, the
  imaginary and lowest real modes, the scale factors, the symmetry and
  their sources, the level of theory and the temperature) with a Cartesian
  coordinates appendix. `write_si` writes Markdown, LaTeX, CSV/TSV or
  `.xyz`; `si_rows` gives the rows. `goodvibes --si PATH [--si-units U]`
  writes it from the CLI.
- reaction-profile 1.1: the `selectivity` block (no longer reserved). It
  names competing branch points that share a reference point.
  - `Profile.evaluate_selectivity()` gives each branch's barrier
    (`level(branch) - level(reference)` on a pathway holding both) and
    the Curtin–Hammett populations, for computed and declared series
    alike.
  - Each result has a Curtin–Hammett status. It is `violated` when a
    branch lies at or below the reference, when a deeper point lies
    between the reference and a branch, or when the `interconversion`
    barrier is not below the lowest branch barrier. It is `satisfied`
    when a lower interconversion barrier is given, and `assumed`
    otherwise. Violations, and branches that are not transition states,
    are raised as `SelectivityWarning`.
  - `goodvibes/schemas/reaction-profile-1.1.schema.json` defines the block;
    the 1.0 schema stays published unchanged. Documents are written at the
    oldest version that can express them, so only documents with a
    `selectivity` block are tagged 1.1. A 1.0 document using the key is
    rejected.
  - `goodvibes-profile selectivity` prints, tabulates (`.csv`/`.md`) or
    dumps (`--json`) the results; `goodvibes --pes` prints them after the
    PES tables.
- `SelectivityResult` v2:
  - `major`: the most populated label, the first listed on a tie;
    `preferred` stays as its alias;
  - `ee_signed`: `(p1 - p2) * 100`, positive when the first label is
    major;
  - `ratio`: the major over the runner-up;
  - `ensemble_energies`: `-RT ln Σ exp(-E/RT)` per label;
  - for document selectivities: `name`, `series`, `reference`,
    `barriers`, `curtin_hammett` and `warnings`.

  `selectivity_from_energies` is the shared core.
- `compute_selectivity_batch(jobs, temperatures, s_freq_cutoffs=...,
  conformer_windows=...)` sweeps many selectivity jobs over temperatures,
  entropy cutoffs and conformer energy windows. It parses each file once and
  returns one row per job and condition (a pandas DataFrame, or records).
  `summarize_selectivity` states the nominal value and its range: "ee +95 %
  (94 to 96 % over s_freq_cutoff 50–150 cm⁻¹, conformer window 0–3
  kcal/mol)".
- `plot_boltzmann_histogram` draws conformer populations; several groups
  are pooled into one distribution. `plot_temperature_scan` draws an
  ensemble's thermochemistry, or a profile's point levels, against
  temperature. Both replace the stubs that raised `NotImplementedError`.
- `Profile.diff` / `goodvibes-profile diff OLD NEW` compare two documents
  (points, pathways, series, every level within a tolerance in common
  units, selectivity blocks and annotations). The command exits 1 when
  they differ.
- Provenance on `ThermoResult`: `temperature`, `options` (the resolved
  `ThermoOptions`), `freq_scale_factor`, `zpe_scale_factor`,
  `scale_factor_source` (`user`, `truhlar`, `mlip-unscaled` or
  `none-found`), `symmetry_source` (`output`, `pymsym` or `assumed`) and
  `n_imag` (imaginary modes in the output). An input counts as an MLIP
  (`mlip-unscaled`) when it comes from ASE with a level of theory that names
  no basis set; a QM level run through ASE is looked up and warned about
  like any other. `ThermoOptions` carries
  `scale_factor_source`, so re-evaluations at other temperatures keep it.
  A level of theory missing from the Truhlar database no longer falls back
  to 1.0 silently: the API raises a `goodvibes.thermo.ScaleFactorWarning`
  and the `goodvibes` command prints a notice.
- Per-method thermochemistry options in reaction-profile documents:
  `goodvibes.thermo.by_method` maps a method id to options (`QS`, `QH`,
  cutoffs, `concentration`, scale factors, `solv`, `invert`, `symm`,
  `inertia`) its structures are re-evaluated with, so a DFT and an MLIP
  method can differ in scaling and qRRHO settings within one evaluation.
  `Profile.method_thermo(method)` returns them.
- `QCData.with_single_point(energy, units, method)`: a copy carrying a
  single-point energy that `calc_bbe` applies as it applies a `--spc` one,
  without an output file, for DFT//MLIP composites (`sp_level_of_theory`
  records its level).
- `read_xyz_frames(path)`: every frame of a multi-frame `.xyz` / `.extxyz`
  (a CREST ensemble, an xtb trajectory, MLIP energies written by
  `ase.io.write`) as an energy-only `QCData`. A `ConformerSet` weighted by
  `electronic` accepts energy-only structures, for Boltzmann populations
  and the ensemble energy of such an ensemble; `ThermoVector` arithmetic
  and the rollups carry the missing thermochemistry as None.
- Figure presets: `style.preset` in a reaction-profile document (no longer
  reserved), `plot_profile(preset=...)`, `Profile.plot(preset=...)` and
  `goodvibes-profile plot --preset` size the figure, fonts and line widths
  for one journal column (`single-column`, about 85 mm), a page width
  (`double-column`, about 178 mm) or a 16:9 `slide`. They apply to that
  figure only (an `rc_context`), never to matplotlib globally.
- A series' `uncertainty` is drawn as ± error bars (`uncertainty=False` /
  `--no-uncertainty` to omit them) and kept on `ProfileAxes.uncertainty`.
- SVG figures carry their data. `ProfileAxes.save` to `.svg` keeps text as
  text, gives every bar, connector, value label, error bar, barrier marker
  and legend a stable `id` (`ProfileAxes.element_ids`), and embeds the
  reaction-profile document of what was drawn in a
  `<metadata id="goodvibes-reaction-profile">` element; `load_profile`,
  `goodvibes-profile validate | table | plot` read an SVG back
  (`ProfileAxes.to_document`, `Profile.from_figure`). `embed=False` /
  `--no-embed` leaves it out. SVG output is reproducible (no date, fixed
  id salt).
- Gallery image baselines: `tests/test_gallery_images.py` compares each
  gallery figure's geometry (text hidden, fixed size) with a PNG in
  `tests/baselines/gallery`; regenerate with `GOODVIBES_UPDATE_BASELINES=1`.
  The gallery gains a single-column figure with error bars, and the
  cookbook opens with the CSV-to-figure recipe.
- A gallery of reproducible reaction-profile figures
  (`goodvibes/examples/gallery`, `docs/source/gallery.md`): Δqh-G with every
  conformer, one profile at four temperatures, ΔE / ΔH / Δqh-G on one axes,
  competing transition states in panels, a CSV table, and computed with
  declared values. `build_gallery.py` redraws every figure from compact
  committed inputs (reaction-profile documents with embedded conformers and a
  CSV table), without the program outputs; `tests/test_gallery.py` rebuilds
  them and checks their numbers against the CLI.
- The reaction-profile format, `reaction-profile/1.0` (M2a of the direction
  plan): a tool-independent document for reaction energy profiles (species,
  points with roles and display labels, pathways with a zero and edges,
  methods, computed and declared series, annotations, style, provenance),
  specified in `docs/source/reaction_profile.md` and published as a JSON
  Schema (`goodvibes/schemas/reaction-profile-1.0.schema.json`, CC0) at
  https://goodvibespy.readthedocs.io/en/latest/reaction-profile-1.0.schema.json
  (its `$id`).
  - `goodvibes.profile`: `Profile`, `load_profile`, `validate_document`.
    Reads the explicit form (YAML/JSON), the v2 PES YAML, the legacy
    `--- # PES` text, CSV/TSV tables of relative energies (wide or long) and
    GoodVibes payloads with a `profile` block; `evaluate` fills the computed
    series from thermo data or from embedded conformers (at any
    temperature), `dump`, `to_rows` / `to_dataframe` / `write_table` (CSV,
    Markdown), `plot`, `from_pes_result`.
  - The reference validator checks the JSON Schema's structural rules plus
    the referential ones it cannot express; the conformance kit
    (`tests/profile_conformance/`) pins their agreement. Unknown keys warn
    (error with `strict`); `x-*` keys are preserved; keys reserved for a
    later minor are rejected.
  - `goodvibes --profile PATH` writes the evaluated document;
    `--with-conformers` embeds every structure's parsed data and options
    so the document can be re-evaluated without the output files.
  - `--pes` accepts a reaction-profile document. `--pes-plot` then draws the
    document's own series (declared values, annotations); pathways whose
    points carry only declared values are left out of the Rich tables and
    the `pes` block, with a note. With `--ti` such a document is tabulated
    by the model at every scan temperature (the legacy text path is kept
    for the v2 and legacy formats), and `--graph` refuses it. Its computed
    series that give no temperature are evaluated at the run temperature,
    like the tables and the `pes` block.
  - `goodvibes-profile` (new console script): `validate`, `plot`, `table`,
    `convert`, `evaluate`. It reads documents and tables only, never QC
    outputs.
  - `goodvibes/examples/profiles/`: a minimal document, a CSV table, and the
    azabor profile with embedded conformers (380 KB in place of about 100
    Gaussian outputs) plus the script that regenerates it.
- The profile model (M1 of the direction plan):
  - `ComputedEntry` (a parsed structure plus its `ThermoOptions`, evaluable
    at any temperature and memoised) and `calc_bbe.options`, the resolved
    options kept on every result built through `from_options` /
    `compute_thermo`.
  - `ConformerSet.from_results`, `entries`, `weight_by`, `vectors(T)` and
    the public rollups `populations`, `ensemble_free_energy`, `s_conf`,
    `rollup` and `dedup` (same gates and convention as `--dedup`). A set
    built from real results re-evaluates its conformers at other
    temperatures instead of reusing the base-temperature values.
  - `Point.role` (`reactant | minimum | ts | product`) and `Point.display`;
    `Edge` (`step | barrierless | none`) and `Pathway.edges` /
    `with_edges` / `point`; `Pathway.levels(T, quantity)`. The PES Rich
    table and JSON block now read `Pathway.relative` instead of forming
    the differences themselves.
  - `Series`: a quantity at a temperature, computed from the model or
    declared (typed-in levels that are never re-evaluated, with their own
    units); `PESResult.series`, `default_series`, `merged_order`,
    `levels`, `pathway`, `order`; `merge_point_order`.
  - `plot_profile`: every pathway on one merged x axis (pathways of
    different lengths and branches that share a point line up by label);
    several series on one axes (temperature overlay, ΔE with Δqh-G,
    literature values as hollow markers) with linestyle per series and
    colour per pathway; `layout="panels"`; TS labels above and minima
    below the bar; barrierless edges dotted; returns a `ProfileAxes` with
    the drawn levels, `annotate_barrier` and `save`. `plot_pes` is a thin
    wrapper over it.
  - `goodvibes.output.pes_tables`: the CLI's PES Rich tables as
    `rich.table.Table` objects, usable without `setup_logging`.
- `QCData.from_atoms` and `QCData.from_vibrations`: thermochemistry from an
  ASE `Atoms`, an energy and a vibrational analysis with no output file
  (MLIP workflows). Unit conversion (eV / Hartree / kcal/mol / kJ/mol;
  cm⁻¹ / eV / meV), removal of the translational and rotational modes of a
  3N Hessian, a noise threshold for small imaginary modes, imaginary-mode
  count checks against the declared job type, pymsym symmetry detection,
  isotopic or ASE masses. `compute_batch` accepts `QCData` objects.
- `QCData.level_of_theory` (filled by the `.extxyz` parser and
  `from_atoms`) drives the scale-factor lookup for file-free inputs and
  `ThermoResult.level_of_theory`.
- The most-abundant-isotope mass table now covers every element to
  uranium (was H–Xe).
- Everything above, plus `load_pes`, `QCData`, `ThermoOptions`,
  `calc_bbe`, the quantity registry and `compute_selectivity`, is
  importable from `goodvibes`.
- `CHANGELOG.md`, `CITATION.cff`, `CONTRIBUTING.md`.
- `--strict-spc`, `--dedup-global`, `--pes-plot-quantity` documented in the
  README option table.

### Changed
- The `[test]` extra pins `matplotlib==3.10.9` (the newest release that
  still supports Python 3.10), and the gallery image tests restore
  matplotlib's rc defaults. The image baselines depend on the glyph
  metrics of one matplotlib/FreeType build: 3.11 moved `declared_csv`
  past the tolerance and failed the Python 3.10 job, which got 3.10.
  `declared_csv.png` is regenerated with 3.10.9. The `plot` and `full`
  extras are unchanged.
- README Example 9 uses a reaction-profile document,
  `examples/gconf_ee_boltz/gconf_aminox_cat_profile.yaml`, instead of the
  deprecated `--- # PES` text (`gconf_aminox_cat.yaml`, kept for its tests);
  both give the same levels.
- Python 3.10 or newer is required (3.9 reached end of life in October
  2025); Python 3.14 is tested. CI runs on GitHub Actions only (the
  CircleCI job duplicated the Linux tests and is removed).
- `ROADMAP.md` rewritten around the reaction-profile direction: milestones
  M0 to M2a shipped, M2b to M5 open, the items of the previous roadmap that
  were dropped or reshaped and why, and the example-set policy. The previous
  roadmap stays in git history.
- PyYAML is a core dependency (reaction-profile documents and PES files
  are YAML); `jsonschema` is optional and in the `test` extra; new
  `profile` extra (matplotlib).
- `--nogconf` / `--lowest-only` override the rollup of the `--pes` file
  only when given; without them a reaction-profile document's
  `goodvibes.rollup` is used (the v2 and legacy formats have no rollup
  setting, so their behaviour is unchanged).
- A computed `Series` may carry stored `levels` (an evaluated document);
  `Pathway.levels` skips points without species.
- `plot_pes` no longer rejects pathways of different lengths (they share
  the merged x axis) or `show_conformers=True` with several pathways
  (dots are drawn per pathway in its colour).
- `compute_thermo` leaves an unset `concentration` unresolved in the
  stored `ThermoOptions` (it is still the gas-phase P/RT when evaluated),
  so a result re-evaluated at another temperature gets that temperature's
  standard state. The numbers of a single call are unchanged.
- One removal version for everything deprecated in 4.x: **6.0** (`--ee`,
  `--cache-save`/`--cache-read`, the legacy `--- # PES` format, `--graph`,
  the 15-argument `calc_bbe` constructor). Messages and docs previously
  said v5.0, v5.1, v6.0 or "a future release".
- `docs/source/migration_v5.md` describes the API generation that shipped
  in 4.2-4.4 rather than a future v5.0 release; the cookbook selectivity
  recipe now runs (`{r.file: r.bbe}`), and its `dir:` example no longer
  points at a directory that does not exist.
- pytest configuration in `pyproject.toml`: a `DeprecationWarning` for the
  legacy `calc_bbe` constructor raised from inside `goodvibes` is an error.
- `tests/compatibility/`: 29 CLI goldens (`.dat` and `--json`) that pin the
  user-visible output of the common flag combinations.
- `goodvibes.quantities`: one registry of the quantities GoodVibes tabulates
  or plots (ids, labels, JSON keys, aliases) and `ThermoVector.get()`.
- `plot_pes(quantity=...)` and `--pes-plot-quantity` (alias `--gtype`) to
  draw ΔE, ΔE+ZPE, ΔH, Δqh-H, T·ΔS, ΔG or Δqh-G profiles. Restores the
  `--gtype E` capability added for issue #57 in 2022 and lost in the 4.x
  PES rewrite.
- Energy units `eV` and `hartree` alongside `kcal/mol` and `kJ/mol`
  everywhere a display unit is chosen (`goodvibes.constants.hartree_factor`).
- `goodvibes.utils.parse_temperature_interval` (float `--ti` grids).
- `calc_bbe.qcdata`: the parsed input is kept on the result.

### Fixed
- The density of nitromethane in `solvents.json` was 1.382 g/mL, which is its
  refractive index; it is now 1.1371 g/mL at 20 °C (CRC Handbook of
  Chemistry and Physics, 94th ed., p. 3-414). This changes the solvent
  concentration that `--media nitromethane` uses from 22.6 to 18.6 mol/L.
- The density of o-xylene in `solvents.json` was 0.897 g/mL; it is now
  0.8801 g/mL at 20 °C (Merck Index, 2013, p. 1867).
- The ZPE scale factor (`--zpe-vscal`, `zpe_scale_factor`, or Truhlar's
  `zpe_fac` when the factors are looked up) now reaches H, qh-H, G and
  qh-G. Before, it only changed the ZPE column: the ZPE inside H and G
  was scaled by the harmonic factor, so `--zpe-vscal` on its own seemed
  to do nothing.
- ASE extxyz input without a `zpe` key in the comment line computes
  thermochemistry again: the ZPE is derived from `frequencies`. Before,
  GoodVibes 4.4.0 printed "No frequency information found" for such a
  file even when `frequencies` was present (issue #114). A supplied `zpe`
  is kept as metadata only; the reported ZPE is always recomputed from
  the scaled frequencies, as for every other program. `zpe=0.0` no longer
  makes a molecule lose its rotational terms.
- `--csv`, `--parquet` and `--si` with `--ti` say they were not written
  (they are single-temperature only) instead of skipping silently.
- `kabsch_rmsd` (the RMSD behind `--rmsd_cutoff` and `dedup.rmsd_cutoff`)
  averaged the squared deviation over the 3N coordinates instead of over the
  N atoms, so it reported RMSDs √3 too small and a cutoff behaved as one √3
  times larger. It is now the root-mean-square atomic displacement.
- The caution that a TS "does not have 1 imaginary frequency greater than
  -50 wavenumbers" (and that a ground state has one) counted every
  imaginary mode, so a TS with a small numerical-noise mode was flagged;
  both checks now count only modes beyond -50 cm⁻¹, as they say.
- `--media` matched a file only when its name was the same alias
  (`--media h2o` applied to `H2O.log` but not to `water.log`); any alias of
  the same solvent now matches (`goodvibes.media.canonical_solvent`).
- `plot_profile` gave a series without an explicit linestyle the next style
  in the cycle even when another series had asked for it, so two series
  could both be dotted; default styles now skip the chosen ones.
- `goodvibes/examples/profiles/levels.csv`, referenced by the documentation,
  was never committed (`*.csv` is ignored); CSV files under
  `goodvibes/examples` are now tracked, and the file says its values are
  illustrative.
- `solvents.json` and `scaling_factors.json` were read with the platform's
  default encoding, so importing GoodVibes failed under a non-UTF-8 locale
  (e.g. `LANG=C`); both are now read as UTF-8.
- `plot_pes(show_conformers=True)` placed conformer dots for multi-species
  points tens of thousands of kcal/mol away from the bar; dots now sit at
  the point level plus each conformer's offset from its species rollup.
  `thermo_lookup` is no longer required (ignored with a DeprecationWarning).
- `--ti` truncated temperatures and steps to integers.
- The physical constants were defined in four places.
- A requested single-point correction that could not be applied (missing or
  unparseable `--spc` partner, `--spc link` without a link job, cache without
  the SPC) silently left H and G at the frequency-level energy. It now warns
  (`RuntimeWarning`, and a line in the `.dat`), `ThermoResult.spc_applied`
  records the outcome, and `strict_spc=True` / `--strict-spc` makes it an
  error (`MissingSinglePointError`).
- `--dedup` compared structures across `--label` species and could merge an
  R/S transition-state pair (its gates cannot tell enantiomers apart). It is
  now scoped within each species; `--dedup-global` restores the old scope.
- `invert='auto'` never kept the reaction coordinate of an ASE or Q-Chem
  transition state: those parsers wrote `job_type='TS'` while the rule
  tested for `'TSFreq'`. Both parsers now report `TSFreq` when frequencies
  are present and the rule accepts either spelling.
- `write_thermo_extxyz` wrote an imaginary mode from ASE's complex
  frequency array as `0.0 cm-1`; it now writes `-|ν|`.
- Vibrational scaling factors were not found for the hyphenated Minnesota
  names `MN12-L`, `MN12-SX`, `MN15-L` and `M06-L(DKH2)` (as ORCA and the
  Truhlar tables spell them), so those levels fell back to a factor of 1.0.
  They are now aliases of the database keys `MN12L`, `MN12SX`, `MN15L` and
  `M06L(DKH2)`.
- `parse_hessian` returned a Hessian with `masses=[]` when a Gaussian output
  lacked the per-atom mass lines (or an ORCA `.hess` its `$atoms` block), so
  mass-weighting failed later with an opaque NumPy error. It now raises a
  `ValueError` naming the file.
- The error raised when `--symm` detection is attempted without pymsym told
  every user to `pip install pymsym`, including on Windows, where pymsym has
  no wheels, and for installs that exist but fail to import. It now says
  both.

### Output changes
- H, qh-H, G and qh-G use the ZPE scale factor for the zero-point part
  of the vibrational energy (see **Fixed**). Wherever it differs from the
  harmonic factor (every Truhlar lookup, or `--vscal X --zpe-vscal Y`),
  absolute H and G change by (ZPE − harmonic factor) × unscaled ZPE, e.g.
  0.4 kcal/mol lower for methane at B3LYP/6-31G(d) (0.991 / 0.977);
  relative energies change by the same fraction of ΔZPE. `--vscal X` alone, where
  ZPE inherits X, is unchanged. To reproduce earlier numbers, pass
  `--zpe-vscal` equal to the harmonic factor.
- `--csv` / `--parquet` and `to_dataframe` have an `im_frequency_wn`
  column: the imaginary frequencies (cm⁻¹, space-separated, as `--imag`
  prints them), empty when a structure has none. They were left out of the
  file (#130).
- `--json` / `--export` selectivity results (`selectivity`,
  `selectivity_lowest`) gain `major`, `ee_signed`, `ratio` and
  `ensemble_energies` (additive within the unreleased payload 1.1). With a
  reaction-profile document that has `selectivity` blocks, the payload gains
  a `profile_selectivity` list, and the `.dat` output prints the
  selectivities after the PES tables.
- `--rmsd_cutoff` deduplication compares the corrected RMSD (√3 larger than
  before for the same pair), so fewer pairs fall under a given cutoff.
- The TS / ground-state imaginary-frequency cautions no longer fire for
  modes smaller than 50 cm⁻¹ in magnitude.
- A level of theory with no vibrational scaling factor in the Truhlar
  database adds a `! No vibrational scaling factor found for <level> level
  of theory: frequencies are unscaled (1.0). Set one with --vscal.` line to
  the output (stdout and `.dat`); a run over several levels of theory
  without `--vscal` gets `! No single vibrational scaling factor applies to
  several levels of theory: ...`. The numbers are unchanged.
- `--json` / `--export`: each result's `thermo` block has
  `freq_scale_factor`, `zpe_scale_factor`, `scale_factor_source`,
  `symmetry_source` and `n_imag` keys (additive within schema 1.1, which is
  unreleased).
- `plot_profile` figures: with value labels, the y margin is sized so a
  stack of labels stays inside the axes (it was a fixed 10 %, and labels
  of small figures ran into the title and the x axis); x tick labels that
  would overlap are tilted to 40° (or 90°) instead of 15°. SVGs keep their
  text as `<text>` elements instead of glyph paths.
- `plot_profile` value labels no longer collide. At each point, a label that
  would overlap the one below it (above it, for minima), or sit on another
  series' bar, moves just clear of it, and the y limits grow when a label
  would leave the axes. A value shared by several series of one pathway
  (the 0.0 at the reference) is labelled once. Of the gallery figures, only
  `declared_csv` (close series) changes geometry.
- `--json` / `--export` payloads are schema **1.1**: a `profile` block (the
  evaluated reaction-profile document, without conformers) is added when
  `--pes` is used. 1.0 readers ignore it; `--import` reads 1.0 and 1.1.
  The `.dat` line reporting the JSON file says `schema v1.1`.
- The gconf notice above the PES tables follows the rollup actually used
  (it read the command-line flag, so a document's Boltzmann rollup was
  announced as gconf).
- `--pes --ti`: the PES model is built for the scan, so the `--json` `pes`
  block is now written (one entry per pathway per temperature; it was
  absent) and `--pes-plot` works, overlaying the temperatures on one axes.
  The printed per-temperature PES text is unchanged.
- `--json` / `--export`: the `qcdata` block has a `level_of_theory` key
  (empty for the Gaussian, ORCA, NWChem, Q-Chem and xTB parsers).
- A `--pes` file whose species match no file, or whose pathway names an
  undefined species, ends with a `✗ FATAL ERROR` line instead of a Python
  traceback.
- The `.dat` archive no longer contains terminal escape codes. PES table
  titles (italic) and column headers (bold) were written with ANSI styling
  on ordinary terminals since 4.2; on a dumb terminal (`TERM=dumb`, e.g.
  CircleCI) they were plain, which is why the compatibility goldens passed
  on GitHub Actions and failed on CircleCI. The `.dat` copy of every Rich
  table is now rendered as a plain file on every terminal.
- The CLI prints a `!` deprecation notice (stdout and `.dat`) when `--ee` or
  the legacy `--- # PES` text format is used. The Python
  `DeprecationWarning` for these was attributed to GoodVibes' own modules
  and hidden by the default warning filters, so CLI users never saw it.
- `--json` / `--export`: `thermo.job_type` for an ASE (`.extxyz`) or Q-Chem
  transition state with frequencies is `TSFreq` (was `TS`), matching the
  Gaussian and ORCA parsers.
- `--ti` thermochemistry table: rows are now computed through
  `calc_bbe.from_options` with the same options as the single-temperature
  table, so `--symm` is honoured in the scan (it used to be dropped). Runs
  without `--symm` print identical numbers.
- `--label`/`--selectivity` with `--ti`: populations, ee and ΔΔG at each
  scan temperature are now computed from free energies re-evaluated at
  that temperature; previously the base-temperature free energies were
  reused and only RT in the Boltzmann factor changed. Results at the base
  temperature are unchanged.

## [4.4.0] - 2026-09-19

See the GitHub release notes for this and earlier versions.
