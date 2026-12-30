# StarPerf-THR

Traffic-Aware ISL Rewiring and Distributed Routing in LEO Satellite Networks

[IEEE conference manuscript](paper/main.pdf) · [LaTeX source](paper/main.tex) · [StarPerf upstream](https://github.com/SpaceNetLab/StarPerf_Simulator) · [Original documentation](STARPERF.md)

The experiment separates the effect of changing inter-satellite links from the effect of routing on those links. THR uses a predicted demand snapshot to score local changes. The distributed distance vector selects minimum-hop paths; downstream pressure breaks ties among those paths. Intent prioritizes announcements for the destination groups associated with new links.

## Quick start

Use Python 3.10 from the repository root. The research experiments do not require STK, a GPU, an external H5 file, or the full StarPerf dependency set.

```bash
python -m venv .venv
# Windows PowerShell: .venv\Scripts\Activate.ps1
# Linux/macOS: source .venv/bin/activate
python -m pip install -r requirements-thr.txt
python -m unittest discover -s tests
python run_thr.py --slot 17
```

The default run rebuilds the LSL and THR graphs and evaluates six topology/routing combinations. It checks throughput, mean hops and propagation delay against 18 archived values. A successful run writes `results/17_9_1p30.json`. A full slot can take several minutes. The reference values are used only for the final check.

## Reproduction

| Command | Study |
| --- | --- |
| `python run_thr.py --study matrix --all` | 100 slots, five environments, 1,800 method-slot records |
| `python run_thr.py --study budget --all` | First 20 slots, 13 budgets, two routing policies |
| `python run_thr.py --study intent --all` | 100 slots, ordinary, random and intent priority |
| `python run_thr.py --study cutover --all` | 100 slots, two control bandwidths and three policies |

Replace `--all` with `--slot 17` for a single case. The matrix skips completed files. For other studies, run one slot at a time to resume an interrupted batch. The full experiments are CPU-intensive. The code writes per-slot JSON, not the published figures. To rebuild the paper, run `pdflatex main.tex` twice inside `paper/` with IEEEtran installed.

## Data and implementation

- `inputs/slots.json` defines the exact sample order. The compressed files contain numerical position arrays, predicted and realized synthetic OD triplets, fixed offered rates, and the previous THR graph for cutover. The cutover model uses recorded planning times, not a benchmark of the host running the replay.
- `data/ground_demand/regions_200.json` and `data/GS.json` define endpoints. Forecasts are frozen inputs; this release does not retrain the predictor or regenerate the original population model.
- `src/XML_constellation/topology_pipeline/resilient/lhr/` implements THR. The original internal names LHR and LHPR are retained in code. The sibling `lhpr/` directory implements neighbor announcements, pressure and forwarding.
- `run_thr.py` handles the capacity audit and paired evaluation. `intent.py` implements pre-convergence and cutover. Steady-state forwarding uses zero extra hops. The separate cutover experiment enables successor advertisements and a two-hop budget for pressure feedback.
- `prepare.py` is an extraction utility for the original workspace, not a prerequisite for the supplied inputs. It requires the original H5, OD and calibration files, and previous topology snapshots. Do not run it on a standalone clone.

## Scope and attribution

Based on StarPerf 2.0, upstream commit `009f2eb722c52b621a038904246be76ae906d993`. StarPerf is distributed under BSD-2-Clause; see the upstream documentation. This research snapshot is not an official StarPerf release. The original simulator and its examples have separate installation requirements. The study uses synthetic demand, a fixed failure set and a simulated control plane, not live satellite traces.
