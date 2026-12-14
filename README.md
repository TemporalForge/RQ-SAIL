# RQ-SAIL

**Risk-Aware Incremental Learning for Connected Battery Health Monitoring Under Untrusted Updates**

RQ-SAIL addresses battery state-of-health (SOH) estimation under untrusted incremental updates. It integrates risk-aware incremental updating with qualification-gated local input restoration to improve estimation reliability in connected battery health monitoring.

## Installation

Python 3.10 and PyTorch 2.9.1 are recommended. Install the appropriate PyTorch build for your computing environment and the remaining dependencies:

```bash
pip install -r requirements.txt
```

## Datasets

The experiments use eight battery datasets: NASA PCoE, XJTU, Oxford, TJU, CALCE, MIC, HUST, and MATR. Dataset references and acquisition links are provided in `data/references.bib`.

Raw datasets should be obtained from their original providers. Data preprocessing configurations are available in `configs/data/`, and experimental data partitions are recorded in `results/formal/external_protocol_roles_by_seed.csv`.

To prepare a dataset, for example:

```bash
python scripts/prepare_data.py --protocol oxford_v4 --seed 42 --execute
```

Data preparation and incremental training require the corresponding datasets and source model checkpoints. Source models can be trained using the supplied configurations. Exact checkpoint-level reproduction requires the original source model weights.

## Training

Detailed experimental settings, including data preprocessing, model architectures, attack configurations, training hyperparameters, and qualification thresholds, are provided in `configs/`. Experiment entry points and configuration mappings are specified in `configs/run_manifest.json`.

List available NASA experiments:

```bash
python scripts/run_experiment.py --list --scope nasa_ii
```

Run an incremental training experiment:

```bash
python scripts/run_experiment.py --run-id nasa_ii/BT1/RQ-SAIL_Raw/seed_42 --execute
```

The repository includes implementations of RQ-SAIL and the comparative methods, together with configurations for the main experiments, auxiliary attacks, mechanism ablations, and matched-resource comparisons.

## Evaluation

The deployment evaluation script supports raw prediction, local restoration, and qualification-gated restoration.

```bash
python scripts/evaluate_deployment.py --help
```

The evaluation modes `nasa`, `external`, and `matr` correspond to the respective experimental protocols. Use `--raw-only` to evaluate predictions without restoration.

The deployment latency benchmark can be executed using:

```bash
python scripts/benchmark_deployment.py
```

## Reproduce Experimental Results

The numerical results reported in the paper can be recomputed from the supplied run-level statistics:

```bash
python scripts/reproduce_results.py
```

The reproduced statistics are saved in `results/reproduced/`. This procedure does not require model retraining or dataset downloads.

MAE and TPS are reported in SOH percentage points, while ASR and intervention rates are reported as percentages. Standard deviations are computed using the sample standard deviation.

## Repository Structure

| Directory | Description |
|---|---|
| `src/` | Model architectures, incremental learning, restoration, attacks, and evaluation metrics |
| `scripts/` | Data preprocessing, training, deployment evaluation, and result reproduction |
| `configs/` | Experimental configurations and hyperparameters |
| `data/` | Dataset references and preparation resources |
| `results/formal/` | Experimental results and statistical summaries |

## Experimental Protocols

All comparative methods are implemented for the common SOH regression task. The external protocols evaluate incremental updating and deployment restoration under different battery chemistries, temperatures, and operating conditions. Qualification rejection retains the original predictions without restoration.

The experiments follow offline evaluation protocols, including retrospective capacity processing where applicable. The MATR experiments evaluate single-step cross-batch incremental updating.