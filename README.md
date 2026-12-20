# Quantum-secured federated intrusion detection for 6G-enabled IoT networks

Code and results of the article

> N. Kalkil, H. Moumen, Y. Achouri. *Quantum-secured federated intrusion detection for 6G-enabled IoT networks
> using generative balancing and a diffusion-trained classifier.* Submitted to *Discover Internet of Things*
> (revised version, under review).

An attack detector for IoT network flows is trained by federated averaging (FedAvg) over five clients. Every
transfer of the model between a client and the server is encrypted and authenticated with a key agreed by a
**simulated** BB84 quantum key distribution (QKD) protocol with finite-key post-processing. The experiments use
the network part of the ToN-IoT dataset.

| Stage | What it does | Where it is |
|---|---|---|
| Encoding | top-K one-hot, frequency encoding, log and Min-Max scaling | `src/data/` |
| Balancing | conditional VAE (CVAE) that generates neighbours of real minority flows | `src/balancing/`, `src/models/vae.py` |
| Features | supervised 1D-CNN autoencoder and piecewise-linear encoding (PLE) | `src/features/`, `src/models/cnn_autoencoder.py` |
| Classifier | residual MLP trained on diffusion-noised inputs, with an auxiliary attack-category head | `src/models/diffusion_classifier.py` |
| Federation | FedAvg (also FedProx, median, trimmed mean, Krum), 5 clients | `src/federated/` |
| Key agreement and protection | BB84 with finite-key analysis, then SHA-256 keystream + HMAC, or AES-256-GCM | `src/security/` |

With the default setting (`federated.stages: central` in the configuration), only the classifier is federated
and the first stages are fitted on the pooled training flows. With `federated.stages: federated`, no raw flow or
label is pooled at any stage.

---

## 1. Repository layout

```
qkd-federated-ids/
├── README.md                  this file
├── MODEL_VERIFICATION.md      each model component checked against a reference implementation
├── config.yaml                main configuration (EXACT protocol)
├── config_strict.yaml         same, STRICT protocol
├── requirements.txt           Python packages (minimum versions)
├── requirements-lock.txt      exact versions used to produce results_r1/
├── main.py                    one complete run of the proposed pipeline
├── evaluate.py                reloads a saved model and recomputes its metrics (no training)
├── run_all.py                 reproduces every result of the article
├── src/                       the framework (data, balancing, features, models, federated, security, utils)
├── experiments/               scripts of the study: runs, tables, figures, QKD analysis, overhead
├── tests/                     unit tests (pytest)
├── manuscript_figures/        PGFPlots sources of Figs. 6 to 8 of the article
├── data/raw/                  put the dataset here (not included, see Section 3)
├── results_r1/                ALL RESULTS OF THE ARTICLE (see Section 5)
└── results/                   outputs of the first version, kept only for the duplicate audit (Section 5.6)
```

## 2. Requirements and installation

* Python 3.10 or later (the results were produced with Python 3.13).
* A CPU is enough; no GPU is needed.
* Windows, Linux or macOS.

**Windows (PowerShell or Command Prompt)**

```bat
git clone https://github.com/achouriyoucef112-beep/qkd-federated-ids.git
cd qkd-federated-ids
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

**Linux or macOS**

```bash
git clone https://github.com/achouriyoucef112-beep/qkd-federated-ids.git
cd qkd-federated-ids
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

To install the exact versions used for the article, replace the last line by
`pip install -r requirements-lock.txt --extra-index-url https://download.pytorch.org/whl/cpu`.

## 3. Dataset

The dataset is not distributed with this repository. Download the *Train_Test* network file of ToN-IoT
(211,043 flows, 44 columns) from the creators of the dataset
(UNSW Canberra, <https://research.unsw.edu.au/projects/toniot-datasets>) and save it as

```
data/raw/ToN_IoT.csv
```

You can check that it is the same file as ours:

```bash
# Windows
certutil -hashfile data\raw\ToN_IoT.csv SHA256
# Linux / macOS
sha256sum data/raw/ToN_IoT.csv
```

Expected SHA-256: `26ddc513552de36de6428b2e578efaed2b57504c716dfba847cc0109a64e1974`

The ToN-IoT datasets are free for academic research; their terms of use are given on the page above.

## 4. How to run

All commands are run from the root folder of the repository, with the virtual environment activated.
Durations were measured on a 2.1 GHz CPU.

### 4.1 Check the installation (about one minute, no dataset needed)

```bash
python -m pytest tests
```

The 94 tests check the federated aggregation rules, the leakage controls of the splits, the statistics, the BB84
simulation, the finite-key bound and the model components against their reference implementations.

### 4.2 One complete run of the proposed pipeline (about 12 minutes)

```bash
python main.py --config config.yaml
```

This trains the proposed framework once (EXACT protocol, seed 42) and writes the model, its metrics and its
figures to `results_r1/main/`. Use `--config config_strict.yaml` for the STRICT protocol
(output in `results_r1/main_strict/`).

### 4.3 Evaluate the saved model (no training)

```bash
python evaluate.py --checkpoint results_r1/main/model_binary.pt
```

The checkpoint stores the fitted feature extractor, so the metrics are recomputed without training anything.

### 4.4 Reproduce every result of the article

```bash
python run_all.py --workers 2      # all 360 training runs, about 8 hours of CPU time in total
python run_all.py --quick          # one seed, STRICT protocol only: a fast check of the whole chain
python run_all.py --only qkd tables   # selected steps only
```

`run_all.py` runs, in order: the duplicate audit (`leakage`), the QKD analysis (`qkd`), all training runs
(`study`), one full run with its figures (`main`), the reload of its checkpoint (`evaluate`), the overhead
measurements (`overhead`) and finally the tables, figures and summary (`tables`). Finished runs are kept, so the
same command resumes after an interruption. Increase `--workers` on a machine with more cores.

### 4.5 Run selected experiments

Every training run is a job *(protocol, variant, seed)*:

```bash
python -m experiments.study --list
python -m experiments.study --protocols strict --variants proposed e2e_iid --seeds 42 7 --workers 2
```

Then rebuild the tables, figures and summary from the stored runs:

```bash
python -m experiments.tables
python -m experiments.make_figures
python -m experiments.summary
```

### 4.6 Figures 6 to 8 of the article

Each file in `manuscript_figures/` is a stand-alone LaTeX document with its data inside. Compile it with
`pdflatex fig6.tex` (and likewise for `fig7.tex` and `fig8.tex`).

## 5. Where the results are: `results_r1/`

`results_r1/` holds every result reported in the revised article. Nothing in it needs to be recomputed to
check the article.

```
results_r1/
├── SUMMARY.md          all result tables in one readable file (start here)
├── tables/             the same results as CSV files, one per table
├── figures/            figures generated from the tables (PDF and PNG)
├── main/               the single complete run of Section 4.2, with the saved model
├── exact/              one folder per method or variant, one result file per seed
├── strict/             same, STRICT protocol (ablation, federation and security runs are here)
├── session/            same, SESSION protocol (5 folds)
├── host/               same, HOST protocol (5 folds)
└── logs/               logs of the runs
```

### 5.1 `SUMMARY.md`

Every table of the study in Markdown, with means, standard deviations, confidence intervals and adjusted
p-values. Open it on GitHub to read the results without running anything.

### 5.2 `tables/` (CSV)

| File | Content |
|---|---|
| `metrics_summary.csv` | test metrics of every method and variant, mean, standard deviation and 95 % interval over the seeds |
| `metrics_by_seed.csv` | the same metrics for every single run (360 rows) |
| `paired_comparisons.csv` | paired differences with the proposed classifier: corrected interval, Holm-adjusted p-value, host-pair bootstrap |
| `per_class.csv` | precision, recall and F1-score of the normal and attack classes |
| `fixed_far.csv` | attack detection rate at false alarm rates of 0.1 %, 0.5 % and 1 % |
| `detection_by_category.csv` | share of correctly classified flows per attack category |
| `inference_options.csv` | head blend and local memory evaluated on the same trained models |
| `selected_models.csv` | the round, weights and options chosen on the validation set for each run |
| `client_partitions.csv` | number of normal and attack flows held by each client |
| `leakage.csv` | size of the splits and overlap of identical or near-identical vectors between them |
| `data_access_classifier_federated.csv` | who sees which flows and labels when only the classifier is federated |
| `data_access_all_stages_federated.csv` | the same when every stage is federated, with the bytes sent per client |
| `qkd_finite_key.csv` | finite-key length as a function of the number of detected pulses |
| `qkd_sessions.csv` | simulated BB84 sessions at several distances: QBER, leakage, secret bits |
| `qkd_minimum_block.csv` | pulses needed for one key at each distance |
| `qkd_detection.csv` | sessions accepted under partial interception, 11 % rule against finite-key rule |
| `security.csv` | federated training under interception, key outages, lost rounds and poisoning |
| `overhead_message.csv` | time to encrypt and authenticate one model message (keystream + HMAC, AES-GCM, ChaCha20-Poly1305) |
| `overhead_key.csv` | cost of one key agreement (BB84, X25519, ML-KEM-768) |
| `overhead_round.csv` | traffic and time of one federated round |
| `overhead_inference.csv` | size and latency of the detectors |

### 5.3 One file per run: `results_r1/<protocol>/<variant>/seed_<seed>.json` and `.npz`

* The **JSON** file holds the configuration, the code version, the selection made on the validation set, the
  test metrics (`metrics`, `per_class`, `fixed_far`, `detection_by_category`), the federated training history,
  the outcome of every key agreement (`qkd`), the data-access record and the leakage checks of the split.
* The **NPZ** file holds the test predictions: true label (`y_true`), predicted attack probability
  (`p_attack`), row number in the CSV (`row_id`), flow signature and host pair (`signature`, `session`), and the
  outputs of the inference options (`option_0` to `option_5`). All tables can be recomputed from these files.

Main variant names: `proposed` (the framework), `e2e_iid`, `e2e_dirichlet_0.5`, `e2e_dirichlet_0.1`,
`e2e_host` (every stage federated), `local_only`, `centralised`, `federated_mlp`, `federated_forest`,
`no_noise`, `gaussian_noise`, `no_auxiliary_head`, `no_balancing`, `no_feature_extraction`,
`no_balancing_no_features`, `balance_*`, `fedprox`, `fedmedian`, `trimmed_mean`, `krum`, `qkd*` (security
scenarios), `poisoned_client_*`, and the centralised baselines `logistic_regression`, `decision_tree`,
`random_forest`, `random_forest_tuned`, `hist_gb`, `hist_gb_tuned`, `gaussian_nb`, `mlp`.

### 5.4 `main/`

The run of Section 4.2: saved model (`model_binary.pt`), test predictions, training history
(`history_binary.csv`), evaluation report (`report_binary.json`, `evaluation.json`), loss curves of the CVAE and
the CNN autoencoder, confusion matrix, ROC curve, federated training curve (`fl_performance.pdf`, Fig. 5 of the
article), the duplicate audit (`leakage_audit.*`, `leakage_sensitivity.csv`) and the row numbers of the split
(`split_seed42.npz`).

### 5.5 `figures/`

Figures generated by `experiments.make_figures` from the tables: main comparison, ablation, federation,
aggregation rules, detection at low false alarm rates, finite-key analysis, security scenarios, confusion matrix
and ROC curve.

### 5.6 `results/` (first version, not the final results)

Outputs of the first version of the code, on the original random split, which contained duplicated flows. They
are **not** the results of the article. They are kept only because `experiments/leakage_audit.py` reads
`results/baseline_predictions.npz` to count how many errors of the first version fell on duplicated flows
(Section 7.1 of the article).

## 6. Tables and figures of the article

| Article | File |
|---|---|
| Table 2, access to flows and labels | `tables/data_access_classifier_federated.csv`, `tables/data_access_all_stages_federated.csv` |
| Tables 3 and 4, dataset and split protocols | `tables/leakage.csv`, `main/leakage_audit.json`, `main/leakage_sensitivity.csv` |
| Table 5, hyperparameters | `config.yaml`, `config_strict.yaml` |
| Table 6, detection performance | `tables/metrics_summary.csv` (`exact`, `strict`) |
| Table 7, paired differences | `tables/paired_comparisons.csv` |
| Table 8, performance per class | `tables/per_class.csv` |
| Table 9, detection at fixed false alarm rates | `tables/fixed_far.csv` |
| Table 10, unseen hosts | `tables/metrics_summary.csv` (`session`, `host`) |
| Table 11, ablation | `tables/metrics_summary.csv` and `tables/paired_comparisons.csv` (`strict`, ablation and balancing groups) |
| Table 12, federation, partitions and aggregation | same files (`strict`, federation, e2e and aggregation groups) |
| Table 14, finite-key analysis | `tables/qkd_sessions.csv`, `tables/qkd_finite_key.csv` |
| Table 15, training under attacks and outages | `tables/security.csv` |
| Table 16, overhead | `tables/overhead_*.csv` |
| Fig. 5, federated training | `main/fl_performance.pdf`, `main/history_binary.csv` |
| Fig. 6, false alarm rate under the four protocols | `manuscript_figures/fig6.tex` (from `tables/metrics_summary.csv`) |
| Fig. 7, BB84 sessions | `manuscript_figures/fig7.tex` (from `tables/qkd_sessions.csv`, `tables/qkd_detection.csv`) |
| Fig. 8, training under interception and outages | `manuscript_figures/fig8.tex` (from `tables/security.csv` and the run histories) |

Tables 1 and 13 summarise published work and have no result file.

## 7. Main results

Macro F1-score and false alarm rate (FAR) on the test set, in %, mean over 5 seeds or 5 folds.

| Macro F1 / FAR | EXACT | STRICT | SESSION | HOST |
|---|---|---|---|---|
| Proposed (federated classifier) | 99.57 / 0.72 | 97.20 / 5.67 | 95.04 / 10.85 | 89.95 / 16.11 |
| All stages federated, IID clients | 99.54 / 0.82 | 96.87 / 6.87 | 94.52 / 11.40 | 89.88 / 16.36 |
| Random forest (tuned, centralised) | 99.62 / 0.84 | 97.68 / 5.50 | 95.22 / 11.15 | 92.08 / 12.37 |
| Gradient boosting (tuned, centralised) | 99.67 / 0.67 | 97.83 / 4.88 | 95.10 / 11.39 | 90.42 / 16.18 |
| MLP (centralised) | 99.52 / 0.78 | 97.17 / 5.83 | 93.72 / 13.77 | 90.05 / 15.85 |

* No difference with the tuned tree models is significant after Holm's adjustment; the trees are slightly ahead.
* A client training alone loses 1.12 points of macro F1 compared with federated training (adjusted p = 0.033).
* Fitting every stage without pooling raw flows costs 0.23 point with IID clients (not significant) and
  2.36 points when each client holds its own hosts (adjusted p = 0.004).
* Without an attack, 624 of 625 key agreements succeed under STRICT; the last one is aborted because key
  verification detects an error left by the reconciliation.

## 8. Split protocols

More than half of the CSV rows repeat the features of another row once the identifiers are removed. Four
protocols control this:

| Protocol | Rule |
|---|---|
| `exact` (`config.yaml`) | one record per feature vector, before the split |
| `strict` (`config_strict.yaml`) | flows that differ only by their duration also count once |
| `session` | STRICT, and no host pair on both sides of the split (5 folds) |
| `host` | STRICT, and no source host of the test set in training (5 folds) |

The processed CSV has no timestamp, so a split by capture period cannot be built. Addresses and ports are used
to form the groups, never as model inputs. Every model choice (checkpoint round, weight averaging, head blend,
local memory) is made on the validation F1-score; test metrics are computed once afterwards.

## 9. What the QKD simulation does and does not show

* It is a software simulation with an ideal single-photon source: no hardware, decoy states or side channels.
* The finite-key bound (Tomamichel et al., *Nature Communications* 3, 634, 2012) concerns the secrecy of the key.
  The model updates are protected by a cipher with a 256-bit key, which is computational security, not a
  one-time pad.
* Sessions abort above a QBER of 3 %, fixed in advance. The 11 % value is the limit for infinitely long keys.
* The channel protects the model in transit. It does not stop an authorised client from sending a poisoned
  update, and the server sees every update in clear.
* Anyone who disturbs the quantum link can block the key agreement: QKD detects this but does not prevent it.

`qkd.mode: demo` keeps the first version of the protocol (1,280 noiseless pulses), which only illustrates the
rejection of updates.

## 10. Reproducibility

* Seeds: 42, 7, 123, 2024 and 31337. The seed sets the split, the client partition, the initialisation and the
  order of the mini-batches.
* The same command with one thread per process gives identical predictions. Another number of threads or another
  CPU can change a run by about one flow; this is why the checkpoint stores the fitted feature extractor and
  `evaluate.py` trains nothing.
* Each run file records the hash of the code that produced it.

## 11. Another dataset

Copy `config.yaml`, change its `data:` block (CSV path, label column, columns to drop, host columns) and run the
study into another folder, for example:

```bash
python -m experiments.study --config config_bot_iot.yaml --root results_bot_iot --protocols exact strict --workers 2
```

No second dataset was evaluated in the article.

## 12. Contact

Corresponding author: Prof. Hamouma Moumen, University of Batna 2, Algeria (hamouma.moumen@univ-batna2.dz).
