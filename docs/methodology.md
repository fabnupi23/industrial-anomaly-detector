# Methodology

How the models are trained, how thresholds are set and how results are measured. Every
number in the README and in [experiments.md](experiments.md) follows these rules.

## Data

**SKAB** (Skoltech Anomaly Benchmark) records a water-circulation testbed at 1 Hz. Eight
sensors are used, renamed to snake_case:

| Sensor | Unit | SKAB column |
|---|---|---|
| `accel1_rms`, `accel2_rms` | g | Accelerometer1RMS, Accelerometer2RMS |
| `current` | A | Current |
| `pressure` | bar | Pressure |
| `temperature` | °C | Temperature (motor) |
| `thermocouple` | °C | Thermocouple (fluid) |
| `voltage` | V | Voltage |
| `flow_rate` | L/min | Volume Flow RateRMS |

- The *anomaly-free* recording has 9,405 points.
- There are 34 labelled experiments with 37,401 points in total: `valve1` (16), `valve2` (4)
  and `other` (14).
- The `other` group covers cavitation, rotor imbalance, leaks and similar faults.
- 34.9 % of the experiment points are labelled anomalous.
- Each experiment contains one anomaly event of 188–586 s.

The data is fetched from the pinned commit `b2c0d46` and every file is verified against a
SHA-256 stored in the code, so the numbers can be reproduced.

The **simulator** (`iad.data.simulator`) generates the same eight sensors for a pump loop:

- Normal operation includes noise, slow thermal drift and coupling between flow, pressure
  and current.
- Six fault types are injected with a ramped onset: `valve_closure`, `cavitation`,
  `overheating`, `rotor_imbalance`, `stuck_sensor` and `current_spikes`.
- It is deterministic per seed. It exists for tests, CI and the offline demo; it is not a
  claim about real plant behaviour.

## Detectors

Every detector scores a **causal window**: the score at time *t* uses only readings
*t − w + 1 … t*. The first *w − 1* points of each stream have no score. Windows never span
two recordings.

| Kind | Window | Score |
|---|---:|---|
| `zscore` | 10 | Per time step, the largest absolute standardised value across sensors, averaged over the window |
| `isolation_forest` | 30 | Negative `score_samples` of an Isolation Forest (200 trees) on 48 features per window: mean, std, min, max, last value and least-squares slope of each sensor |
| `conv_autoencoder` | 30 | Mean squared reconstruction error of a 1-D convolutional autoencoder (two conv layers of 32/16 channels, 16-d latent code) |
| `lstm_autoencoder` | 30 | Mean squared reconstruction error of an LSTM encoder–decoder (32 hidden units, 16-d latent code repeated over the window) |

The autoencoders are trained as follows:

- Adam (learning rate 1e-3), batch 128, at most 40 epochs.
- Early stopping on the validation loss (patience 5); the best weights are restored.
- Seeds fix PyTorch (initialisation and batch shuffling), NumPy and scikit-learn. On the
  same machine, re-running a configuration gives identical metrics; this was verified for
  two configurations. Across different CPUs or library versions, floating-point results may
  differ slightly.

## Training and threshold calibration

`AnomalyPipeline.fit` receives **normal data only**:

1. *Optional detrending.* A causal rolling mean (120 s) is subtracted from selected sensors.
   On SKAB these are the two temperatures, which drift slowly within a recording.
2. *Chronological split.* The last 20 % of each normal segment is held out.
3. *Standardisation.* There are two modes:
   - **Fixed**: mean and std are fitted on the training part.
   - **Per-stream baseline**: every stream is standardised with the statistics of its own
     first *N* points (400 s on SKAB). The same rule applies at scoring time, so the model
     sees deviations from *this stream's* normal operation.
4. *Fit.* The detector is fitted on the training part. The held-out part is used for early
   stopping.
5. *Threshold.* The threshold is the 0.99 quantile of the scores on the held-out normal data.

Neither test data nor labels are used at any step. One honest caveat: the held-out normal
data serves both for early stopping and for the threshold. Both choices are made on normal
data, but the threshold is not calibrated on data the training loop never saw.

**Oracle F1.** The best F1 over every possible threshold, computed on the test labels. It is
reported as a ceiling to show how much is lost by calibrating on normal data. It is never
used to pick anything.

## Evaluation protocols

| Protocol | Training data | Evaluated on | Question it answers |
|---|---|---|---|
| `global` | The fault-free recording | Every experiment, every point | Does one model trained on a fault-free day carry over to other days? |
| `per_experiment` | First 400 points of each experiment (one model per experiment) | The rest of that experiment | Can faults be found relative to a recording's own start? This is SKAB's protocol. |
| `pooled` | The fault-free recording plus the first 400 points of every experiment (one model) | The rest of each experiment | Can a single deployable model serve every stream? |

In `pooled` and `per_experiment`, the points used for training or as a baseline are never
evaluated. One SKAB experiment has labelled anomalies inside its first 400 points.
`metrics.json` counts this as `train_heads_with_labelled_anomalies`, and it is left as is
rather than hand-picked away.

## Metrics

All metrics are **micro-averaged**: true and false positives are summed over every evaluated
point of every recording, then the ratios are computed.

| Metric | Definition |
|---|---|
| Precision, recall, F1 | Point-wise, on points that have a score |
| FAR (false alarm rate) | FP / (FP + TN): share of normal points flagged |
| MAR (missed alarm rate) | FN / (FN + TP) = 1 − recall |
| ROC-AUC, PR-AUC | Threshold-free ranking quality of the scores |
| Event recall | Share of labelled events (runs of anomalous points) with at least one alarm inside |
| Detection delay | Seconds from an event's first point to its first alarm (median and mean over detected events) |
| False alarms / h | Alarm runs that overlap no labelled event, per hour of normal operation |

Why FAR is reported next to F1: on SKAB, a detector that flags every point gets F1 ≈ 0.52.
F1 rewards over-flagging when a third of the data is anomalous, and the *global* rows show
exactly that (F1 0.54–0.55 with FAR 0.84–0.89). An operator judges a detector by how often it
cries wolf, so FAR and false alarms per hour are reported for every run.

## Choices made with the test results in view

- **Detrend window.** 60, 120 and 300 s were compared on the per-experiment protocol; F1 was
  0.774, 0.767 and 0.781 for the z-score. 120 s was kept as the middle setting. The result is
  insensitive to the choice (±0.015).
- **Threshold quantile.** The pooled Conv1D autoencoder is reported at q = 0.95, 0.99 and
  0.999 as a sensitivity analysis. The deployable configuration keeps the pre-set q = 0.99;
  it was not switched to the quantile with the best test F1.
- **Per-stream baseline.** This design was introduced after the global protocol showed
  day-to-day drift (see the [EDA](eda/README.md)). It is a change to the method, motivated
  by a diagnosis, not threshold tuning.
