# Model code checked against reference implementations

Each component was read side by side with the GitHub file below (commit pinned on
2026-11-01). Where the code is a formula, `tests/test_model_references.py` also
compares our output numerically with an independent re-statement of the reference.
The reference repositories were downloaded as data and never executed.

Run the checks: `python -m pytest tests`

| Component | Our file | Reference (repository @ commit, file) | Compared | Result | Action |
|---|---|---|---|---|---|
| FedAvg | `src/federated/server.py` | adap/flower @ 8521f93e1569, `framework/py/flwr/server/strategy/aggregate.py` (`aggregate`) | size-weighted mean | Same | None |
| FedMedian | `src/federated/server.py` | same file (`aggregate_median`, `np.median`) | median per coordinate | **Bug**: `torch.median` returned the lower middle value when the client count is even (a rejected update leaves 4) | Fixed, test for 3, 4, 5 clients |
| Trimmed mean | `src/federated/server.py` | same file (`_trim_mean`) | cut per side, mean of the rest | Same | None |
| Krum | `src/federated/server.py` | same file (`aggregate_krum`, `_compute_distances`) | squared distances, n-f-2 closest, argmin | Same | None |
| FedProx | `src/federated/client.py` | litian96/FedProx @ d2a4501f319f, `flearn/optimizer/pgd.py` | gradient `grad + mu (w - w_g)` | Same. ki-ljl/FedProx-PyTorch `client.py` uses an unsquared norm, which is not the paper's term; not followed | None |
| Forward diffusion | `src/models/diffusion_classifier.py` | openai/guided-diffusion @ 22e0df818350, `gaussian_diffusion.py` (`q_sample`) | `sqrt(abar) x0 + sqrt(1-abar) eps` | Same formula | None |
| Beta schedule | `src/models/diffusion_classifier.py` | same file (`get_named_beta_schedule`) | linear; reference scales by 1000/T | **Differs by design**: at T = 100 the reference ends at beta = 0.2, ours at 0.002, so 90 % of the signal variance remains at t = T | Docstring states it; keep "diffusion-trained", not "diffusion model" |
| Time embedding | `src/models/diffusion_classifier.py` | same repository, `nn.py` (`timestep_embedding`) | frequencies and odd-dimension padding | Same; `[sin, cos]` order instead of `[cos, sin]` has no effect | None |
| FiLM block | `src/models/diffusion_classifier.py` | same repository, `unet.py` (`ResBlock`, `use_scale_shift_norm`) | `norm(h) (1 + scale) + shift`, zero init | Same | None |
| "Diffusion classifier" | `src/models/diffusion_classifier.py` | diffusion-classifier/diffusion-classifier @ e9f772d78b75, `eval_prob_adaptive.py`; XzwHan/CARD @ ebe2f2ae95dc, `classification/diffusion_utils.py` | what the model is | **Different family**: those run a generative model (noise prediction, class by reconstruction error; or label diffusion with a reverse process). Ours is a cross-entropy classifier on noised inputs | Docstring and README corrected. "Diffusion-trained classifier" in the paper is accurate; do not cite these as the same method |
| CVAE and loss | `src/models/vae.py` | pytorch/examples @ acc295dc7b90, `vae/main.py`; timbmg/VAE-CVAE-MNIST @ 4f1b22367a5c, `models.py`, `train.py` | reparameterisation, conditioning, `(BCE + KLD) / batch` | Same | None |
| Latent-neighbourhood sampling | `src/balancing/vae_balancer.py` | none | our own extension of the CVAE | No reference exists; not verifiable this way | Disclose as our design |
| 1D-CNN autoencoder | `src/models/cnn_autoencoder.py` | keras-team/keras-io @ 5a1293e92fdd, `examples/timeseries/timeseries_anomaly_detection.py` | stride-2 Conv1D and transpose pairs | Same pattern, with a dense bottleneck and BatchNorm added. The reference has a real time axis; our columns have an arbitrary order | None; docstring already says so |
| PLE | `src/features/ple.py` | yandex-research/rtdl-num-embeddings @ a8fc25025c83, `package/rtdl_num_embeddings.py` (`compute_bins`, `_PiecewiseLinearEncodingImpl`) | tree-based edges, clamps | Same on inputs inside the training range, which the clipping scaler guarantees. rtdl leaves the outer bins unclamped; ours clips them | None |
| kNN memory | `src/federated/memory.py` | omarfoq/knn-per @ ee1752027798, `client.py` (`gather_knn_outputs`, `evaluate`) | kernel, interpolation | Same up to a constant: subtracting the smallest distance cancels in the ratio, tau replaces `dim * scale` | None. Test flows are assigned to clients at random: disclose |
| BB84 | `src/security/qkd.py` | Qiskit/textbook @ aebdd2bc86dd, `notebooks/ch-algorithms/quantum-key-distribution.ipynb`; tqsd/QuNetSim @ af3020a0614b, `docs/source/examples/QKD_BB84.rst` | random bases, sifting, disclosed sample removed from key, intercept-resend | `mode: demo`: protocol steps same; QBER 0 without Eve and 0.25 with Eve confirmed numerically | Kept as the first version; `mode: finite_key` adds the rows below |
| Finite-key length | `src/security/finite_key.py` | Tomamichel et al., arXiv:1103.4130, main theorem | key length, statistical deviation | Same formula (test) | None; ideal single-photon source assumed |
| Reconciliation | `src/security/postprocessing.py` (`cascade`) | Brassard & Salvail, EUROCRYPT 1993 | 4 passes, first block 0.73 / QBER, doubling, back-tracking | Corrects all errors in the tests, leaks 0.9 to 1.3 n h(QBER) | Only the parities disclosed by Alice are counted as leaked, as usual |
| Privacy amplification | same file (`toeplitz_hash`) | explicit Toeplitz matrix product | FFT convolution | Same (test) | None |
| Channel authentication | same file (`ChannelAuthenticator`) | Poly1305 of the `cryptography` library | fixed r, fresh one-time mask per tag | Library code | 128 secret bits consumed per tag |
| Update encryption | `src/security/ciphers.py` | none for the SHA-256 keystream; `cryptography` library for AES-256-GCM | key use | Sub-key per purpose and direction, safe tensor loading, one message per direction and session | Not a one-time pad; AES-256-GCM available with `qkd.cipher` |
| McNemar | `src/utils/stats.py` | statsmodels/statsmodels @ 4ec0b7a144ca, `statsmodels/stats/contingency_tables.py` (`mcnemar`) | exact p-value | Same, checked numerically. **Gap**: no correction for several comparisons | Holm correction added |
| Group-aware split | `src/data/preprocessing.py` | scikit-learn/scikit-learn @ 84fc20f30f51, `sklearn/model_selection/_split.py` | the class itself is used (`StratifiedGroupKFold`) | Library code | None |

## Limits of this check

* Agreement with a reference shows that a formula is implemented as published. It says
  nothing about whether the method helps on this dataset: see `results_r1/SUMMARY.md`.
* The QKD layer is a simulation with an ideal single-photon source: no decoy states, no hardware, no side channels.
  The keystream cipher gives computational security, not the information-theoretic security of a one-time pad.
* With `federated.stages: central` (the setting of the paper) the CVAE, CNN-AE, PLE and encoders are fitted on pooled
  training flows. `federated.stages: federated` fits them without pooling (`src/federated/stages.py`).
