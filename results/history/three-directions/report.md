# Three-direction neural geometry benchmark

**Combined primary target: not achieved.**

Persistent correctness requires both updates 26,000 and 30,000, independent probe signs, expected mesh components/Euler, closed edges and resolved analytic references at both 192 and 384. This is finite-grid evidence, not a topology certificate.

Frozen inventory: 2 fresh narrow stacks + 1 easier controls, three paired seeds, five arms; 45 independent trajectories. Inventory was reduced before confirmation using development timings; fewer geometries limit the evidence.
Feasibility rule: 1.25 times completed development worst per-arm pipeline timings +600 seconds; frozen estimated confirmation cost 13104.6 seconds. Largest declared inventory fitting 1.25x development worst-times +600s margin; no confirmation outcomes used.

| Arm | Completed | Persistent | Narrow persistent | Guarded narrow | Controls persistent | Lost baseline controls | Full pipeline s, all closed attempts | Fixed-update training s | Inference bytes |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| baseline | 9/9 | 7/9 | 4/6 | 4/6 | 3/3 | 0 | 1651.6 | 1384.0 | 134811 |
| representation | 9/9 | 0/9 | 0/6 | 0/6 | 0/3 | 3 | 2130.0 | 1811.4 | 95137 |
| estimated | 9/9 | 5/9 | 2/6 | 2/6 | 3/3 | 0 | 1350.9 | 1079.4 | 134811 |
| topology | 9/9 | 4/9 | 2/6 | 2/6 | 2/3 | 1 | 1667.3 | 1398.4 | 134811 |
| combined | 9/9 | 0/9 | 0/6 | 0/6 | 0/3 | 3 | 1861.7 | 1538.6 | 95137 |

Combined minus baseline guarded narrow count: -4; required minimum: 2. Baseline narrow count is raw persistent successes; candidate count requires persistent success and every individual historical guard at both endpoints.

| Frozen target check | Pass |
|---|---|
| complete frozen confirmation | True |
| minimum narrow improvement | False |
| zero lost baseline control successes | False |
| combined aggregate guards | False |
| storage and training access ceiling | True |
| execution caps | True |
| metadata integrity | True |

## Error guards

Thresholds remain independent gap RMSE ratio≤1.10, full-gap sign accuracy delta≥−.005 and Chamfer ratio≤1.05 at EACH grid. Means use the complete paired set separately at each endpoint; incomplete or invalid sets fail. Every claimed additional narrow success must also pass these guards individually.

| Arm | Endpoint | Paired count | Gap RMSE ratio | Full-gap sign delta | Chamfer192 ratio | Chamfer384 ratio | Pass |
|---|---:|---:|---:|---:|---:|---:|---|
| representation | 26000 | 9/9 | 2.57594 | -0.06576 | 1.08862 | 1.11157 | False |
| representation | 30000 | 9/9 | 2.89741 | -0.06291 | 1.09295 | 1.11580 | False |
| estimated | 26000 | 9/9 | 0.94853 | -0.00433 | 1.01001 | 1.00826 | True |
| estimated | 30000 | 9/9 | 0.94780 | -0.00165 | 1.01229 | 1.00888 | True |
| topology | 26000 | 9/9 | 1.18373 | -0.00175 | 1.08996 | 1.09121 | False |
| topology | 30000 | 9/9 | 1.18044 | 0.00004 | 1.09499 | 1.09480 | False |
| combined | 26000 | 9/9 | 2.94413 | -0.08578 | 1.11233 | 1.13296 | False |
| combined | 30000 | 9/9 | 3.33349 | -0.08396 | 1.11786 | 1.13547 | False |

## Actual runtime and storage accounting

Full pipeline is external launch through durable exit, including startup, surface/normal acquisition, labels, estimation, topology, evaluation, transfers, checkpoint/hash I/O and failed attempts. Closed failed attempts are included even when no complete result exists. An open attempt has no finalized cost yet. Training subtotals describe completed fixed 30k-update trajectories only; they are not time-to-correctness or an online stopping measurement.

| Stage | Arm | External pipeline s | Data prep s | Surface/normals s | Estimation s | Graph prep s | Topology s | Evaluation s | Checkpoint s | Failed attempts | Censored |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| development | baseline | 406.9 | 5.47 | 0.08 | 0.00 | 0.00 | 0.00 | 46.9 | 0.10 | 0 | 0 |
| development | representation | 1066.2 | 11.51 | 0.31 | 0.00 | 0.00 | 0.00 | 127.4 | 0.39 | 0 | 0 |
| development | estimated | 627.9 | 12.19 | 0.25 | 1.72 | 0.00 | 0.00 | 85.1 | 0.19 | 0 | 0 |
| development | topology | 851.0 | 11.40 | 0.17 | 0.00 | 0.17 | 9.90 | 99.9 | 0.35 | 0 | 0 |
| development | combined | 418.2 | 6.04 | 0.12 | 0.81 | 0.07 | 4.43 | 51.4 | 0.14 | 0 | 0 |
| development | fixed | 657.1 | 12.16 | 0.22 | 1.74 | 0.00 | 0.00 | 94.9 | 0.22 | 0 | 0 |
| confirmation | baseline | 1651.6 | 21.36 | 0.36 | 0.00 | 0.00 | 0.00 | 208.4 | 0.41 | 0 | 0 |
| confirmation | representation | 2130.0 | 21.65 | 0.47 | 0.00 | 0.00 | 0.00 | 259.1 | 0.72 | 0 | 0 |
| confirmation | estimated | 1350.9 | 25.23 | 0.38 | 3.65 | 0.00 | 0.00 | 209.1 | 0.41 | 0 | 0 |
| confirmation | topology | 1667.3 | 21.55 | 0.36 | 0.00 | 0.34 | 19.40 | 210.0 | 0.74 | 0 | 0 |
| confirmation | combined | 1861.7 | 25.21 | 0.35 | 3.62 | 0.33 | 20.07 | 259.9 | 0.74 | 0 | 0 |
| qa | baseline | 184.0 | 2.54 | 0.04 | 0.00 | 0.00 | 0.00 | 23.3 | 0.05 | 0 | 0 |

| Charged execution stage | Total charged seconds | Measured external seconds | Conservative upper-bound allowance s | Cap seconds | Open attempts | Failed attempts |
|---|---:|---:|---:|---:|---:|---:|---:|
| development | 4027.2 | 4027.2 | 0.0 | 5400 | 0 | 0 |
| confirmation | 8661.5 | 8661.5 | 0.0 | 14400 | 0 | 0 |
| qa | 1684.0 | 184.0 | 1500.0 | 1800 | 0 | 0 |
Total closed-attempt charge: 14372.8/21600 seconds.

Implementation QA and final artifact QA use explicitly identified conservative upper-bound allowances. Their measured command and closure records are separate; neither allowance is a measured trajectory runtime. Both count against the unchanged execution caps. Timed QA replay workers are measured separately. Scientific per-arm pipeline totals contain finalized measured worker attempts only.

Subtotals overlap: surface/normal acquisition, estimation and graph construction are contained in data-preparation time; topology forward/matching/backward is contained in fixed-update training. Evaluation is measured separately at both checkpoints. Checkpoint subtotal covers durable checkpoint saves, while external pipeline also includes remaining artifact/hash I/O and closure. Failed-attempt internal subtotals can be unavailable; their entire external cost remains charged. These columns must not be added to estimate pipeline runtime.

The unchanged training label ceiling is 41,041,920 analytic SDF evaluations: 40,960,000 prefix labels +65,536 pool labels +16,384 normal-gradient queries. Retained counters are checked against the prescribed schedule; a separately documented amendment corrects any previously omitted calls without overwriting records. Cached cycling makes 204,800,000 label presentations, not new labels. Evaluation queries and topology model field queries are separate from analytic training labels. All arms acquire the same training bank; only estimated arms consume it for sampling.

Deployed field ceiling is 139,264 bytes, including encoding tables, weights, inference buffers and canonical JSON metadata. Both retained raw `.bin`+`.json` export pairs are sized and hashed independently and must equal the declared total. Adam state, data banks and the topology graph are retained training artifacts, not inference state. Exact per-tensor sizes, metadata and artifact hashes remain in each trajectory folder.

| Confirmation arm | Additional topology field queries | Graph preparation s | Topology computation s, included in training |
|---|---:|---:|---:|
| topology | 3490520 | 0.338 | 19.397 |
| combined | 3527720 | 0.330 | 20.071 |

| Stage | Arm | Callback-counted trajectories | Actual training SDF queries | Actual evaluation SDF queries | Actual total SDF queries |
|---|---|---:|---:|---:|---:|
| confirmation | baseline | 9/9 | 369,377,280 | 1,149,586,944 | 1,518,964,224 |
| confirmation | representation | 9/9 | 369,377,280 | 1,149,586,944 | 1,518,964,224 |
| confirmation | estimated | 9/9 | 369,377,280 | 1,149,586,944 | 1,518,964,224 |
| confirmation | topology | 9/9 | 369,377,280 | 1,149,586,944 | 1,518,964,224 |
| confirmation | combined | 9/9 | 369,377,280 | 1,149,586,944 | 1,518,964,224 |
| qa | baseline | 1/1 | 41,041,920 | 127,732,224 | 168,774,144 |

These observed counts come from the amended worker's actual Scene.sdf callbacks, tagged separately as training and evaluation. Analytic normal acquisition is included in training. Evaluation includes independent datasets, field probes and analytic references at both mesh resolutions and checkpoints; its query count and full runtime are charged separately, while the training ceiling remains 41,041,920. Older development records have no callback counter and retain their separate documented access correction. QA replay data do not enter confirmation success counts.

## Development screening and negative results

Every screened configuration and both estimator-assisted fixed-bandwidth controls are retained below. Clearance fraction affects BOTH near-surface scale and resolved interior depth: depth=min(inward clearance×fraction,.01). Quarter versus half can therefore change interior recipe points when the cap is inactive. Fixed controls use the HALF-fitted state and share half's anchors and regional points by construction. Bandwidth isolation against quarter is not guaranteed when its interior depth differs; actual quarter/half regional equality is audited in the sampling diagnostics rather than inferred from construction. The oracle baseline uses known regions and dimensions. Neither these controls nor combined outcomes independently identify all sampling effects.

| Task | Configuration | Status | Persistent | Individual guards vs oracle baseline | Pipeline s |
|---|---|---|---|---|---:|
| case6-seed71-baseline | baseline | complete | False | n/a | 183.5 |
| case6-seed71-representation0 | local table2048 levels8/16/32/64/128/256 | complete | False | False | 242.7 |
| case6-seed71-representation1 | local table3072 levels8/24/72/216/648/1944 | complete | False | False | 251.2 |
| case6-seed71-estimated0 | clearance_quarter | complete | False | True | 155.6 |
| case6-seed71-estimated1 | clearance_half | complete | False | True | 157.5 |
| case6-seed71-fixed_narrow | fixed_narrow (estimated anchors) | complete | False | True | 169.6 |
| case6-seed71-fixed_wide | fixed_wide (estimated anchors) | complete | False | True | 193.1 |
| case6-seed71-topology0 | topology weight0.1 | complete | False | True | 243.0 |
| case6-seed71-topology1 | topology weight1.0 | complete | False | True | 238.9 |
| case5-seed71-baseline | baseline | complete | True | n/a | 223.4 |
| case5-seed71-representation0 | local table2048 levels8/16/32/64/128/256 | complete | False | False | 272.3 |
| case5-seed71-representation1 | local table3072 levels8/24/72/216/648/1944 | complete | False | False | 300.0 |
| case5-seed71-estimated0 | clearance_quarter | complete | True | False | 168.4 |
| case5-seed71-estimated1 | clearance_half | complete | True | False | 146.4 |
| case5-seed71-fixed_narrow | fixed_narrow (estimated anchors) | complete | True | False | 148.0 |
| case5-seed71-fixed_wide | fixed_wide (estimated anchors) | complete | True | False | 146.3 |
| case5-seed71-topology0 | topology weight0.1 | complete | True | True | 184.8 |
| case5-seed71-topology1 | topology weight1.0 | complete | True | True | 184.3 |
| case5-seed71-combined | combined | complete | False | False | 202.9 |
| case6-seed71-combined | combined | complete | False | False | 215.3 |

### Retained development label-access deviation

The original development amendment documents 10 trajectories exceeding the ORIGINAL training-label ceiling. Historical oracle pool construction requested 32,768 labels in16 original batches, discarded them, and then labelled the complete pool again. Its retained counter recorded 41,041,920 while actual access was 41,074,688. The extra labels were not used for fitting; retained points, labels, random streams, models and quality outcomes are unchanged. Original complete files remain intact, and `label-access-amendment.json` supplies a separate actual-access correction. This is a disclosed development protocol violation, not a higher ceiling.

Confirmation removes the unused label calls with a separately frozen source amendment; the original 41,041,920 ceiling remains in force. Confirmation counts and source versions must be independently audited. The final target applies to the complete amended confirmation inventory; development budget deviations remain visible.

| Development task | Recorded queries | Accounted actual queries | Extra discarded queries | Original ceiling exceeded |
|---|---:|---:|---:|---|
| case6-seed71-baseline | 41041920 | 41074688 | 32768 | True |
| case6-seed71-representation0 | 41041920 | 41074688 | 32768 | True |
| case6-seed71-representation1 | 41041920 | 41074688 | 32768 | True |
| case6-seed71-topology0 | 41041920 | 41074688 | 32768 | True |
| case6-seed71-topology1 | 41041920 | 41074688 | 32768 | True |
| case5-seed71-baseline | 41041920 | 41074688 | 32768 | True |
| case5-seed71-representation0 | 41041920 | 41074688 | 32768 | True |
| case5-seed71-representation1 | 41041920 | 41074688 | 32768 | True |
| case5-seed71-topology0 | 41041920 | 41074688 | 32768 | True |
| case5-seed71-topology1 | 41041920 | 41074688 | 32768 | True |

Observed fixed-control point equality (completed development pools only):
- clearance_quarter: 4/4 comparisons match uniform/exterior/interior coordinates and cached labels. Matching pools support bandwidth isolation on this audited development inventory; they do not guarantee matching quarter depths on other geometries.
- clearance_half: 4/4 comparisons match uniform/exterior/interior coordinates and cached labels. Matching pools support bandwidth isolation on this audited development inventory; they do not guarantee matching quarter depths on other geometries.
See [training-only sampling diagnostics](sampling-diagnostics.md) for actual point comparisons and retained-state summaries.

Configurations were selected from development only. Selected combined development was measured without tuning from its outcome.

- representation: `{"depth": 2, "features_per_level": 2, "model": "local", "resolutions": [8, 16, 32, 64, 128, 256], "table_size": 2048, "width": 32}`; complete screen: True.
- estimated: `{"clearance_fraction": 0.5, "fallback_clearance": 0.1, "fallback_scale": 0.1, "fit_chunk": 1024, "interior_depth_cap": 0.01, "maximum_scale": 0.1, "minimum_scale": 0.001, "name": "clearance_half", "neighbors": 128, "opposing_dot": -0.8, "same_patch_dot": 0.8, "tangent_projection_multiplier": 0.25, "tangent_spacing_multiplier": 3.0}`; complete screen: True.
- topology: `0.1`; complete screen: True.

## Mechanisms and retained diagnostics

Local corner features give each coordinate a small spatially supported feature update before a shared decoder. Opposed-normal clearance estimates place training queries near locally inferred thin regions. The persistence term moves selected component birth/death values across zero according to its supplied component count. These are motivations for the hypotheses, not explanations of an improvement that has not passed confirmation.

Read the retained-data diagnostics for [representation](representation-diagnostics.md), [estimated sampling](sampling-diagnostics.md) and [topology](topology-diagnostics.md). They use existing logs, training artifacts and saved endpoint metrics; they do not query new evaluation probes or tune configurations. A logged cycling loss belongs to one cached block, not the complete pool. The graph diagnostic and mesh extraction are different objects and can be separated by 250 updates.

A separate [post-training graph-reference diagnostic](graph-reference-diagnostics.md) evaluates the exact analytic field and the saved checkpoints on the same retained graph. It independently counts negative-graph components to test whether the supplied continuous volume count is compatible with this graph surrogate. Its scope was declared after narrow outcomes were exposed: it is exploratory, adds separately charged QA evaluation/model queries, and cannot change selection, any primary gate or the confirmation verdict. Retained value arrays permit an independent union-find recount without another field evaluation.

The representation comparison changes both the encoding and its decoder under a common storage ceiling; it is not an exact byte match. Hash interference, decoder capacity, scale coverage and the common Adam/MSE/schedule are not separately identified. This pure-PyTorch result cannot disprove Instant-NGP or NGLOD, and their fused-kernel speed claims do not transfer to this implementation. The sparse H0 loss supplies no H1/H2 guarantee or continuous topology certificate.

## Scope, priors and reproducibility

The local representation uses established multiresolution trilinear hash features feeding a small MLP. Estimated sampling uses only training surface points and outward normals, with declared constant fallbacks; it replaces oracle bandwidth and region construction. Analytic normals and exact SDF labels remain supplied training data. Topology supplies an explicit volume beta0 prior of two or three disconnected solids and uses sparse graph H0 persistence. It does not constrain holes/handles or guarantee the 192/384 mesh gate. No algorithmic novelty is claimed.

Primary research: [Instant-NGP](https://arxiv.org/html/2201.05989v2), [NGLOD](https://research.nvidia.com/labs/toronto-ai/nglod/assets/nglod.pdf), [STITCH](https://arxiv.org/html/2412.18696v1) and [Amenta–Bern local feature size](https://www.cs.jhu.edu/~misha/Fall05/Papers/amenta99.pdf). Implementation differences, assumptions and claim limits are recorded in [representation notes](representation-notes.md), [sampling notes](sampling-notes.md) and [topology notes](topology-notes.md).
The five arms show isolated representation, sampling and topology changes; the combined arm does not identify every interaction. New geometries remain analytic box unions. Three paired seeds describe variability within this small inventory and are not a broad unseen-shape guarantee.

Regenerate metadata tables without training: `python -m scripts.report_three_direction_campaign`. For exact confirmation replay, use `python -m scripts.prepare_three_direction_reproduction --destination NEW_DIRECTORY`, install the fully pinned `requirements-windows-cu126.txt`, and follow the prepared `REPRODUCE.txt`. It replays the original frozen selection and 45-task inventory; do not initialize, select or refreeze in the retained repository. Audit an isolated replay with `python -m scripts.verify_three_direction_campaign --confirmation-replay --require-complete`. Development origin manifests and source snapshots establish selection provenance; this mode explicitly does not pretend to rerank absent development trajectories. The optional original-development replay retains its documented discarded-label deviation and original timing selection, whose elapsed times differ on replay. Use Python 3.11 and `CUBLAS_WORKSPACE_CONFIG=:4096:8`; exact numerical replay is scoped to the recorded environment, while timings depend on hardware/load.

Exports: `analysis.json`, `trajectories.csv`, `paired-results.csv`, `checkpoint-results.csv`, `runtime.csv`, `development-results.csv` and `cv-bullet.md`. Paired unchanged-sampling arms retain exact pool hashes and hashes of three sampled prefix batches; this sampled prefix hash is not an exhaustive all-update coordinate hash. An independent checkpoint/source audit should verify the full frozen record.

## Final administrative QA closure

All nine artifact commands passed, and the real-data browser review passed. The completed scientific artifact audit passed 8,867 checks with zero issues, covering all 66 retained trajectories. The final administrative close command refused to launch its strict re-audit because its required 20-second closure margin no longer fit the 600-second artifact wall deadline. That failure is retained in `qa-artifact-closure-status.json` and `qa-closure-failure.log`; no later field evaluation or audit was run. The prior audit and browser evidence remain available, but a successful final strict closure audit is not claimed.
