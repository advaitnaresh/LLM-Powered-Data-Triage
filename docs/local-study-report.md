# LLM-powered data triage: exploratory study

## Design
Three one-versus-rest tasks use a local 4-bit Qwen3 model, a 1,000-record pool, K-means clusters, three sampling seeds and equal requested-label budgets of 20 and 40. Methods are random, cluster, LTS-inspired Thompson sampling, and its uncertainty extension. Training labels come from the model; reference labels are used for validation and testing.

## Results

Values are mean and sample standard deviation over three sampling seeds on the same held-out split. They are exploratory, not confidence intervals.

### r8_earn_local_study

Pool: 1000 records, 516 reference positives.

| Budget | Method | Precision | Recall | F1 | Positives sampled |
| --- | --- | --- | --- | --- | --- |
| 20 | cluster | 0.820 ± 0.183 | 0.877 ± 0.096 | 0.831 ± 0.064 | 14.000 ± 1.000 |
| 20 | lts | 0.595 ± 0.519 | 0.581 ± 0.505 | 0.586 ± 0.507 | 14.667 ± 4.726 |
| 20 | lts_uncertainty | 0.452 ± 0.420 | 0.638 ± 0.554 | 0.519 ± 0.459 | 15.333 ± 4.509 |
| 20 | random | 0.829 ± 0.130 | 0.923 ± 0.049 | 0.867 ± 0.053 | 10.000 ± 1.732 |
| 40 | cluster | 0.897 ± 0.033 | 0.875 ± 0.035 | 0.885 ± 0.009 | 27.667 ± 2.082 |
| 40 | lts | 0.946 ± 0.026 | 0.848 ± 0.074 | 0.892 ± 0.029 | 27.333 ± 2.517 |
| 40 | lts_uncertainty | 0.738 ± 0.220 | 0.911 ± 0.108 | 0.792 ± 0.096 | 32.000 ± 2.646 |
| 40 | random | 0.943 ± 0.034 | 0.868 ± 0.028 | 0.903 ± 0.001 | 19.667 ± 4.163 |

At budget 40, the following are averages per trajectory. Label F1 measures agreement with dataset labels on the selected sample, not independent human validation. Runtime is affected by shared-cache hits and method order.

| Method | Label F1 | Usable labels | Runtime (s) |
| --- | --- | --- | --- |
| cluster | 0.913 | 40.0 | 30.2 |
| lts | 0.934 | 40.0 | 34.0 |
| lts_uncertainty | 0.960 | 40.0 | 11.9 |
| random | 0.866 | 40.0 | 39.3 |

### r8_grain_local_study

Pool: 1000 records, 10 reference positives.

| Budget | Method | Precision | Recall | F1 | Positives sampled |
| --- | --- | --- | --- | --- | --- |
| 20 | cluster | 0.000 ± 0.000 | 0.000 ± 0.000 | 0.000 ± 0.000 | 0.333 ± 0.577 |
| 20 | lts | 0.000 ± 0.000 | 0.000 ± 0.000 | 0.000 ± 0.000 | 0.333 ± 0.577 |
| 20 | lts_uncertainty | 0.000 ± 0.000 | 0.000 ± 0.000 | 0.000 ± 0.000 | 0.333 ± 0.577 |
| 20 | random | 0.000 ± 0.000 | 0.000 ± 0.000 | 0.000 ± 0.000 | 0.000 ± 0.000 |
| 40 | cluster | 0.000 ± 0.000 | 0.000 ± 0.000 | 0.000 ± 0.000 | 0.667 ± 1.155 |
| 40 | lts | 0.000 ± 0.000 | 0.000 ± 0.000 | 0.000 ± 0.000 | 0.333 ± 0.577 |
| 40 | lts_uncertainty | 0.000 ± 0.000 | 0.000 ± 0.000 | 0.000 ± 0.000 | 0.333 ± 0.577 |
| 40 | random | 0.000 ± 0.000 | 0.000 ± 0.000 | 0.000 ± 0.000 | 0.000 ± 0.000 |

At budget 40, the following are averages per trajectory. Label F1 measures agreement with dataset labels on the selected sample, not independent human validation. Runtime is affected by shared-cache hits and method order.

| Method | Label F1 | Usable labels | Runtime (s) |
| --- | --- | --- | --- |
| cluster | 0.333 | 40.0 | 41.7 |
| lts | 0.222 | 40.0 | 37.3 |
| lts_uncertainty | 0.222 | 40.0 | 8.7 |
| random | 0.000 | 40.0 | 45.8 |

### emotions_surprise_local_study

Pool: 1000 records, 32 reference positives.

| Budget | Method | Precision | Recall | F1 | Positives sampled |
| --- | --- | --- | --- | --- | --- |
| 20 | cluster | 0.048 ± 0.082 | 0.002 ± 0.004 | 0.004 ± 0.008 | 0.667 ± 0.577 |
| 20 | lts | 0.000 ± 0.000 | 0.000 ± 0.000 | 0.000 ± 0.000 | 0.667 ± 0.577 |
| 20 | lts_uncertainty | 0.000 ± 0.000 | 0.000 ± 0.000 | 0.000 ± 0.000 | 0.667 ± 0.577 |
| 20 | random | 0.000 ± 0.000 | 0.000 ± 0.000 | 0.000 ± 0.000 | 0.000 ± 0.000 |
| 40 | cluster | 0.000 ± 0.000 | 0.000 ± 0.000 | 0.000 ± 0.000 | 1.333 ± 1.528 |
| 40 | lts | 0.000 ± 0.000 | 0.000 ± 0.000 | 0.000 ± 0.000 | 1.333 ± 1.528 |
| 40 | lts_uncertainty | 0.000 ± 0.000 | 0.000 ± 0.000 | 0.000 ± 0.000 | 1.000 ± 1.000 |
| 40 | random | 0.000 ± 0.000 | 0.000 ± 0.000 | 0.000 ± 0.000 | 1.000 ± 0.000 |

At budget 40, the following are averages per trajectory. Label F1 measures agreement with dataset labels on the selected sample, not independent human validation. Runtime is affected by shared-cache hits and method order.

| Method | Label F1 | Usable labels | Runtime (s) |
| --- | --- | --- | --- |
| cluster | 0.095 | 40.0 | 26.0 |
| lts | 0.167 | 40.0 | 28.7 |
| lts_uncertainty | 0.167 | 40.0 | 6.7 |
| random | 0.000 | 40.0 | 28.3 |

## Findings

On the common earnings task at 40 requests, mean F1 was 0.903 for random sampling, 0.892 for the LTS-inspired sampler, 0.885 for cluster sampling, and 0.792 for the uncertainty extension. With only three seeds on one split, these differences do not establish a reliable ranking.

On grain and surprise at 40 requests, every method had zero held-out recall in each seed. The uncertainty extension did not improve this outcome in the tested setup. This result does not show that larger labeling budgets or other models cannot succeed.

## Interpretation and limitations

## Interpretation and limitations

The methods share a fixed test split; seed variation does not measure uncertainty across datasets. Rare categories can be missed entirely at these small budgets. Performance should be interpreted alongside label agreement and human review, which is still pending. Pool and validation labels are dataset references and may contain errors or differ from the prompts. The original LTS code was not run as a baseline: this framework changes the clusterer, downstream classifier and acceptance loop. Do not infer superiority over the original implementation. Model use has no API fee but consumes local compute and electricity. See methodology.md for details.
