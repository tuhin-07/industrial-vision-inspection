# Release decision for the fixture station

**Hold automatic release.** Both detectors routed 12 of 12 synthetic defective items to inspection. Both also routed every good item photographed under the simulated lighting shift. At the assumed defect prevalence of 0.5%, this would exhaust the 500-review budget by the time 500 shifted-light items had arrived.

The engineering objective is to inspect one item per second while catching at least 90% of defects and using at most 5% of operator capacity measured as a fraction of arriving items. Both review levels consume one review. This decision applies to the fixture simulation. The actual industrial operating point remains unmeasured.

## Evidence

The recorded run used 28 synthetic training images, 48 good calibration images and 48 held-out test images. The test set contained 6 defective and 18 good images per lighting condition. The baseline used FFT registration with a median template. The PyTorch candidate used an untrained, seeded ResNet-18 encoder and a 512-patch memory bank.

| Measured on the local Mac | Baseline | Candidate |
|---|---:|---:|
| Defects routed, regular light | 6 / 6 | 6 / 6 |
| Good parts flagged, regular light | 2 / 18 | 2 / 18 |
| Defects routed, shifted light | 6 / 6 | 6 / 6 |
| Good parts flagged, shifted light | 18 / 18 | 18 / 18 |
| Projected reviews per 10,000 arrivals, equal lighting mix | 5,578 | 5,578 |
| Active-only p95 including decision commit | 2.6 ms | 5.8 ms |

Paired scoring measured 8.3 ms at p95. Compute capacity is adequate for these small fixtures. Human review is the limiting resource. Even under regular lighting the point estimate is about 1,156 reviews per 10,000 arrivals. The 95% Wilson interval for recall across all 12 defects is approximately 76%–100%. That sample leaves material uncertainty about a 90% recall target.

The [offline evidence viewer](fixture-benchmark.html) includes examples with the original, anomaly overlay and available defect mask. The simulated glare changes a broad region of otherwise acceptable metal. Inspect the affected good parts alongside the scratched examples to see why increasing the threshold could also lose useful signal. Each model flagged two regular-light good parts, but the affected item IDs differed.

## Engineering decisions

**Keep the simpler detector active in the demonstration.** At these frozen thresholds the model change adds CPU time and does not recover any additional defects. The station still supports promotion and rollback so reviewers can exercise both operations. For a real evaluation, repeat this comparison with a pretrained encoder and target-resolution imagery. Resizing to a 384-pixel long edge can erase small defects.

**Bundle the threshold with the model.** Switching only the scoring function would silently reinterpret the numeric cutoffs. The manifest, artifact and engine hashes let the operator identify exactly which version produced a historical decision. Operator verdicts remain separate from benchmark labels, and shadow failures cannot enqueue work.

**Spend the next experiment on acquisition.** Once real images are available, evaluate the frozen models on the Sheet Metal public lighting splits. Capture the same physical parts under controlled exposure and the proposed station lighting, group train/test samples by physical part, and measure recall and good-part flags under each condition. Estimate actual incoming defect prevalence and sustainable reviews per shift with an operator. Replace the simulated assumptions before a new release decision.

The fixture run establishes replay, evidence capture, human adjudication, shadow isolation and recovery. Public benchmark scores, camera-to-decision latency, operator handling time and performance under a real production lighting mix require additional measurements.
