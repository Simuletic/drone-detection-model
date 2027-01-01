# How often did the detector find the drone?

**Drone Detection Model · Community 1.0**  
[Study summary](https://simuletic.com/models/drone-detection-model#benchmarks) · [Test a camera](https://simuletic.com/guides/test-drone-detection-on-cctv) · [Credits and terms](NOTICE.md)

In the open-sky replay, the model drew a box on **17,161 of 17,296 positive frames**. That gives 99.22% presence recall. In 414 of those frames no box met our location rule. The more demanding result is **16,747 correct locations out of 17,296**, or 96.83%. There were 1,450 flags on 10,672 frames with no labelled drone.

## Camera footage and scope

We evaluated the buffered video setting on 13 continuous colour views of four flights in the [Albl multi-camera collection](https://github.com/CenekAlbl/drone-tracking-datasets/tree/2c857c97be71834d0791ae8ee4984ffb62b7680a). These fixed ground views were recorded with consumer cameras. The study does not establish performance on installed CCTV systems. The analysed frames were 1920 × 1080 or 1440 × 1080. We sampled approximately five times a second using the recorded frame timeline, resetting memory between views.

The entire collection stayed out of weight fitting. Several camera views cover the same flight. Some views appeared in earlier still checks. Failures observed in earlier experiments informed later model designs. The 13-view replay and its open-sky analysis are retrospective. The results describe recorded frames, with strong correlation between neighbouring samples.

We also report eight earlier recordings separately. This check is useful when planning a camera test because the same settings produced materially different results there.

| Frame measurement | 13 views, open sky | Same 13, full view | 8 earlier views, open sky |
|---|---:|---:|---:|
| Scored frames | 27,968 | 28,475 | 10,917 |
| Excluded frames | 2,381 | 1,874 | 1,939 |
| Positive frames | 17,296 | 17,803 | 5,417 |
| Negative frames | 10,672 | 10,672 | 5,500 |
| True positives, any box | 17,161 | 17,416 | 5,293 |
| False negatives, no box | 135 | 387 | 124 |
| False positives | 1,450 | 1,502 | 1,096 |
| True negatives | 9,222 | 9,170 | 4,404 |
| Presence recall | 99.22% | 97.83% | 97.71% |
| Presence precision | 92.21% | 92.06% | 82.85% |
| Presence accuracy | 94.33% | 93.37% | 88.82% |
| False positive rate | 13.59% | 14.07% | 19.93% |
| Correctly located frames | 16,747 | 16,964 | 4,647 |
| Strict location recall | 96.83% | 95.29% | 85.79% |
| False bursts | 110 | 116 | 72 |
| Visible stretches located | 195 / 195 | 190 / 196 | 88 / 94 |
| Located within 2 seconds of video | 194 / 195 | 187 / 196 | 83 / 94 |

## What counts as a hit?

1. **Presence** asks whether the model returned any box in the region. This can count a bird or another unrelated object as a positive response when a drone is also visible. Precision depends on how often drones appear in the sample. Drone flights are unusually common here.
2. **Location** requires a predicted centre within 10 pixels of the reference on each axis. Predicted width and height must each be between 1.5 and 60 pixels. A very large box can include the drone and fail this rule. The source labels are points. This test is different from box overlap and mAP. There were 549 strict misses in the main replay. Of these, 135 had no output and 414 had output in the wrong place or at the wrong size. A correct location can still be accompanied by extra detections.
3. **Region** uses the first frame to estimate sky and erodes the mask by one cell on each side. Both predicted centres and reference points are filtered. The open-sky replay excludes 507 additional positive frames from the 13 views. A drone outside the region never becomes a negative. A mask that cuts through the flight path is a reason to run the full-frame comparison.
4. **Negative frames** have no labelled drone outside a one-second guard around positive labels. A missing label cannot guarantee an empty sky. Uncertain samples still contribute to temporal context. 
5. **False bursts** group flagged negative samples less than ten sample positions apart. A positive or excluded sample ends the burst. The 13 views contain 35 minutes 34.4 seconds of counted negative exposure at 5 Hz. That is too little to forecast daily alert volume.
6. **Visible stretches** contain at least five consecutive positive samples. One matching location counts as a sighting. The 195 stretches repeat four flight events. The two-second measure includes up to 0.4 seconds of video lookahead. Compute time, video decoding, queueing and delivery are additional.

## Where the result changes

When the buffered profile was first checked on five reserved full views within the 13, it located **5,535 of 6,161** positives, with 637 false frames out of 3,335 negatives. An earlier unfiltered version located 5,588, with 1,791 false frames. Equal performance across backgrounds has yet to be demonstrated. Birds, distant aircraft, cloud edges, fixtures and compression artefacts deserve separate checks.

## Reproduce the workflow

Use [the notebook](Drone-Detection.ipynb) for a local still-image walkthrough. On our CPU run 15 of 15 labelled objects matched at IoU ≥ 0.50, with five extra detections. Those 14 synthetic images are positive examples from scene families used in development. They cannot establish accuracy on unseen cameras.

For an independent check, use a recording you have permission to evaluate. Run the [video command](README.md), review its mask, fill a separate copy of the label template and score it locally. The package does not contain third-party recordings or point annotations. The input labels determine which samples are skipped. Mark uncertain intervals and out-of-region positives yourself. The scorer supports one reference centre per sample.

A Ryzen 5 5600 CPU processed 14 independent 1024 × 1024 stills in a median of 1.50 seconds each. Four batches of eight 1080p samples took 63.8 seconds total on CPU, excluding loading, decoding, visualisation and final flush. On an RTX 5070, two short 1080p checks including local decoding took 11.2 seconds for 80 samples and 6.1 seconds for 40 at batch size eight, excluding model loading and preview rendering. These are local timings. Measure sustained throughput and end-to-end delay on your equipment before choosing hardware.

