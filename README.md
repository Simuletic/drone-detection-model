# Drone Detection Model for CCTV Cameras

Find small drones in daytime video from a fixed ground camera. The model puts a box around each candidate and records when it appeared. Start with a clear view of the sky above a roof, runway or site perimeter.

**Noncommercial research and testing only.** The [Simuletic Community licence](LICENSE) covers Simuletic’s original code, fine-tuned weights and bundled notebook. For a customer pilot, product or operational deployment, [request a written licence](https://simuletic.com/contact?topic=Model%20access&model=drone-detection-model) or email [contact@simuletic.com](mailto:contact@simuletic.com).

![Simuletic drone detection model with a predicted box around a quadcopter above a cloud and a magnified view of the same pixels](assets/drone-detection-model.jpg)

*Simuletic synthetic airport image. The box is an actual still-image prediction. The inset enlarges the same image after inference.*

[Model and benchmarks](https://simuletic.com/models/drone-detection-model) · [Model sheet (PDF)](assets/Drone-Detection-Model.pdf) · [Test your own camera](https://simuletic.com/guides/test-drone-detection-on-cctv) · [Hugging Face](https://huggingface.co/Simuletic/drone-detection-model) · [GitHub](https://github.com/Simuletic/drone-detection-model) · [Kaggle](https://www.kaggle.com/models/simuletic/drone-detection-model)

## What did we find on real footage?

On 13 ground-camera views of four flights, the buffered model found the drone in the right place on **16,747 of 17,296 open-sky frames**. It drew a box somewhere in the sky in 17,161 of those frames. A bird elsewhere in the image could count for that second measurement.

| Open-sky replay | Measurement |
|---|---:|
| Strict location recall | 16,747 / 17,296 · 96.83% |
| Presence recall | 17,161 / 17,296 · 99.22% |
| Presence precision | 17,161 / 18,611 · 92.21% |
| Presence accuracy | 26,383 / 27,968 · 94.33% |
| False positives on frames with no labelled drone | 1,450 / 10,672 · 13.59% |
| False bursts | 110 over 35 min 34.4 s of negative samples |

The cameras shared flights and locations. This retrospective replay applies a sky mask to predictions and labels. It excludes 507 positive frames outside the mask. On the full view, strict location recall was 95.29%. On eight earlier views, the same open-sky setting located 4,647 of 5,417 positive frames (85.79%). The recordings were held out of training. They came from consumer cameras set up in the field. Measure performance again on the intended CCTV installation.

[Read the protocol, counts, hardware timings and limitations](BENCHMARKS.md) · [Albl and contributors’ original study data](https://github.com/CenekAlbl/drone-tracking-datasets)

## Try a photograph

Use Python 3.12. Download and unpack the [complete Community release](https://github.com/Simuletic/drone-detection-model/releases/tag/v1.0.0) and start at the virtual environment step inside the extracted folder. Alternatively, clone the code below. When the bundled weights are absent, the first run retrieves the versioned weights from Hugging Face and verifies their SHA-256 digests. The download is about 679 MB.

```bash
git clone https://github.com/Simuletic/drone-detection-model.git
cd drone-detection-model
python -m venv .venv
source .venv/bin/activate
python -m pip install .
python -m simuletic_drone examples/pair.jpg --out pair-review
```

Open `pair-review/preview.jpg` and compare the two boxes with the original. The [evaluation notebook](Drone-Detection.ipynb) walks through 14 synthetic airport images with 15 labelled drones. Our CPU run matched all 15 at IoU ≥ 0.50 and returned five extra boxes. Related scenes were used for training. Treat this as a check of the installation. For local notebook use, install Jupyter and Matplotlib and open it inside the complete distribution. [Airport sample and terms](https://simuletic.com/datasets/airport-drone-threat-safety-dataset).

## Try a video

Give it one continuous daytime recording with a fixed view and a known constant frame rate of 5–240 fps. Split at every edit, pan, zoom or resolution change. Convert variable-rate recordings to an aligned constant-rate file before evaluation.

```bash
python -m simuletic_drone camera.mp4 --out sky-review
python -m simuletic_drone camera.mp4 --full-frame --out whole-review
```

- **preview.mp4** shows the sampled frames and boxes at 5 Hz. The preview has no audio.
- **sky-mask.png** shows where the default video setting accepts centres. White is included. Check the horizon. If a flight crosses the excluded region, compare the full frame.
- **predictions.jsonl** records the source frame, time, analysed dimensions, candidate flag, lookahead and boxes in left, top, right, bottom pixel coordinates. `rank` is an ordering score. Video wider than 1920 pixels is resized proportionally.
- **summary.json** counts flags and boxes. A flag is a request for review. The detector can mistake birds, aircraft, clouds or fixed objects for drones.
- **labels.csv** is a blank reference template. It contains no guessed labels. Use an empty output folder per run.

Use `--device cpu` or `--device cuda` to choose hardware. Install the appropriate PyTorch build first. Use `--weights /path/to/weights --offline` to run entirely from disk. For long clips, `--no-preview` skips preview encoding. The model processes media locally.

## Score a recording

Label the original frames before inspecting detections. In a copy of `labels.csv`, set `reference` to `yes`, `no` or `skip`. Mark uncertain frames, guard intervals and out-of-region positives as `skip`. For one visible drone, add its centre in `cx` and `cy` using the analysed dimensions. Leave both blank to score presence alone.

```bash
python -m simuletic_drone.score sky-review --labels reviewed.csv
```

The scorer rejects unlabelled rows and reports the denominators. It calculates strict location recall only on manually centred frames. For large targets, use a separate box-overlap analysis. See the [camera guide](https://simuletic.com/guides/test-drone-detection-on-cctv) before comparing different sites.

## Python API

```python
import cv2
from simuletic_drone import DroneDetector

detector = DroneDetector(mode="image")
result = detector.predict(cv2.imread("examples/cloud.jpg"))
print(result.drone_present, [box.xyxy for box in result.detections])
```

For video, initialise `DroneDetector(mode="video")`. Pass up to eight consecutive OpenCV BGR frames at a time, sampled at five per second. Collect every result from `feed(frames)` and then `finish()`, which returns the last buffered samples. Use `reset()` between recordings. Results carry their original sample number. The video model can use two later samples, adding up to 0.4 seconds of video context plus computation and batching delay. Image mode processes one still without that context. This is a multi-component PyTorch package. Load it with the supplied class.

## What runs under the hood?

Simuletic Community 1.0 packages the v17 buffered detector and its still-image setting. Four fine-tuned RF-DETR Small checkpoints examine appearance and changes between frames. RF-DETR Nano supplies scene context. EoMT Small estimates the sky. Smaller convolutional networks help evaluate faint objects and motion. The model uses both real and synthetic data. This release contains inference, scoring tools and weights. [Component credits and rights](NOTICE.md).

## Fine-tuning for your cameras

A small drone against clouds can occupy just a few pixels. Near a tree line the same camera may need a different approach. Send your resolution, field of view, approximate drone size in pixels and the number of false alerts your team could review. We can fine-tune for your cameras and compare both versions on separate flights and quiet recordings. The result tells you whether accuracy improved at your site.

[Discuss a camera test and commercial licence](https://simuletic.com/contact?topic=Model%20access&model=drone-detection-model). Please describe the installation first. Agree on permission, secure transfer and retention before sending any footage. Keep a person in the review loop. This model cannot certify that airspace is clear.

