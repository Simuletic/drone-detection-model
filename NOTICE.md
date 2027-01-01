# Credits and component terms

Simuletic Drone Detection Model, Community 1.0. Copyright 2027 Simuletic. The [Community licence](LICENSE) applies to Simuletic’s original inference and scoring software, fine-tuning contributions and original graphics. It permits noncommercial research and testing, including isolated internal technical evaluation. Ask [Simuletic](https://simuletic.com/contact?topic=Model%20access&model=drone-detection-model) about commercial use. Source components keep their own terms.

## Distributed components

- **Roboflow RF-DETR Small**. Simuletic adapted the [Small checkpoint](https://huggingface.co/Roboflow/rf-detr-small/tree/3bdc465063270f99769da5a1b4c00c68bd2d439d) for drone detection from camera frames and changes over time. The weights and configurations in `weights/site`, `weights/mixed`, `weights/small` and `weights/change` are modified. The checkpoint headers and configurations identify Simuletic’s modifications. See the [original model card](notices/RF-DETR-Small.md) and [Apache 2.0](notices/Apache-2.0.txt).
- **Roboflow RF-DETR Nano**. The unchanged [Nano checkpoint](https://huggingface.co/Roboflow/rf-detr-nano/tree/9f201577d9415f0378084748d27e68586e6b3600) in `weights/context` provides scene context. [Model card](notices/RF-DETR-Nano.md) and [Apache 2.0](notices/Apache-2.0.txt).
- **EoMT Small**. Copyright 2025 Mobile Perception Systems Lab at TU/e. The unchanged [COCO panoptic model](https://huggingface.co/tue-mps/coco_panoptic_eomt_small_640_2x/tree/10f5326794a8ce7e0e975791033ae1c13aec3767) in `weights/landscape` estimates regions of the scene. The [MIT licence](notices/EoMT-MIT.txt) accompanies it.
- **Simuletic contributions** include the other classifiers, temporal evidence, model assembly, prediction logic, application tools and synthetic examples. The [bundled notebook](Drone-Detection.ipynb) and its original evaluation code also require the [Community licence](LICENSE). Images and labels have the separate noncommercial terms below.
- The graphics and model sheet use IBM Plex by IBM. The model sheet embeds font subsets under the [SIL Open Font License 1.1](notices/IBM-Plex-OFL.txt). Python dependencies are installed separately under their own licences.

## Source acknowledgements

The following sources contributed to fitting and development. These acknowledgements grant no rights over their original images or recordings.

- [DUT Anti-UAV](https://github.com/wangdongdut/DUT-Anti-UAV), Jie Zhao, Jingshu Zhang, Dongdong Li and Dong Wang, and the [DUT tracking archive](https://huggingface.co/datasets/aegean-ai/dut-anti-uav). The repository and mirror display Apache 2.0. We do not distribute the externally hosted source archives.
- [Simuletic Airport Drone Detection Dataset](https://simuletic.com/datasets/airport-drone-threat-safety-dataset). We used synthetic drone cutouts on different backgrounds. The included demonstration JPEGs are converted samples with box labels in pixel coordinates. They belong to the same scene families and retain the [CC BY-NC-SA 4.0 sample terms](examples/README.md).
- [Open Images](https://storage.googleapis.com/openimages/web/factsfigures.html). Backgrounds and visual distractors were cropped, resized, composited or annotated. See the [photographer, original URL and licence for each image](notices/open-images.json). These records list [CC BY 2.0](https://creativecommons.org/licenses/by/2.0/). Open Images annotations are under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).
- Jorge Godoy, Antonio Artuñedo and Jorge Villagra, [Intersection Monitoring](https://zenodo.org/records/7727882), and Versa Syahputra Santo, Gamma Kosala and Rifki Wijaya, [Motorcycle Crime Gangs in CCTV Video Footage](https://data.mendeley.com/datasets/d6x6hw8gyh/1). Selected traffic frames were sampled, resized and used for background and motion examples. Both records identify [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).
- [Five sky and weather clips from Wikimedia Commons](notices/sky-clips.json). Frames were sampled, cropped and used in composites. The file lists each author, original link and individual terms.

## Real-camera evaluation

We report Simuletic’s aggregate research measurements on [Čeněk Albl and contributors’ multi-camera flight recordings](https://github.com/CenekAlbl/drone-tracking-datasets/tree/2c857c97be71834d0791ae8ee4984ffb62b7680a), published under [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/). The recordings and annotations were kept out of fitting. This package contains no frames, clips or reference coordinates from that collection. Consult the creators for rights to reuse their data. No endorsement by any source or contributor is implied.

