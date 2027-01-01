# Synthetic airport examples

These 14 JPEGs and the box labels in `labels.json` are from [Simuletic’s Airport Drone Detection Dataset](https://huggingface.co/datasets/Simuletic/Airport_Drone_Threat_And_Safety_Dataset). Copyright Simuletic. Shared under [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/). For other terms, [contact the dataset owner](https://simuletic.com/datasets/airport-drone-threat-safety-dataset).

We converted the PNG samples to JPEG, shortened filenames and converted YOLO annotations to pixel coordinates in left, top, right, bottom order. The scene code maps back to the original sample. For instance, 083-3 is var_083_quadcopter_img3.

Other images from these scenes contributed training cutouts. These positive examples demonstrate the software, with an intentionally narrow range of positions. Keep them out of assessments of performance on new cameras.
