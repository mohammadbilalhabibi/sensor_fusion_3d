# Data, weights and code from others

| What | Where it is used | Source | Licence |
|---|---|---|---|
| KITTI object detection data set: LiDAR, left colour image, calibration, labels | training and tests; the six sample frames in `examples/` are made from it | A. Geiger, P. Lenz, R. Urtasun, *Are we ready for autonomous driving? The KITTI vision benchmark suite*, CVPR 2012, [cvlibs.net/datasets/kitti](https://www.cvlibs.net/datasets/kitti/), loaded from the [Registry of Open Data on AWS](https://registry.opendata.aws/kitti/) | [CC BY-NC-SA 3.0](https://creativecommons.org/licenses/by-nc-sa/3.0/): name the authors, no commercial use, same licence for changed versions |
| KITTI raw data, recording 2011_09_29_drive_0071: LiDAR, left colour image, calibration | the animation `docs/demo.gif` | A. Geiger, P. Lenz, C. Stiller, R. Urtasun, *Vision meets robotics: The KITTI dataset*, IJRR 2013, [cvlibs.net/datasets/kitti](https://www.cvlibs.net/datasets/kitti/raw_data.php), loaded from the [Registry of Open Data on AWS](https://registry.opendata.aws/kitti/) | [CC BY-NC-SA 3.0](https://creativecommons.org/licenses/by-nc-sa/3.0/) |
| Lists of the usual training and validation frames (`train.txt`, `val.txt`) | loaded by `fusion3d.download`, not part of this repository | [OpenPCDet](https://github.com/open-mmlab/OpenPCDet) | Apache 2.0 |
| LRASPP with MobileNetV3-Large, trained on COCO images | the image network; loaded from torchvision at the first start; `weights/image_layers.pt` holds only my own last layers | [torchvision](https://docs.pytorch.org/vision/stable/models/lraspp.html) | BSD 3-Clause, text in [`licenses/torchvision.txt`](licenses/torchvision.txt) |
| KITTI's own evaluation program (`evaluate_object.cpp`) | only to check my version of the metric in `scripts/check_metric.py`, not part of this repository | KITTI development kit `devkit_object.zip`, loaded by `fusion3d.download` | that of the data set |
| ONNX Runtime header files | only to build the C++ program, not part of this repository | [microsoft/onnxruntime](https://github.com/microsoft/onnxruntime) | MIT |

The code of this project is under the MIT licence, see [`LICENSE`](../LICENSE). It does not cover the KITTI data and the
weights below.

What follows from this:

- The files in `examples/` and the animation `docs/demo.gif` are KITTI data and are under [CC BY-NC-SA
  3.0](https://creativecommons.org/licenses/by-nc-sa/3.0/), like the original. The labels and calibration files in
  `examples/` are unchanged. Changes to the points and images: only points inside the image are kept, up to 60 m
  ahead, 40 m to each side and between 4 m below and 3 m above the LiDAR. Their positions are rounded to 2 mm and
  their reflectivity to 1/255, and the number of the laser is added. The images are stored as JPEG. In the animation,
  points and boxes are drawn in, the heads of near people are blurred and the size is reduced.
- The weights in `weights/` were trained with KITTI. I put them under CC BY-NC-SA 3.0 as well. It is not settled whether
  trained weights must take over this licence, so this is the careful choice.
- No code was copied from the projects named in the README. The ideas that I use are named where they
  are used.
