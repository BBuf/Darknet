# Reading the Darknet source

This is a historical reading copy of [AlexeyAB's Darknet](https://github.com/AlexeyAB/darknet). The [original guide](https://github.com/BBuf/Darknet/blob/fd3471510eb6ce65572777e11c794f829b39cb64/README.md) translates the upstream README and collects GiantPandaCV's twelve-part source walkthrough.

## Follow a detection head

1. Open the [YOLOv3-tiny configuration](cfg/yolov3-tiny.cfg) and find a `[yolo]` block. Its `mask`, `anchors` and `classes` fields specify which boxes the head predicts.
2. In the [configuration parser](src/parser.c), follow `read_cfg` to the `YOLO` branch and `parse_yolo`. This is where the text configuration becomes a layer.
3. Read [the YOLO layer](src/yolo_layer.c). Start with `forward_yolo_layer` and then find `get_yolo_detections` to see the predictions decoded into boxes.

The [GiantPandaCV framework overview](https://mp.weixin.qq.com/s/RruZSl49vv5B0eRif-p9HQ) introduces the data structures. The [YOLOv3 loss walkthrough](https://mp.weixin.qq.com/s/gbRkSWbCtOBxWGziE_XgGw) covers the detection layer in detail.

This copy is preserved for source study. The historical guide records the build environment used at the time.

## Decode two boxes without downloading weights

The [CPU example](tests/trace_yolo_heads.c) parses the checked-in configuration, injects synthetic logits into both YOLO layers and calls the same forward and decode functions used during inference. It skips the convolutional backbone. Run from the repository root with CMake, a C/C++ compiler and a static CPU build.

```sh
cmake -S . -B build_cpu -DBUILD_SHARED_LIBS=OFF -DENABLE_CUDA=OFF \
  -DENABLE_CUDNN=OFF -DENABLE_CUDNN_HALF=OFF -DENABLE_OPENCV=OFF -DENABLE_ZED_CAMERA=OFF
cmake --build build_cpu --target trace_yolo_heads --parallel 4
ctest --test-dir build_cpu -V -R yolo-heads
```

The run prints centers and sizes in pixels on a 416 × 416 input, before clipping or NMS.

```text
13x13 slot=1 anchor=4 xywh=(144.0, 272.0, 67.5, 507.0) scores=(0.60, 0.00)
26x26 slot=1 anchor=1 xywh=(72.0, 136.0, 11.5, 81.0) scores=(0.60, 0.00)
```

| Step | What to check in [yolo_layer.c](src/yolo_layer.c) |
| --- | --- |
| Find one prediction | With 80 classes, slot 1 starts at channel 85. For a square grid of width G, column 4 and row 8 have offset `85*G*G + 8*G + 4`. Add `2*G*G` to reach the width logit. |
| Choose its anchor | Local slot 1 indexes `mask[1]`. The coarse head uses anchor 4 (135 × 169), the fine head uses anchor 1 (23 × 27). All indices start at zero. |
| Apply the logits | Zero center logits give offsets of 0.5 at this configuration's default scale. Width and height bypass the sigmoid. Exponentiating log(0.5) and log(3) halves the width and triples the height. The first box can extend past the image. |
| Filter the scores | At threshold 0.5, objectness 0.8 survives. Multiplying by class probabilities 0.75 and 0.60 yields 0.60 and 0.48. The second score becomes zero. Raising the threshold to 0.7 still returns one candidate with all class scores zero. |
| Undo letterboxing | An 832 × 416 image scales to 416 × 208 with 104 pixels of padding above it. The coarse center maps to `(2*144, 2*(272-104)) = (288, 336)`. |

The test checks both grids, both thresholds and the restored pixel coordinates. It measures decoder behavior only. For the standalone CPU executable, `make -j4 OPTS=-O2 darknet` also works from a clean checkout.
