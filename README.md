# Reading the Darknet source

This is a historical reading copy of [AlexeyAB's Darknet](https://github.com/AlexeyAB/darknet). The [original guide](https://github.com/BBuf/Darknet/blob/fd3471510eb6ce65572777e11c794f829b39cb64/README.md) translates the upstream README and collects GiantPandaCV's twelve-part source walkthrough.

## Follow a detection head

1. Open the [YOLOv3-tiny configuration](cfg/yolov3-tiny.cfg) and find a `[yolo]` block. Its `mask`, `anchors` and `classes` fields specify which boxes the head predicts.
2. In the [configuration parser](src/parser.c), follow `read_cfg` to the `YOLO` branch and `parse_yolo`. This is where the text configuration becomes a layer.
3. Read [the YOLO layer](src/yolo_layer.c). Start with `forward_yolo_layer` and then find `get_yolo_detections` to see the predictions decoded into boxes.

The [GiantPandaCV framework overview](https://mp.weixin.qq.com/s/RruZSl49vv5B0eRif-p9HQ) introduces the data structures. The [YOLOv3 loss walkthrough](https://mp.weixin.qq.com/s/gbRkSWbCtOBxWGziE_XgGw) covers the detection layer in detail.

This copy is preserved for source study. The historical guide records the build environment used at the time.
