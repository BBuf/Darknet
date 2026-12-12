#include <math.h>
#include <stdio.h>
#include <stdlib.h>

#include "parser.h"
#include "yolo_layer.h"

#define CHECK(expr) do { if (!(expr)) { \
    fprintf(stderr, "line %d failed: %s\n", __LINE__, #expr); \
    exit(EXIT_FAILURE); \
} } while (0)

static int near_value(float actual, float expected)
{
    return fabsf(actual - expected) < 1e-3f;
}

// Run the real CPU forward pass on one synthetic prediction in each head.
// Anchor dimensions below are independent expectations from yolov3-tiny.cfg.
static void trace(layer l, int grid, int anchor, int width, int height)
{
    CHECK(l.batch == 1 && l.n == 3 && l.classes == 80 && l.total == 6);
    CHECK(l.w == grid && l.h == grid && l.mask[1] == anchor);
    const int plane = grid * grid;
    CHECK(l.outputs == 255 * plane);
    const int cell = 8 * grid + 4;   // column 4, row 8
    const int base = 85 * plane + cell;  // local anchor slot 1

    network_state state = {0};
    state.input = calloc(l.outputs, sizeof(float));
    CHECK(state.input);
    state.input[base + 2 * plane] = logf(0.5f);
    state.input[base + 3 * plane] = logf(3.0f);
    state.input[base + 4 * plane] = logf(4.0f);
    state.input[base + 5 * plane] = logf(3.0f);
    state.input[base + 6 * plane] = logf(1.5f);
    forward_yolo_layer(l, state);
    free(state.input);

    // Background logits are zero, so objectness is exactly the threshold.
    CHECK(yolo_num_detections(l, 0.5f) == 1);
    CHECK(yolo_num_detections(l, 0.9f) == 0);
    float probabilities[80] = {0};
    detection det = {0};
    det.prob = probabilities;
    CHECK(get_yolo_detections(l, 416, 416, 416, 416, 0.5f, NULL, 0, &det, 0) == 1);
    CHECK(near_value(det.objectness, 0.8f));
    CHECK(near_value(det.prob[0], 0.6f));
    for (int k = 1; k < 80; ++k) CHECK(det.prob[k] == 0);
    const float stride = 416.0f / grid;
    CHECK(near_value(det.bbox.x, 4.5f * stride));
    CHECK(near_value(det.bbox.y, 8.5f * stride));
    CHECK(near_value(det.bbox.w, 0.5f * width));
    CHECK(near_value(det.bbox.h, 3.0f * height));
    printf("%dx%d slot=1 anchor=%d xywh=(%.1f, %.1f, %.1f, %.1f) scores=(%.2f, %.2f)\n",
           grid, grid, anchor, det.bbox.x, det.bbox.y, det.bbox.w, det.bbox.h,
           det.prob[0], det.prob[1]);

    // A stricter score threshold keeps the box, but drops even class 0.
    // A letterboxed 832x416 image has 104 pixels of top padding at network scale.
    CHECK(get_yolo_detections(l, 832, 416, 416, 416, 0.7f, NULL, 0, &det, 1) == 1);
    CHECK(det.prob[0] == 0);
    CHECK(near_value(det.bbox.x, 9 * stride));
    CHECK(near_value(det.bbox.y, 17 * stride - 208));
    CHECK(near_value(det.bbox.w, width));
    CHECK(near_value(det.bbox.h, 6 * height));
}

int main(int argc, char **argv)
{
    CHECK(argc == 2);
    network net = parse_network_cfg_custom(argv[1], 1, 1);
    CHECK(net.w == 416 && net.h == 416);
    int heads = 0;
    for (int i = 0; i < net.n; ++i) {
        layer l = net.layers[i];
        if (l.type != YOLO) continue;
        if (heads == 0) trace(l, 13, 4, 135, 169);
        else trace(l, 26, 1, 23, 27);
        ++heads;
    }
    CHECK(heads == 2);
    free_network(net);
    return EXIT_SUCCESS;
}
