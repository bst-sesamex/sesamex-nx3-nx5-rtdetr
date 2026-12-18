// Copyright (c) 2026 Black Sesame Technologies Inc.
// Licensed under the Apache License, Version 2.0.
// RT-DETR-R18 NPU Backbone+HybridEncoder runner (no <filesystem>).
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <string>
#include <vector>
#include <opencv2/opencv.hpp>

#include "benchmark_timing.h"
#include "bsnn_model_load.h"

int main(int argc, char* argv[]) {
    std::string image_path = "../../test_data/000000000139.jpg";
    std::string model_dir = "../../model/c1200/rtdetr_r18vd-c1200";
    const char* engine_cli = nullptr;
    for (int i = 1; i < argc; ++i) {
        if (bst_bsnn::parse_engine_cli(argc, argv, i, &engine_cli)) continue;
        const bool has_val = i + 1 < argc;
        if (!std::strcmp(argv[i], "-i") && has_val) image_path = argv[++i];
        else if (!std::strcmp(argv[i], "-m") && has_val) model_dir = argv[++i];
        else if (!std::strcmp(argv[i], "-h") || !std::strcmp(argv[i], "--help")) {
            std::printf("Usage: %s -i IMAGE.jpg -m MODEL_DIR [--engine auto|top|lite]\n", argv[0]);
            return 0;
        }
    }

    cv::Mat bgr = cv::imread(image_path, cv::IMREAD_COLOR);
    if (bgr.empty()) {
        std::cerr << "Error: cannot read image " << image_path << "\n";
        return 1;
    }
    cv::Mat resized;
    cv::resize(bgr, resized, cv::Size(640, 640), 0, 0, cv::INTER_LINEAR);

    std::vector<uint8_t> chw(3 * 640 * 640);
    std::vector<cv::Mat> ch(3);
    for (int c = 0; c < 3; ++c) {
        ch[c] = cv::Mat(640, 640, CV_8UC1, chw.data() + c * 640 * 640);
    }
    cv::split(resized, ch);

    BSNN_MODEL model(model_dir, 1, bst_bsnn::resolve_target_engine(engine_cli));
    if (!model.model_init_succ_) {
        std::cerr << "Error: model init failed for " << model_dir << "\n";
        return 1;
    }
    if (!model.Run(chw.data(), chw.size())) {
        std::cerr << "Error: inference failed\n";
        return 1;
    }
    bst_benchmark::print_engine_inference_stats(model.engine_label(), model.LastInferUs());
    std::printf("-> Encoder outputs: %u tensors (p3/p4/p5)\n", model.GetOutputTensorCount());
    return 0;
}
