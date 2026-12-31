// Copyright 2026 GIBEREZ
// SPDX-License-Identifier: BSD-3-Clause

#include "yolo26.h"
#include <iostream>

int main()
{
    try
    {
        yolo26::Runner model("weights/yolo26n_ncnn_model");
        model.predict("weights/bus.jpg", "runs/yolo26n");
        return 0;
    }
    catch (const std::exception& e)
    {
        std::cerr << e.what() << '\n';
        return 1;
    }
}
