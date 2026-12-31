// Copyright 2026 GIBEREZ
// SPDX-License-Identifier: BSD-3-Clause

#include "yolo26.h"
#if NCNN_CUDA
#include <gpu.h>
#endif

#define STB_IMAGE_STATIC
#define STB_IMAGE_IMPLEMENTATION
#include <stb_image.h>

#include <algorithm>
#include <cmath>
#include <fstream>
#include <iostream>
#include <memory>
#include <mutex>
#include <stdexcept>

namespace yolo26 {

namespace fs = std::filesystem;
using std::string;
using std::vector;
using ncnn::Mat;

// Read the block layout written by the Ultralytics NCNN exporter.
static void load_metadata(Model& model)
{
    const fs::path path = model.dir / "metadata.yaml";
    std::ifstream in(path);
    if (!in) throw std::runtime_error("Expected metadata.yaml or info.txt in " + model.dir.string());

    int height = 0, width = 0;
    bool names = false;
    string line;
    while (std::getline(in, line))
    {
        if (!line.empty() && line.back() == '\r') line.pop_back();
        if (line.empty()) continue;
        if (line.front() != ' ') names = false;
        if (line.rfind("task: ", 0) == 0)
            model.task = line.substr(6);
        else if (line == "imgsz:")
        {
            char first, second;
            if (!(in >> first >> height >> second >> width) || first != '-' || second != '-')
                throw std::runtime_error("Invalid imgsz in " + path.string());
        }
        else if (line == "names:")
            names = true;
        else if (names)
        {
            const string key = "  " + std::to_string(model.labels.size()) + ": ";
            if (line.rfind(key, 0) != 0 || line.size() == key.size())
                throw std::runtime_error("Invalid class list in " + path.string());
            model.labels.push_back(line.substr(key.size()));
        }
        else if ((line.rfind("batch:", 0) == 0 && line != "batch: 1")
              || (line.rfind("channels:", 0) == 0 && line != "channels: 3")
              || (line.rfind("end2end:", 0) == 0 && line != "end2end: false")
              || (line.rfind("  quantize:", 0) == 0 && line != "  quantize: null"))
            throw std::runtime_error("Expected a batch-1 RGB FP32 export without embedded NMS in " + path.string());
    }
    if (height <= 0 || width != height || model.labels.empty())
        throw std::runtime_error("Expected a square input and class names in " + path.string());
    model.size = width;
    model.classes = int(model.labels.size());
}

Model::Model(const fs::path& directory) : dir(directory)
{
    std::ifstream in(dir / "info.txt");
    if (in)
    {
        if (!(in >> task >> size >> classes) || size <= 0 || classes <= 0)
            throw std::runtime_error("Invalid " + (dir / "info.txt").string());
        string label;
        std::getline(in, label);
        while (std::getline(in, label)) labels.push_back(label);
        if (int(labels.size()) != classes)
            throw std::runtime_error("Label count mismatch in " + dir.string());
    }
    else
    {
        load_metadata(*this);
    }
    if (task != "detect" && task != "segment" && task != "semantic" && task != "depth"
        && task != "classify" && task != "pose" && task != "obb")
        throw std::runtime_error("Unsupported task " + task);
}

Image::Image(const Model& model, const string& path)
{
    int channels;
    std::unique_ptr<unsigned char, decltype(&stbi_image_free)> rgb(
        stbi_load(path.c_str(), &width, &height, &channels, 3), stbi_image_free);
    if (!rgb) throw std::runtime_error("Cannot load " + path);
    const int side = model.size;
    gain = float(side) / std::max(width, height);
    rw = std::max(1, int(std::round(width * gain)));
    rh = std::max(1, int(std::round(height * gain)));
    if (model.task == "classify")
    {
        const int crop = std::min(width, height);
        input = Mat::from_pixels_roi_resize(rgb.get(), Mat::PIXEL_RGB, width, height,
            (width - crop) / 2, (height - crop) / 2, crop, crop, side, side);
    }
    else
    {
        if (model.task == "depth") rw = rh = side;
        left = (side - rw) / 2;
        top = (side - rh) / 2;
        Mat small = Mat::from_pixels_resize(rgb.get(), Mat::PIXEL_RGB, width, height, rw, rh);
        if (small.empty()) throw std::runtime_error("Cannot resize image");
        ncnn::copy_make_border(small, input, top, side - rh - top, left, side - rw - left,
                               ncnn::BORDER_CONSTANT, 114.f);
    }
    if (input.empty()) throw std::runtime_error("Preprocessing failed");
    const float norm[] = {1.f / 255, 1.f / 255, 1.f / 255};
    input.substract_mean_normalize(nullptr, norm);
}

static ncnn::Option options(Backend backend, int device)
{
    ncnn::Option opt;
    if (backend == Backend::CPU) return opt;
#if NCNN_CUDA
    if (device == -1) device = ncnn::get_default_gpu_index_cuda();
    if (device >= 0 && device < ncnn::get_gpu_count_cuda())
    {
        opt.use_cuda = true;
        opt.cuda_device_index = device;
        opt.use_packing_layout = false;
        return opt;
    }
#endif
    if (backend == Backend::CUDA) throw std::runtime_error("CUDA device unavailable");
    return opt;
}

Runner::Runner(const fs::path& directory, Backend backend, int device) : Runner(Model(directory), backend, device)
{
}

Runner::Runner(const Model& model, Backend backend, int device)
    : Runner(model, options(backend, device), backend == Backend::Auto)
{
}

Runner::Runner(const Model& m, const ncnn::Option& opt, bool automatic)
    : model(m), automatic(automatic)
{
    try
    {
        load(opt);
    }
    catch (const std::runtime_error& e)
    {
#if NCNN_CUDA
        if (automatic && opt.use_cuda)
        {
            fallback(e.what());
            return;
        }
#endif
        throw;
    }
}

void Runner::fallback(const char* reason) const
{
    std::cerr << reason << ". Using CPU.\n";
    net.clear();
    load(ncnn::Option());
}

void Runner::load(const ncnn::Option& options) const
{
    output_indexes.clear();
    net.opt = options;
    auto& opt = net.opt;
    opt.num_threads = 6;
    opt.use_fp16_packed = opt.use_fp16_storage = opt.use_fp16_arithmetic = opt.use_fp16_uniform = false;
    opt.use_bf16_storage = opt.use_bf16_packed = false;
    opt.use_int8_inference = opt.use_int8_storage = opt.use_int8_arithmetic = false;
    opt.use_int8_packed = opt.use_int8_uniform = false;
#if NCNN_CUDA
    opt.use_tf32_arithmetic = false;
#endif

    const fs::path param = model.dir / "model.ncnn.param";
    const fs::path bin = model.dir / "model.ncnn.bin";
    if (net.load_param(param.c_str()) != 0) throw std::runtime_error("Cannot load " + param.string());
    if (net.load_model(bin.c_str()) != 0) throw std::runtime_error("Cannot load " + bin.string());

    const size_t count = model.task == "segment" ? 2 : 1;
    if (net.input_indexes().size() != 1 || net.output_indexes().size() != count)
        throw std::runtime_error("Unexpected number of inputs or outputs in " + param.string());

#if NCNN_CUDA
    if (options.use_cuda)
    {
        if (!opt.use_cuda || opt.cuda_device_index != options.cuda_device_index)
            throw std::runtime_error("Failed to bind CUDA device " + std::to_string(options.cuda_device_index));
        for (const auto* layer : net.layers())
            if (layer->type != "Input" && !layer->support_cuda)
                throw std::runtime_error("Unsupported CUDA layer " + layer->type + " " + layer->name);
    }
#endif

    // A segmentation export may list the mask prototypes before the detection head.
    const auto& names = net.output_names();
    vector<int> indexes(count);
    for (size_t i = 0; i < count; ++i)
    {
        const string name = "out" + std::to_string(i);
        const auto it = std::find(names.begin(), names.end(), name);
        if (it == names.end()) throw std::runtime_error("Missing output " + name);
        indexes[i] = net.output_indexes()[it - names.begin()];
    }
    output_indexes.swap(indexes);
}

Outputs Runner::forward(const Mat& input) const
{
    if (output_indexes.empty()) throw std::runtime_error("Model is not loaded");
    auto ex = net.create_extractor();
    if (ex.input(net.input_indexes().front(), input) != 0) throw std::runtime_error("Cannot set input");
    Outputs outputs(output_indexes.size());
    for (size_t i = 0; i < outputs.size(); ++i)
    {
        // The Mat overload lets ncnn download directly into its pinned host pool.
        Mat& out = outputs[i];
        const int rc = ex.extract(output_indexes[i], out);
        if (rc != 0 || out.empty() || out.elemsize != sizeof(float) || out.elempack != 1)
            throw std::runtime_error("Cannot extract FP32 out" + std::to_string(i) + " (rc=" + std::to_string(rc) + ")");
    }
    return outputs;
}

void Runner::predict(const fs::path& image_path, const fs::path& prefix) const
{
    const Image image(model, image_path.string());
    decode(model, image, run(image.input), prefix);
}

Outputs Runner::run(const Mat& input) const
{
    if (input.dims != 3 || input.w != model.size || input.h != model.size || input.c != 3
        || input.elemsize != sizeof(float) || input.elempack != 1 || input.empty())
        throw std::invalid_argument("Expected a square FP32 RGB input at the model resolution");

#if NCNN_CUDA
    if (automatic)
    {
        // Other extractors must finish before a failed CUDA net is reloaded on CPU.
        std::shared_lock lock(mutex);
        if (!net.opt.use_cuda) return forward(input);
        try
        {
            return forward(input);
        }
        catch (const std::runtime_error& e)
        {
            lock.unlock();
            std::unique_lock reload(mutex);
            if (net.opt.use_cuda) fallback(e.what());
            return forward(input);
        }
    }
#endif
    return forward(input);
}

} // namespace yolo26
