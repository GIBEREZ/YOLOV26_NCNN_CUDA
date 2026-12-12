// Copyright 2026 GIBEREZ
// SPDX-License-Identifier: BSD-3-Clause

#include "net.h"
#if NCNN_CUDA
#include <cuda_runtime_api.h>
#endif
#if NCNN_VULKAN
#include "gpu.h"
#endif
#define STB_IMAGE_STATIC
#define STB_IMAGE_IMPLEMENTATION
#include "stb_image.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstring>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <memory>
#include <numeric>
#include <stdexcept>
#include <string>
#include <vector>

namespace fs = std::filesystem;
using std::string;
using std::vector;
using ncnn::Mat;
using Outputs = vector<Mat>;

static void check(bool ok, const string& reason)
{
    if (!ok) throw std::runtime_error(reason);
}

struct Model
{
    fs::path dir;
    string task;
    int size = 0, classes = 0;
    vector<string> labels;

    explicit Model(const string& name) : dir(fs::path("weights") / (name + "_ncnn_model"))
    {
        std::ifstream in(dir / "info.txt");
        check(bool(in >> task >> size >> classes) && size > 0 && classes > 0, "Invalid or missing info.txt");
        string label;
        std::getline(in, label);
        while (std::getline(in, label)) labels.push_back(label);
        check(int(labels.size()) == classes, "Label count mismatch");
    }
};

struct Image
{
    Mat input;
    int width, height, left = 0, top = 0, rw, rh;
    float gain;
    Image(const Model& model, const string& path)
    {
        int channels;
        std::unique_ptr<unsigned char, decltype(&stbi_image_free)> rgb(
            stbi_load(path.c_str(), &width, &height, &channels, 3), stbi_image_free);
        check(bool(rgb), "Cannot load " + path);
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
            ncnn::copy_make_border(small, input, top, side - rh - top, left, side - rw - left,
                                   ncnn::BORDER_CONSTANT, 114.f);
        }
        check(!input.empty(), "Preprocessing failed");
        const float norm[] = {1.f / 255, 1.f / 255, 1.f / 255};
        input.substract_mean_normalize(nullptr, norm);
    }
};

#if NCNN_CUDA
static auto cuda_device()
{
    using namespace ncnn;
    cudaDeviceProp props{};
    cudaError_t rc = cudaSetDevice(0);
    if (rc == cudaSuccess) rc = cudaGetDeviceProperties(&props, 0);
    if (rc != cudaSuccess) throw std::runtime_error(cudaGetErrorString(rc));
    return props;
}
#endif

#if NCNN_VULKAN
static int match_vulkan(const char* uuid)
{
    check(ncnn::create_gpu_instance() == 0 && ncnn::vkGetPhysicalDeviceProperties2KHR, "Vulkan UUID unavailable");
    for (int i = 0; i < ncnn::get_gpu_count(); i++)
    {
        VkPhysicalDeviceIDProperties ids{};
        ids.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_ID_PROPERTIES;
        VkPhysicalDeviceProperties2KHR props{};
        props.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2_KHR;
        props.pNext = &ids;
        ncnn::vkGetPhysicalDeviceProperties2KHR(ncnn::get_gpu_info(i).physicalDevice(), &props);
        if (!std::memcmp(ids.deviceUUID, uuid, sizeof(ids.deviceUUID))) return i;
    }
    throw std::runtime_error("No Vulkan device matching CUDA UUID");
}
#endif

struct Runner
{
#if NCNN_CUDA
    ncnn::CudaAllocator pool; // Must outlive the network and its tensors.
#endif
    ncnn::Net net;
    string backend;
    int outputs;

    Runner(const Model& m, const string& mode, int vk = -1) : backend(mode), outputs(m.task == "segment" ? 2 : 1)
    {
        auto& o = net.opt;
        o.num_threads = 6;
        o.use_fp16_packed = o.use_fp16_storage = o.use_fp16_arithmetic = o.use_fp16_uniform = false;
        o.use_bf16_storage = o.use_bf16_packed = false;
        o.use_int8_inference = o.use_int8_arithmetic = o.use_int8_storage = o.use_int8_packed = false;
#if NCNN_CUDA
        o.use_cuda = mode == "cuda";
        if (o.use_cuda)
        {
            cuda_device();
            o.use_packing_layout = false;
            if (std::getenv("YOLO_DEFAULT_POOL") == nullptr)
            {
                check(pool.create(0, 512u * 1024u * 1024u) == 0, "CUDA memory pool creation failed");
                o.blob_cudaallocator = o.workspace_cudaallocator = &pool;
            }
        }
#endif
#if NCNN_VULKAN
        o.use_vulkan_compute = mode == "vulkan";
        o.vulkan_device_index = vk;
#endif
        auto param = m.dir / (mode == "cpu" ? "model.ncnn.param" : "gpu.param");
        check(!net.load_param(param.string().c_str()), mode + " load_param " + param.string());
        check(!net.load_model((m.dir / "model.ncnn.bin").string().c_str()), mode + " load_model");
        check(net.input_names().size() == 1 && int(net.output_names().size()) == outputs, mode + " unexpected I/O");
        for (const ncnn::Layer* l : net.layers())
        {
            if (l->type == "Input") continue;
#if NCNN_CUDA
            if (mode == "cuda") check(o.use_cuda && l->support_cuda, "CUDA fallback: " + l->type + " " + l->name);
#endif
#if NCNN_VULKAN
            if (mode == "vulkan") check(o.use_vulkan_compute && l->support_vulkan, "Vulkan fallback: " + l->type + " " + l->name);
#endif
        }
        std::cerr << mode << " layers=" << net.layers().size() << " outputs=" << outputs << '\n';
    }

    Outputs run(const Mat& input) const
    {
        auto ex = net.create_extractor();
        check(!ex.input("in0", input), backend + " input failed");
        Outputs result(outputs);
        for (int i = 0; i < outputs; ++i)
        {
            string name = "out" + std::to_string(i);
            int rc = ex.extract(name.c_str(), result[i]);
            check(!rc && !result[i].empty() && result[i].elemsize == 4 && result[i].elempack == 1,
                  backend + " extract " + name + " failed " + std::to_string(rc));
        }
        return result;
    }
};

struct Error
{
    double max_abs = 0, rel_l2 = 0;
};

static Error compare(const Outputs& ref, const Outputs& out, const string& name)
{
    Error e;
    check(ref.size() == out.size(), "Output count mismatch");
    for (size_t k = 0; k < out.size(); ++k)
    {
        const Mat& a = ref[k];
        const Mat& b = out[k];
        check(a.dims == b.dims && a.w == b.w && a.h == b.h && a.d == b.d && a.c == b.c, "Output shape mismatch");
        double sum = 0, diff = 0, peak = 0;
        for (int q = 0; q < a.c; ++q)
        {
            const float* x = (const float*)a.data + q * a.cstep;
            const float* y = (const float*)b.data + q * b.cstep;
            for (int j = 0; j < a.w * a.h * a.d; ++j)
            {
                const double d = double(x[j]) - y[j];
                if (!std::isfinite(d)) throw std::runtime_error(name + " nonfinite output");
                peak = std::max(peak, std::abs(d));
                diff += d * d;
                sum += double(x[j]) * x[j];
            }
        }
        double rel = std::sqrt(diff / std::max(sum, 1.e-30));
        std::cerr << name << " out" << k << ' ' << a.w << 'x' << a.h << 'x' << a.c
                  << " max_abs=" << peak << " relative_L2=" << rel << '\n';
        e.max_abs = std::max(e.max_abs, peak);
        e.rel_l2 = std::max(e.rel_l2, rel);
    }
    check(e.rel_l2 < 1.e-3, name + " relative L2 check failed");
    return e;
}

#include "decode.h"

static void save_tensor(const Mat& tensor, const fs::path& file)
{
    std::ofstream raw(file, std::ios::binary);
    for (int c = 0; c < tensor.c; ++c)
        raw.write((const char*)tensor.data + c * tensor.cstep * sizeof(float),
                  size_t(tensor.w) * tensor.h * tensor.d * sizeof(float));
    check(bool(raw), "Failed to write " + file.string());
}

static double measure(Runner& runner, const Image& image, const Outputs& ref, int repeats, Error& err)
{
    using Clock = std::chrono::steady_clock;
    Outputs out;
    vector<double> ms(repeats);
    for (int i = 0; i < repeats; ++i)
    {
        out.clear();
        const auto start = Clock::now();
        out = runner.run(image.input);
        ms[i] = std::chrono::duration<double, std::milli>(Clock::now() - start).count();
    }
    err = compare(ref, out, runner.backend + " final");
    std::cerr << runner.backend << " ms";
    for (double value : ms) std::cerr << ' ' << std::fixed << std::setprecision(6) << value;
    std::cerr << std::defaultfloat << '\n';
    return std::accumulate(ms.begin(), ms.end(), 0.) / repeats;
}

static void process(const string& name, const string& path, const string& mode, int repeats, const fs::path& dir)
{
    Model m(name);
    Image im(m, path);
    fs::create_directories(dir);
    if (mode != "bench")
    {
        int index = -1;
        if (mode == "vulkan") index = match_vulkan(cuda_device().uuid.bytes);
        Runner runner(m, mode == "dump" ? "cuda" : mode, index);
        Outputs actual = runner.run(im.input);
        if (mode == "dump")
        {
            save_tensor(im.input, dir / "input.f32");
            for (size_t i = 0; i < actual.size(); ++i)
                save_tensor(actual[i], dir / ("out" + std::to_string(i) + ".f32"));
        }
        decode(m, im, actual, dir / name);
        return;
    }
    const auto gpu = cuda_device();
    int vk_id = match_vulkan(gpu.uuid.bytes);
    std::cerr << gpu.name << " Vulkan=" << vk_id << " matched UUID=";
    for (unsigned char x : gpu.uuid.bytes) std::cerr << std::hex << std::setw(2) << std::setfill('0') << int(x);
    std::cerr << std::dec << '\n';
    Runner cpu(m, "cpu");
    Outputs ref = cpu.run(im.input);
    Runner cuda(m, "cuda");
    Outputs actual = cuda.run(im.input);
    Error ec = compare(ref, actual, "cuda warmup");
    Runner vk(m, "vulkan", vk_id);
    Error ev = compare(ref, vk.run(im.input), "vulkan warmup");
    Error unused;
    const double c = measure(cpu, im, ref, repeats, unused);
    const double v = measure(vk, im, ref, repeats, ev);
    const double g = measure(cuda, im, ref, repeats, ec);
    decode(m, im, actual, dir / name);
    std::cout << name << ',' << m.task << ',' << m.size << ',' << repeats << ',' << std::fixed << std::setprecision(6)
              << c << ',' << v << ',' << g << ',' << 1000 / g << ',' << v / g << ',' << c / g
              << std::scientific << ',' << ec.max_abs << ',' << ec.rel_l2 << ',' << ev.max_abs << ',' << ev.rel_l2 << '\n';
}

int main(int argc, char** argv)
{
    try
    {
        const string name = argc > 1 ? argv[1] : "yolo26n";
        const string path = argc > 2 ? argv[2] : "weights/bus.jpg";
        const string mode = argc > 3 ? argv[3] : "cuda";
        const int repeats = argc > 4 ? std::stoi(argv[4]) : 20;
        check((mode == "dump" || mode == "bench" || mode == "cpu" || mode == "cuda" || mode == "vulkan") && repeats > 0,
              "Usage: CUDA_YOLOV26 model image [cuda|cpu|vulkan|bench|dump] [iterations] [output_dir]");
        process(name, path, mode, repeats, argc > 5 ? argv[5] : "runs");
        return 0;
    }
    catch (const std::exception& e)
    {
        std::cerr << "ERROR " << e.what() << '\n';
        return 1;
    }
}
