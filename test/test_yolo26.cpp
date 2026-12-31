// Copyright 2026 GIBEREZ
// SPDX-License-Identifier: BSD-3-Clause

#include "yolo26.h"
#include <gpu.h>

#include <algorithm>
#include <charconv>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <numeric>
#include <stdexcept>

namespace {

namespace fs = std::filesystem;
using std::string;
using std::vector;
using ncnn::Mat;
using namespace yolo26;

static void check(bool ok, const string& reason)
{
    if (!ok) throw std::runtime_error(reason);
}

static void save_tensor(const Mat& tensor, const fs::path& file)
{
    std::ofstream raw(file, std::ios::binary);
    for (int c = 0; c < tensor.c; ++c)
        raw.write((const char*)tensor.data + c * tensor.cstep * sizeof(float),
                  size_t(tensor.w) * tensor.h * tensor.d * sizeof(float));
    check(bool(raw), "Failed to write " + file.string());
}

#if NCNN_VULKAN
static ncnn::Option vulkan_options(int device)
{
    check(ncnn::create_gpu_instance() == 0, "Vulkan initialization failed");
    if (device == -1) device = ncnn::get_default_gpu_index();
    check(device >= 0 && device < ncnn::get_gpu_count(), "Vulkan device unavailable");
    ncnn::Option opt;
    opt.use_vulkan_compute = true;
    opt.vulkan_device_index = device;
    return opt;
}

class VulkanRunner : public Runner
{
public:
    explicit VulkanRunner(const Model& model, int device = -1) : Runner(model, vulkan_options(device))
    {
        check(net.opt.use_vulkan_compute && net.vulkan_device() &&
              net.vulkan_device()->info.device_index() == (device == -1 ? ncnn::get_default_gpu_index() : device),
              "Failed to bind Vulkan device");
        for (const auto* layer : net.layers())
        {
            if (layer->type != "Input" && !layer->support_vulkan)
                throw std::runtime_error("Unsupported Vulkan layer " + layer->type + " " + layer->name);
        }
    }
};

#if NCNN_CUDA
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

struct Measurement
{
    double ms;
    Error error;
};

static Measurement measure(const Runner& runner, const string& backend, const Mat& input, const Outputs& ref,
                           int repeats, Outputs& out)
{
    using Clock = std::chrono::steady_clock;
    vector<double> ms(repeats);
    for (double& value : ms)
    {
        out.clear();
        const auto start = Clock::now();
        out = runner.run(input);
        value = std::chrono::duration<double, std::milli>(Clock::now() - start).count();
    }
    const Error error = compare(ref, out, backend + " final");
    std::cerr << backend << " ms";
    for (double value : ms) std::cerr << ' ' << std::fixed << std::setprecision(6) << value;
    std::cerr << std::defaultfloat << '\n';
    return {std::accumulate(ms.begin(), ms.end(), 0.) / repeats, error};
}

static void benchmark(const Model& m, const Image& im, const string& name, int repeats, const fs::path& dir)
{
    const int device = ncnn::get_default_gpu_index_cuda();
    check(device >= 0, "No CUDA device");
    cudaDeviceProp gpu{};
    const auto rc = cudaGetDeviceProperties(&gpu, device);
    if (rc != cudaSuccess) throw std::runtime_error(cudaGetErrorString(rc));
    const int vk_id = match_vulkan(gpu.uuid.bytes);
    std::cerr << gpu.name << " CUDA=" << device << " Vulkan=" << vk_id << " matched UUID=";
    for (unsigned char x : gpu.uuid.bytes) std::cerr << std::hex << std::setw(2) << std::setfill('0') << int(x);
    std::cerr << std::dec << '\n';

    Runner cpu(m, Backend::CPU);
    Runner cuda(m, Backend::CUDA, device);
    VulkanRunner vk(m, vk_id);
    const Outputs ref = cpu.run(im.input);
    // Release warmup tensors before timing to allow pinned buffer reuse.
    compare(ref, cuda.run(im.input), "cuda warmup");
    compare(ref, vk.run(im.input), "vulkan warmup");

    Outputs out;
    const auto c = measure(cpu, "cpu", im.input, ref, repeats, out);
    const auto v = measure(vk, "vulkan", im.input, ref, repeats, out);
    const auto g = measure(cuda, "cuda", im.input, ref, repeats, out);
    decode(m, im, out, dir / name);
    std::cout << name << ',' << m.task << ',' << m.size << ',' << repeats << ',' << std::fixed << std::setprecision(6)
              << c.ms << ',' << v.ms << ',' << g.ms << ',' << 1000 / g.ms << ',' << v.ms / g.ms << ',' << c.ms / g.ms
              << std::scientific << ',' << g.error.max_abs << ',' << g.error.rel_l2
              << ',' << v.error.max_abs << ',' << v.error.rel_l2 << '\n';
}
#endif // NCNN_CUDA
#endif // NCNN_VULKAN

static constexpr const char* usage = "Usage: test_yolo26 [model] [image] [cuda|cpu|vulkan|bench|dump] [iterations] [output_dir]";

static void process(int argc, char** argv)
{
    const char* root = std::getenv("YOLO26_WEIGHTS");
    const fs::path weights = root && *root ? root : "weights";
    const string name = argc > 1 ? argv[1] : "yolo26n";
    const string path = argc > 2 ? argv[2] : (weights / "bus.jpg").string();
    const string mode = argc > 3 ? argv[3] : "cuda";
    const fs::path dir = argc > 5 ? argv[5] : "runs/test";
    int repeats = 20;
    if (argc > 4)
    {
        const char* end = argv[4] + std::strlen(argv[4]);
        const auto parsed = std::from_chars(argv[4], end, repeats);
        check(parsed.ec == std::errc() && parsed.ptr == end && repeats > 0, usage);
    }
    check(argc <= 6 && (mode == "dump" || mode == "bench" || mode == "cpu" || mode == "cuda" || mode == "vulkan"), usage);

    Model model(weights / (name + "_ncnn_model"));
    Image image(model, path);
    fs::create_directories(dir);
    if (mode == "bench")
    {
#if NCNN_VULKAN
#if NCNN_CUDA
        benchmark(model, image, name, repeats, dir);
        return;
#endif
#endif
        throw std::runtime_error("bench requires NCNN_CUDA=ON and NCNN_VULKAN=ON");
    }

    if (mode == "vulkan")
    {
#if NCNN_VULKAN
        VulkanRunner vk(model);
        decode(model, image, vk.run(image.input), dir / name);
        return;
#else
        throw std::runtime_error("Vulkan is disabled in ncnn");
#endif
    }
    const Backend backend = mode == "cpu" ? Backend::CPU : Backend::CUDA;
    Runner runner(model, backend);
    const Outputs out = runner.run(image.input);
    if (mode == "dump")
    {
        save_tensor(image.input, dir / "input.f32");
        for (size_t i = 0; i < out.size(); ++i)
            save_tensor(out[i], dir / ("out" + std::to_string(i) + ".f32"));
    }
    decode(model, image, out, dir / name);
}

} // namespace

int main(int argc, char** argv)
{
    try
    {
        if (argc == 2 && string(argv[1]) == "--help")
            std::cout << usage << '\n';
        else
            process(argc, argv);
        return 0;
    }
    catch (const std::exception& e)
    {
        std::cerr << "ERROR " << e.what() << '\n';
        return 1;
    }
}
