// Copyright 2026 GIBEREZ
// SPDX-License-Identifier: BSD-3-Clause

#ifndef YOLO26_H
#define YOLO26_H

#include <net.h>
#include <filesystem>
#include <shared_mutex>
#include <string>
#include <vector>

namespace yolo26 {

using Outputs = std::vector<ncnn::Mat>;

struct Model
{
    explicit Model(const std::filesystem::path& directory);

    std::filesystem::path dir;
    std::string task;
    int size, classes;
    std::vector<std::string> labels;
};

struct Image
{
    Image(const Model& model, const std::string& path);

    ncnn::Mat input;
    int width, height, left = 0, top = 0, rw, rh;
    float gain;
};

// Auto prefers CUDA and retries on CPU. Explicit backends are strict.
enum class Backend { CPU, CUDA, Auto };

class Runner
{
public:
    explicit Runner(const std::filesystem::path& directory, Backend backend = Backend::Auto, int device = -1);
    explicit Runner(const Model& model, Backend backend = Backend::Auto, int device = -1);

    // The prefix selects the output path without the .tsv or .png extension.
    void predict(const std::filesystem::path& image, const std::filesystem::path& prefix) const;
    Outputs run(const ncnn::Mat& input) const;

protected:
    Runner(const Model& model, const ncnn::Option& opt, bool automatic = false);
    mutable ncnn::Net net;

private:
    void load(const ncnn::Option& opt) const;
    void fallback(const char* reason) const;
    Outputs forward(const ncnn::Mat& input) const;

    Model model;
    bool automatic;
    mutable std::vector<int> output_indexes;
    mutable std::shared_mutex mutex;
};

void decode(const Model& model, const Image& image, const Outputs& outputs, const std::filesystem::path& prefix);

} // namespace yolo26

#endif
