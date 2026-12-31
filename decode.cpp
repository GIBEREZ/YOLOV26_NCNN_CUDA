// Copyright 2026 GIBEREZ
// SPDX-License-Identifier: BSD-3-Clause

#include "yolo26.h"

#include <algorithm>
#include <cmath>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <numeric>
#include <stdexcept>

#define STB_IMAGE_WRITE_STATIC
#define STB_IMAGE_WRITE_IMPLEMENTATION
#include <stb_image_write.h>

namespace yolo26 {

namespace fs = std::filesystem;
using std::string;
using std::vector;
using ncnn::Mat;

static void check(bool ok, const string& reason)
{
    if (!ok) throw std::runtime_error(reason);
}

struct Box
{
    int index, label;
    float score, x, y, w, h, angle;
};

static float iou(const Box& a, const Box& b)
{
    auto span = [](float x, float w, float y, float h) {
        return std::max(0.f, std::min(x + w / 2, y + h / 2) - std::max(x - w / 2, y - h / 2));
    };
    float overlap = span(a.x, a.w, b.x, b.w) * span(a.y, a.h, b.y, b.h);
    return overlap / (a.w * a.h + b.w * b.h - overlap);
}

// Gaussian approximation used by probabilistic IoU for rotated boxes.
static double probabilistic_iou(const Box& a, const Box& b)
{
    struct Cov { double xx, yy, xy; };
    auto covariance = [](const Box& box) {
        double c = std::cos(box.angle), s = std::sin(box.angle);
        double w = box.w * box.w / 12., h = box.h * box.h / 12.;
        return Cov{w*c*c + h*s*s, w*s*s + h*c*c, (w-h)*s*c};
    };
    constexpr double eps = 1.e-7;
    Cov p = covariance(a), q = covariance(b);
    double xx = p.xx + q.xx, yy = p.yy + q.yy, xy = p.xy + q.xy;
    double dx = a.x - b.x, dy = a.y - b.y, det = xx*yy - xy*xy;
    double norm = std::sqrt(std::max(0., p.xx*p.yy - p.xy*p.xy) * std::max(0., q.xx*q.yy - q.xy*q.xy));
    double d = .25 * (xx*dy*dy + yy*dx*dx - 2*xy*dx*dy) / (det + eps)
               + .5 * std::log(det / (4 * norm + eps) + eps);
    return 1. - std::sqrt(1. - std::exp(-std::clamp(d, eps, 80.)) + eps);
}

static vector<Box> detections(const Model& m, const Mat& pred)
{
    bool rotated = m.task == "obb";
    int extras = rotated ? 1 : m.task == "pose" ? 51 : m.task == "segment" ? 32 : 0;
    check(pred.dims == 2 && pred.h == 4 + m.classes + extras, "Invalid head shape");
    vector<Box> candidates;
    for (int i = 0; i < pred.w; ++i)
    {
        int label = -1;
        float score = .25f;
        for (int c = 0; c < m.classes; ++c)
        {
            float s = pred.row(4 + c)[i];
            if (s > score) { label = c; score = s; }
        }
        if (label < 0 || pred.row(2)[i] <= 0 || pred.row(3)[i] <= 0) continue;
        candidates.push_back({i, label, score, pred.row(0)[i], pred.row(1)[i], pred.row(2)[i],
                              pred.row(3)[i], rotated ? pred.row(pred.h - 1)[i] : 0.f});
    }
    std::stable_sort(candidates.begin(), candidates.end(), [](const Box& a, const Box& b) { return a.score > b.score; });
    vector<Box> keep;
    for (size_t i = 0; i < candidates.size() && keep.size() < 300; ++i)
    {
        const Box& box = candidates[i];
        bool skip = false;
        // Fast NMS on rotated boxes compares against every higher-scoring candidate.
        const auto& prior = rotated ? candidates : keep;
        for (size_t j = 0; j < (rotated ? i : keep.size()); ++j)
        {
            const Box& other = prior[j];
            if (other.label == box.label && (rotated ? probabilistic_iou(box, other) >= .7 : iou(box, other) > .7f))
            {
                skip = true;
                break;
            }
        }
        if (!skip) keep.push_back(box);
    }
    return keep;
}

static float sample(const float* p, int w, int h, float x, float y)
{
    x = std::clamp(x, 0.f, float(w - 1));
    y = std::clamp(y, 0.f, float(h - 1));
    int x0 = int(x), x1 = std::min(x0 + 1, w - 1);
    int y0 = int(y), y1 = std::min(y0 + 1, h - 1);
    float fx = x - x0, fy = y - y0;
    return (p[y0*w+x0] * (1-fx) + p[y0*w+x1] * fx) * (1-fy)
         + (p[y1*w+x0] * (1-fx) + p[y1*w+x1] * fx) * fy;
}

static void save_map(const string& file, const Image& im, const vector<unsigned char>& map)
{
    check(stbi_write_png(file.c_str(), im.width, im.height, 1, map.data(), im.width) != 0, "Cannot write " + file);
}

static void instance_mask(const Mat& pred, const Mat& proto, const Box& box, const Model& m,
                          const Image& im, const string& file)
{
    check(proto.dims == 3 && proto.c == 32, "Invalid mask prototypes");
    vector<float> logits(proto.w * proto.h, 0);
    for (int k = 0; k < proto.c; ++k)
    {
        const float* p = proto.channel(k);
        float weight = pred.row(4 + m.classes + k)[box.index];
        for (size_t j = 0; j < logits.size(); ++j) logits[j] += p[j] * weight;
    }
    vector<unsigned char> mask(size_t(im.width) * im.height);
    for (int y = 0; y < im.height; ++y)
    {
        float py = (y + .5f) * im.rh / im.height + im.top;
        if (std::abs(py - box.y) > box.h / 2) continue;
        for (int x = 0; x < im.width; ++x)
        {
            float px = (x + .5f) * im.rw / im.width + im.left;
            if (std::abs(px - box.x) > box.w / 2) continue;
            float value = sample(logits.data(), proto.w, proto.h, px * proto.w / m.size - .5f, py * proto.h / m.size - .5f);
            if (value > 0) mask[y * im.width + x] = 255;
        }
    }
    save_map(file, im, mask);
}

static void dense_map(const Model& m, const Image& im, const Mat& pred, const string& prefix, std::ostream& info)
{
    check(pred.w == m.size && pred.h == m.size && pred.c == m.classes, "Invalid dense output shape");
    const size_t pixels = size_t(im.width) * im.height;
    info << "width\theight\n" << im.width << '\t' << im.height << '\n';
    vector<unsigned char> image(pixels);
    vector<float> values(pixels);
    if (m.task == "depth")
    {
        for (int y = 0; y < im.height; ++y)
            for (int x = 0; x < im.width; ++x)
                values[y * im.width + x] = sample(pred, pred.w, pred.h,
                    x * float(pred.w - 1) / std::max(1, im.width - 1), y * float(pred.h - 1) / std::max(1, im.height - 1));
        auto bounds = std::minmax_element(values.begin(), values.end());
        float lo = *bounds.first, hi = *bounds.second;
        info << "min\tmax\n" << lo << '\t' << hi << '\n';
        std::ofstream f(prefix + ".f32", std::ios::binary);
        f.write((const char*)values.data(), pixels * sizeof(float));
        check(bool(f), "Cannot save raw depth map");
        for (size_t i = 0; i < pixels; ++i)
            image[i] = static_cast<unsigned char>(255 * (values[i] - lo) / std::max(hi - lo, 1.e-12f));
    }
    else
    {
        // Resize each channel of logits before taking the class maximum.
        for (int k = 0; k < pred.c; ++k)
        {
            const float* p = (const float*)pred.channel(k) + im.top * pred.w + im.left;
            for (int y = 0; y < im.height; ++y)
            {
                float fy = std::clamp((y + .5f) * im.rh / im.height - .5f, 0.f, float(im.rh - 1));
                for (int x = 0; x < im.width; ++x)
                {
                    float fx = std::clamp((x + .5f) * im.rw / im.width - .5f, 0.f, float(im.rw - 1));
                    float v = sample(p, pred.w, im.rh, fx, fy);
                    int i = y * im.width + x;
                    if (!k || v > values[i]) { values[i] = v; image[i] = static_cast<unsigned char>(k); }
                }
            }
        }
        vector<int> counts(pred.c);
        for (auto k : image) ++counts[k];
        info << "class_id\tlabel\tpixels\n";
        for (int k = 0; k < pred.c; ++k)
            if (counts[k]) info << k << '\t' << m.labels[k] << '\t' << counts[k] << '\n';
    }
    save_map(prefix + ".png", im, image);
}

void decode(const Model& m, const Image& im, const Outputs& out, const fs::path& path)
{
    if (path.has_parent_path()) fs::create_directories(path.parent_path());
    const string prefix = path.string();
    check(out.size() == (m.task == "segment" ? 2u : 1u), "Output count mismatch");
    const Mat& pred = out.front();
    std::ofstream info(prefix + ".tsv");
    info.exceptions(std::ios::badbit | std::ios::failbit);
    info << std::setprecision(8);
    std::cerr << "Predictions: " << prefix << ".tsv\n";
    if (m.task == "classify")
    {
        check(pred.w == m.classes && pred.dims == 1, "Invalid classification shape");
        vector<int> order(m.classes);
        std::iota(order.begin(), order.end(), 0);
        const int top = std::min(m.classes, 5);
        std::partial_sort(order.begin(), order.begin() + top, order.end(), [&](int a, int b) { return pred[a] > pred[b]; });
        info << "class_id\tlabel\tprobability\n";
        for (int i = 0; i < top; ++i)
        {
            int id = order[i];
            info << id << '\t' << m.labels[id] << '\t' << pred[id] << '\n';
        }
        return;
    }
    if (m.task == "semantic" || m.task == "depth")
    {
        dense_map(m, im, pred, prefix, info);
        return;
    }
    auto boxes = detections(m, pred);
    info << "class_id\tlabel\tscore";
    if (m.task == "obb") info << "\tcx\tcy\twidth\theight\tradians";
    else info << "\tx1\ty1\tx2\ty2";
    if (m.task == "pose")
        for (int j = 0; j < 17; ++j) info << "\tk" << j << "_x\tk" << j << "_y\tk" << j << "_score";
    if (m.task == "segment") info << "\tmask";
    info << '\n';
    auto px = [&](float x) { return std::clamp((x - im.left) / im.gain, 0.f, float(im.width)); };
    auto py = [&](float y) { return std::clamp((y - im.top) / im.gain, 0.f, float(im.height)); };
    for (const Box& b : boxes)
    {
        info << b.label << '\t' << m.labels[b.label] << '\t' << b.score << '\t';
        if (m.task == "obb")
            info << (b.x - im.left) / im.gain << '\t' << (b.y - im.top) / im.gain << '\t'
                 << b.w / im.gain << '\t' << b.h / im.gain << '\t' << b.angle;
        else
            info << px(b.x - b.w / 2) << '\t' << py(b.y - b.h / 2) << '\t'
                 << px(b.x + b.w / 2) << '\t' << py(b.y + b.h / 2);
        if (m.task == "pose")
        {
            for (int k = 4 + m.classes; k < pred.h; k += 3)
                info << '\t' << px(pred.row(k)[b.index]) << '\t' << py(pred.row(k+1)[b.index]) << '\t' << pred.row(k+2)[b.index];
        }
        if (m.task == "segment")
        {
            string mask = prefix + "_" + std::to_string(b.index) + ".png";
            instance_mask(pred, out.at(1), b, m, im, mask);
            info << '\t' << fs::path(mask).filename().string();
        }
        info << '\n';
    }
}

} // namespace yolo26
