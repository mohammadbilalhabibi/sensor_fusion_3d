// The detector without Python: read a frame, paint the points with the camera scores, sort them into
// grid cells, and turn the answers of the network into a list of objects. Only the network itself
// runs in ONNX Runtime, see main.cpp. Every step does the same as its Python counterpart:
// camera.py (paint), dataset.py (make_inputs), targets.py (decode), geometry.py (overlap).
#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <fstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace fusion {

constexpr int kRows = 256, kColumns = 256;     // input cells of 0.2 m
constexpr int kOut = 128;                      // output cells of 0.4 m, in both directions
constexpr int kLidar = 7, kCamera = 5, kInputs = kLidar + kCamera;
constexpr int kClasses = 3, kBoxValues = 11;
constexpr float kLeft = -25.6F, kCell = 0.2F;  // y starts at -25.6 m, x at 0
constexpr double kPi = 3.14159265358979323846;

struct Point {
    float x, y, z, reflectivity;
};

struct Frame {
    std::int32_t image_width = 0, image_height = 0;
    std::int32_t kinds = 0, rows = 0, columns = 0;  // of the score map
    std::array<float, 12> to_camera{}, to_image{};  // 3 x 4 matrices, row by row
    std::vector<Point> points;
    std::vector<float> scores;  // kinds x rows x columns
};

struct Box {
    double x, y, z, length, width, height, yaw, score;
    int kind;
};

struct Inputs {
    std::vector<float> points;        // n x kInputs
    std::vector<std::int64_t> group;  // number of the occupied cell of every point
    std::vector<std::int64_t> place;  // position of every occupied cell in the grid
};

inline Frame read_frame(const std::string& path) {
    std::ifstream file(path, std::ios::binary);
    if (!file) throw std::runtime_error("cannot open " + path);
    std::array<std::int32_t, 6> head{};
    file.read(reinterpret_cast<char*>(head.data()), sizeof head);
    Frame f;
    f.kinds = head[1], f.rows = head[2], f.columns = head[3], f.image_width = head[4], f.image_height = head[5];
    if (!file || head[0] < 1 || head[0] > 1'000'000 || f.kinds != kCamera || f.rows < 2 || f.columns < 2 ||
        static_cast<std::int64_t>(f.rows) * f.columns > 10'000'000) {
        throw std::runtime_error(path + " is not a frame file");
    }
    f.points.resize(static_cast<std::size_t>(head[0]));
    f.scores.resize(static_cast<std::size_t>(f.kinds) * f.rows * f.columns);
    file.read(reinterpret_cast<char*>(f.to_camera.data()), sizeof f.to_camera);
    file.read(reinterpret_cast<char*>(f.to_image.data()), sizeof f.to_image);
    file.read(reinterpret_cast<char*>(f.points.data()), static_cast<std::streamsize>(f.points.size() * sizeof(Point)));
    file.read(reinterpret_cast<char*>(f.scores.data()), static_cast<std::streamsize>(f.scores.size() * sizeof(float)));
    if (!file) throw std::runtime_error(path + " is too short");
    return f;
}

inline std::array<double, 3> multiply(const std::array<float, 12>& m, const std::array<double, 3>& p) {
    std::array<double, 3> out{};
    for (int i = 0; i < 3; ++i) out[i] = m[4 * i] * p[0] + m[4 * i + 1] * p[1] + m[4 * i + 2] * p[2] + m[4 * i + 3];
    return out;
}

// The camera scores of every point (n x kCamera), interpolated between the four nearest cells of the score
// map. yaw: the camera is turned by this many degrees, but the calibration does not know it.
inline std::vector<float> paint(const Frame& f, double yaw_degrees = 0.0) {
    std::vector<float> out(f.points.size() * kCamera, 0.0F);
    const double c = std::cos(yaw_degrees * kPi / 180), s = std::sin(yaw_degrees * kPi / 180);
    for (std::size_t i = 0; i < f.points.size(); ++i) {
        const auto p = multiply(f.to_camera, {f.points[i].x, f.points[i].y, f.points[i].z});
        const std::array<double, 3> turned{c * p[0] + s * p[2], p[1], -s * p[0] + c * p[2]};
        if (turned[2] <= 0.1) continue;
        const auto q = multiply(f.to_image, turned);
        const double u = q[0] / q[2], v = q[1] / q[2];
        if (u < 0 || v < 0 || u > f.image_width - 1 || v > f.image_height - 1) continue;
        const double x = std::clamp((u + 0.5) / f.image_width * f.columns - 0.5, 0.0, f.columns - 1.0);
        const double y = std::clamp((v + 0.5) / f.image_height * f.rows - 0.5, 0.0, f.rows - 1.0);
        const int x0 = std::min(static_cast<int>(x), f.columns - 2), y0 = std::min(static_cast<int>(y), f.rows - 2);
        const auto fx = static_cast<float>(x - x0), fy = static_cast<float>(y - y0);
        for (int k = 0; k < kCamera; ++k) {
            const float* cell = f.scores.data() + (static_cast<std::size_t>(k) * f.rows + y0) * f.columns + x0;
            const float upper = cell[0] * (1 - fx) + cell[1] * fx;
            const float lower = cell[f.columns] * (1 - fx) + cell[f.columns + 1] * fx;
            out[i * kCamera + k] = upper * (1 - fy) + lower * fy;
        }
    }
    return out;
}

inline Inputs make_inputs(const Frame& f, const std::vector<float>& painted) {
    Inputs in;
    in.points.resize(f.points.size() * kInputs);
    std::vector<std::int64_t> cell(f.points.size()), number(static_cast<std::size_t>(kRows) * kColumns, -1);
    for (std::size_t i = 0; i < f.points.size(); ++i) {
        const Point& p = f.points[i];
        const float row = p.x / kCell, column = (p.y - kLeft) / kCell;
        const int r = std::min(static_cast<int>(row), kRows - 1), c = std::min(static_cast<int>(column), kColumns - 1);
        if (r < 0 || c < 0) throw std::runtime_error("a point lies outside the grid");
        float* v = in.points.data() + i * kInputs;
        v[0] = static_cast<float>(2 * (static_cast<double>(row) - r) - 1);
        v[1] = static_cast<float>(2 * (static_cast<double>(column) - c) - 1);
        v[2] = p.z + 1, v[3] = p.reflectivity;
        v[4] = p.x / 25 - 1, v[5] = p.y / 25;
        v[6] = std::hypot(p.x, p.y) / 25 - 1;
        std::copy_n(painted.data() + i * kCamera, kCamera, v + kLidar);
        cell[i] = static_cast<std::int64_t>(r) * kColumns + c;
        number[static_cast<std::size_t>(cell[i])] = 0;
    }
    for (std::size_t k = 0; k < number.size(); ++k) {
        if (number[k] < 0) continue;
        number[k] = static_cast<std::int64_t>(in.place.size());
        in.place.push_back(static_cast<std::int64_t>(k));
    }
    in.group.resize(cell.size());
    for (std::size_t i = 0; i < cell.size(); ++i) in.group[i] = number[static_cast<std::size_t>(cell[i])];
    return in;
}

using Corner = std::array<double, 2>;

inline std::vector<Corner> corners(const Box& b) {
    const double c = std::cos(b.yaw), s = std::sin(b.yaw);
    std::vector<Corner> out;
    for (const auto& [u, v] : {Corner{1, 1}, Corner{-1, 1}, Corner{-1, -1}, Corner{1, -1}}) {
        const double x = u * b.length / 2, y = v * b.width / 2;
        out.push_back({b.x + c * x - s * y, b.y + s * x + c * y});
    }
    return out;
}

// Overlap (IoU) of two boxes seen from above: rectangle a is cut off at the four sides of rectangle b.
inline double overlap(const Box& a, const Box& b) {
    std::vector<Corner> shape = corners(a);
    const std::vector<Corner> other = corners(b);
    for (std::size_t i = 0; i < 4 && !shape.empty(); ++i) {
        const Corner &p = other[i], &q = other[(i + 1) % 4];
        const auto side = [&](const Corner& c) { return (q[0] - p[0]) * (c[1] - p[1]) - (q[1] - p[1]) * (c[0] - p[0]); };
        std::vector<Corner> kept;
        for (std::size_t j = 0; j < shape.size(); ++j) {
            const Corner &from = shape[j], &to = shape[(j + 1) % shape.size()];
            const double d = side(from), e = side(to);
            if (d >= 0) kept.push_back(from);
            if ((d >= 0) != (e >= 0)) {
                const double t = d / (d - e);
                kept.push_back({from[0] + t * (to[0] - from[0]), from[1] + t * (to[1] - from[1])});
            }
        }
        shape = kept;
    }
    double area = 0;
    for (std::size_t j = 0; j < shape.size(); ++j) {
        const Corner &p = shape[j], &q = shape[(j + 1) % shape.size()];
        area += (p[0] * q[1] - q[0] * p[1]) / 2;
    }
    return area / std::max(a.length * a.width + b.length * b.width - area, 1e-12);
}

struct Decoding {  // the same values as in targets.py
    double lowest = 0.15, fit_power = 0.5, overlap = 0.1;
    std::size_t most = 60;
};

// heat: kClasses x kOut x kOut, values: kBoxValues x kOut x kOut, both straight from the network.
inline std::vector<Box> decode(const float* heat, const float* values, const Decoding& how = {}) {
    const auto sigmoid = [](double v) { return 1 / (1 + std::exp(-v)); };
    struct Peak {
        double value;
        int kind, row, column;
    };
    std::vector<Peak> peaks;
    for (int k = 0; k < kClasses; ++k) {
        const float* map = heat + k * kOut * kOut;
        for (int r = 0; r < kOut; ++r) {
            for (int c = 0; c < kOut; ++c) {
                const float here = map[r * kOut + c];
                const double value = sigmoid(here);
                if (value <= how.lowest) continue;
                bool highest = true;
                for (int i = std::max(r - 1, 0); i <= std::min(r + 1, kOut - 1); ++i)
                    for (int j = std::max(c - 1, 0); j <= std::min(c + 1, kOut - 1); ++j)
                        highest = highest && map[i * kOut + j] <= here;
                if (highest) peaks.push_back({value, k, r, c});
            }
        }
    }
    std::stable_sort(peaks.begin(), peaks.end(), [](const Peak& a, const Peak& b) { return a.value > b.value; });
    if (peaks.size() > 4 * how.most) peaks.resize(4 * how.most);

    std::vector<Box> found;
    for (const Peak& p : peaks) {
        const auto v = [&](int k) { return static_cast<double>(values[(k * kOut + p.row) * kOut + p.column]); };
        const auto size = [&](int k) { return std::exp(std::clamp(v(k), -3.0, 3.0)); };
        double yaw = std::atan2(v(6), v(7)) / 2;  // the axis of the box; the last two values say which end is the front
        if (std::sin(yaw) * v(8) + std::cos(yaw) * v(9) < 0) yaw += yaw > 0 ? -kPi : kPi;
        const double score = std::pow(p.value, 1 - how.fit_power) * std::pow(sigmoid(v(10)), how.fit_power);
        found.push_back({(p.row + 0.5 + v(0)) * 2 * 0.2, (p.column + 0.5 + v(1)) * 2 * 0.2 - 25.6, v(2), size(3), size(4),
                         size(5), yaw, score, p.kind});
    }
    std::stable_sort(found.begin(), found.end(), [](const Box& a, const Box& b) { return a.score > b.score; });
    std::vector<Box> kept;
    for (const Box& b : found) {
        const bool twice = std::any_of(kept.begin(), kept.end(), [&](const Box& k) {
            return k.kind == b.kind && std::hypot(k.x - b.x, k.y - b.y) < (k.length + k.width + b.length + b.width) / 2 &&
                   overlap(k, b) > how.overlap;
        });
        if (!twice) kept.push_back(b);
    }
    if (kept.size() > how.most) kept.resize(how.most);
    return kept;
}

}  // namespace fusion
