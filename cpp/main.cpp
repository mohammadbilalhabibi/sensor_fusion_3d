// Finds the objects in one stored frame with ONNX Runtime.
//
//     detect <onnxruntime library> <network.onnx> <file.frame> [--yaw degrees] [--repeat times]
//
// Prints one object per line: class, centre x y z, length, width, height, yaw, score (metres and radians in
// the LiDAR frame). The library is loaded at run time, so the one of the Python package can be used.
#define ORT_API_MANUAL_INIT
#include <onnxruntime_cxx_api.h>

#ifdef _WIN32
#define NOMINMAX
#include <windows.h>
#else
#include <dlfcn.h>
#endif

#include <chrono>
#include <cstdio>
#include <filesystem>
#include <string>

#include "detector.hpp"

namespace {

using GetApiBase = const OrtApiBase*(ORT_API_CALL*)();

GetApiBase load_runtime(const std::filesystem::path& library) {
#ifdef _WIN32
    HMODULE handle = LoadLibraryExW(std::filesystem::absolute(library).wstring().c_str(), nullptr, LOAD_WITH_ALTERED_SEARCH_PATH);
    void* found = handle ? reinterpret_cast<void*>(GetProcAddress(handle, "OrtGetApiBase")) : nullptr;
#else
    void* handle = dlopen(library.c_str(), RTLD_NOW);
    void* found = handle ? dlsym(handle, "OrtGetApiBase") : nullptr;
#endif
    if (!found) throw std::runtime_error("cannot load " + library.string());
    return reinterpret_cast<GetApiBase>(found);
}

template <typename T>
Ort::Value tensor(const Ort::MemoryInfo& memory, std::vector<T>& data, std::vector<std::int64_t> shape) {
    return Ort::Value::CreateTensor<T>(memory, data.data(), data.size(), shape.data(), shape.size());
}

int run(int count, char** arguments) {
    if (count < 4) {
        std::fprintf(stderr, "usage: detect <onnxruntime library> <network.onnx> <file.frame> [--yaw degrees] [--repeat times]\n");
        return 2;
    }
    double yaw = 0;
    int repeat = 1;
    for (int i = 4; i < count; i += 2) {
        const std::string option = arguments[i];
        if (i + 1 == count || (option != "--yaw" && option != "--repeat")) {
            throw std::runtime_error("unknown option or missing value: " + option);
        }
        if (option == "--yaw") yaw = std::stod(arguments[i + 1]);
        if (option == "--repeat") repeat = std::max(1, std::stoi(arguments[i + 1]));
    }
    const OrtApi* api = load_runtime(arguments[1])()->GetApi(ORT_API_VERSION);
    if (!api) throw std::runtime_error("this version of ONNX Runtime is older than the header files");
    Ort::InitApi(api);
    Ort::Env environment(ORT_LOGGING_LEVEL_ERROR, "detect");
    Ort::Session session(environment, std::filesystem::path(arguments[2]).c_str(), Ort::SessionOptions{});
    const auto memory = Ort::MemoryInfo::CreateCpu(OrtArenaAllocator, OrtMemTypeDefault);
    const fusion::Frame frame = fusion::read_frame(arguments[3]);

    std::vector<fusion::Box> boxes;
    std::vector<double> milliseconds;
    for (int i = 0; i < repeat; ++i) {
        const auto begin = std::chrono::steady_clock::now();
        fusion::Inputs in = fusion::make_inputs(frame, fusion::paint(frame, yaw));
        const auto n = static_cast<std::int64_t>(in.group.size());
        std::array<Ort::Value, 3> inputs{tensor(memory, in.points, {n, fusion::kInputs}), tensor(memory, in.group, {n}),
                                         tensor(memory, in.place, {static_cast<std::int64_t>(in.place.size())})};
        const std::array<const char*, 3> names{"points", "group", "place"};
        const std::array<const char*, 2> answers{"heat", "box"};
        const auto out = session.Run(Ort::RunOptions{nullptr}, names.data(), inputs.data(), 3, answers.data(), 2);
        boxes = fusion::decode(out[0].GetTensorData<float>(), out[1].GetTensorData<float>());
        milliseconds.push_back(std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - begin).count());
    }
    const std::array<const char*, 3> classes{"Car", "Pedestrian", "Cyclist"};
    for (const auto& b : boxes) {
        std::printf("%s %.4f %.4f %.4f %.4f %.4f %.4f %.4f %.5f\n", classes[static_cast<std::size_t>(b.kind)], b.x, b.y, b.z,
                    b.length, b.width, b.height, b.yaw, b.score);
    }
    std::sort(milliseconds.begin(), milliseconds.end());
    std::fprintf(stderr, "%zu points, %zu objects, median %.1f ms\n", frame.points.size(), boxes.size(),
                 milliseconds[milliseconds.size() / 2]);
    return 0;
}

}  // namespace

int main(int count, char** arguments) {
    try {
        return run(count, arguments);
    } catch (const std::exception& error) {
        std::fprintf(stderr, "error: %s\n", error.what());
        return 1;
    }
}
