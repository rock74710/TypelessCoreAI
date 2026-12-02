#include <ane/ane.hpp>
#include <fstream>
#include <iterator>
#include <memory>
#include <vector>
#include <cstdlib>

static std::vector<char> readFile(const std::string &path) {
    std::ifstream file(path, std::ios::binary);
    if (!file) throw std::runtime_error(path);
    return {std::istreambuf_iterator<char>(file), {}};
}

static std::vector<char> sessionProgram(const std::string &path) {
    auto program = readFile(path);
    // ane-native reserves a directory derived from the program bytes. Use a
    // distinct identifier even if an earlier worker was interrupted.
    for (int index = 0; index < 128; ++index)
        program.push_back(arc4random_uniform(2) ? ' ' : '\t');
    program.push_back('\n');
    return program;
}

struct Bridge {
    std::vector<char> mil, weights;
    ane_weight weight;
    ane::session session;

    explicit Bridge(const std::string &folder)
        : mil(sessionProgram(folder + "/program.mil")),
          weights(readFile(folder + "/weights.bin")),
          weight{"weights.bin", weights.data(), weights.size()},
          session(ane_program{mil.data(), mil.size(), &weight, 1}) {}
};

extern "C" void *typeless_ane_open(const char *folder) noexcept {
    try { return new Bridge(folder); }
    catch (const std::exception &error) { std::fprintf(stderr, "%s\n", error.what()); return nullptr; }
}

extern "C" int typeless_ane_run(void *handle, const float *input, float *output, int count) noexcept {
    if (!handle || !input || !output || count != 750 * 1280) return 1;
    try {
        auto &session = static_cast<Bridge *>(handle)->session;
        session.write(0, input, count);
        session.evaluate();
        session.read(0, output, count);
        return 0;
    } catch (const std::exception &error) { std::fprintf(stderr, "%s\n", error.what()); return 1; }
}

extern "C" void typeless_ane_close(void *handle) noexcept {
    delete static_cast<Bridge *>(handle);
}
