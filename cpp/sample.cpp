// Reads a file in the adaptive Chebyshev format without Python.
//
//   sample field.ngac                      size, degree, leaves
//   sample field.ngac 0.1 0.2 0.3 ...      value and gradient at points
//   sample field.ngac slice.pgm [z] [n]    n x n picture of the plane at height z
//
// Build: c++ -std=c++17 -O2 cpp/sample.cpp -o sample
#include "adaptive_field.hpp"

#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <iterator>
#include <string>

namespace {

bool number(const char* text, float& out) {
    char* end;
    out = std::strtof(text, &end);
    return end != text && !*end;
}

int fail(const char* what, const char* why) {
    std::fprintf(stderr, "%s: %s\n", what, why);
    return 1;
}

// Inside is dark, outside light. The surface lies between grey values 127 and 128.
int slice(const ng::AdaptiveField& field, const char* path, float z, int n) {
    std::vector<float> point, value(static_cast<std::size_t>(n) * n);
    for (int row = 0; row < n; ++row)
        for (int column = 0; column < n; ++column)
            point.insert(point.end(), {(2 * column + 1.0f) / n - 1, 1 - (2 * row + 1.0f) / n, z});
    field.values(point.data(), value.size(), value.data());
    float largest = 0;
    for (const float v : value) {
        if (!std::isfinite(v)) return fail(path, "nonfinite slice value");
        largest = std::max(largest, std::fabs(v));
    }
    std::string grey;
    for (const float v : value) {
        const float shade = largest > 0 ? 127.5f + 127 * (v / largest) : 127.5f;
        grey.push_back(static_cast<char>(static_cast<unsigned char>(v >= 0 ? std::max(shade, 128.0f) : shade)));
    }
    std::ofstream file(path, std::ios::binary);
    file << "P5\n" << n << ' ' << n << "\n255\n" << grey;
    return file.flush() ? 0 : fail(path, "cannot write");
}

}  // namespace

int main(int argc, char** argv) {
    if (argc < 2) return fail("usage", "sample FILE [X Y Z ... | SLICE.pgm [Z] [PIXELS]]");
    std::ifstream file(argv[1], std::ios::binary);
    if (!file) return fail(argv[1], "cannot open");
    const std::string bytes(std::istreambuf_iterator<char>(file), {});
    ng::AdaptiveField field;
    if (const ng::Status status = field.open(bytes.data(), bytes.size()); !status)
        return fail(argv[1], status.message);

    float first;
    if (argc > 2 && !number(argv[2], first)) {
        float z = 0, pixels = 512;
        if ((argc > 3 && !number(argv[3], z)) || (argc > 4 && !number(argv[4], pixels)) || argc > 5 ||
            !(pixels >= 1 && pixels <= 8192))
            return fail("slice", "expected a height and up to 8192 pixels");
        return slice(field, argv[2], z, static_cast<int>(pixels));
    }
    if ((argc - 2) % 3) return fail("points", "expected three numbers each");
    if (argc == 2)
        std::printf("%zu bytes, degree %d, %zu leaves, %zu coefficients\n", bytes.size(), field.degree(),
                    field.leaves(), field.coefficients().size());
    for (int at = 2; at < argc; at += 3) {
        float p[3], g[3];
        for (int a = 0; a < 3; ++a)
            if (!number(argv[at + a], p[a])) return fail(argv[at + a], "not a number");
        const float value = field.value(p, g);
        std::printf("%.9g  gradient %.9g %.9g %.9g\n", value, g[0], g[1], g[2]);
    }
    return 0;
}
