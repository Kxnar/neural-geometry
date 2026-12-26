// libFuzzer target for cpp/adaptive_field.hpp. Seeds: python -m scripts.fuzz_seeds DIR
//
//   clang++ -std=c++17 -O1 -g -fsanitize=fuzzer,address,undefined tests/fuzz_adaptive.cpp -o fuzz
//   cl /std:c++17 /O2 /Zi /MD /EHsc /fsanitize=address /fsanitize=fuzzer tests\fuzz_adaptive.cpp
#include "../cpp/adaptive_field.hpp"

#include <cstdlib>

extern "C" int LLVMFuzzerTestOneInput(const std::uint8_t* data, std::size_t size) {
    static ng::AdaptiveField field;
    ng::Status status = field.open(data, size);
    std::vector<std::uint8_t> fixed;
    if (status.code == ng::Error::checksum) {
        // Repair the checksum, or no change would ever get past it.
        fixed.assign(data, data + size);
        const std::uint32_t crc = ng::detail::crc32(data + 24, size - 24, ng::detail::crc32(data, 20));
        for (int i = 0; i < 4; ++i) fixed[20 + i] = static_cast<std::uint8_t>(crc >> (8 * i));
        status = field.open(fixed.data(), fixed.size());
        if (status.code == ng::Error::checksum) std::abort();
    }
    if (field.coefficients().size() > 16 * size + 4095) std::abort();
    if (!status && field.nodes()) std::abort();
    const float x[] = {-1, -0.3f, 0, 0.77f, 1, 1e30f, std::numeric_limits<float>::quiet_NaN()};
    for (const float a : x)
        for (const float b : x) {
            const float p[3] = {a, b, x[(size + 3) % 7]};
            float g[3];
            const float with = field.value(p, g), without = field.value(p);
            if (std::memcmp(&with, &without, 4) && with == with) std::abort();
        }
    return 0;
}
