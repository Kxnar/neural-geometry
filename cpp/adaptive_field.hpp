// Reader for the adaptive Chebyshev format, described in docs/adaptive-format.md.
// One header, C++17, standard library only.
//
//   ng::AdaptiveField field;
//   if (ng::Status s = field.open(data, size); !s) std::puts(s.message);
//   float point[3] = {0, 0, 0}, gradient[3];
//   float value = field.value(point, gradient);
//
// open accepts any bytes. It never throws, and its time and memory are bounded by
// the length of the input. A field may be read from several threads at once.
#pragma once

#include <algorithm>
#include <array>
#include <cfloat>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <exception>
#include <limits>
#include <vector>

namespace ng {

enum class Error { none, truncated, not_a_field, checksum, corrupt, too_dense, out_of_memory };

struct Status {
    Error code = Error::none;
    const char* message = "";
    explicit operator bool() const { return code == Error::none; }
};

namespace detail {

// The format rounds the product before adding it. Keep that rounding even
// when a caller builds this header with FMA contraction enabled.
inline double rounded_product(double a, double b) {
    volatile double product = a * b;
    return product;
}

// Floor before translating the origin. Even double rounds 1 - 2^-55 to 1.
// Clamp before conversion so infinities and NaN are safe (NaN goes to zero).
inline int grid(float x, double scale) noexcept {
    const double t = std::floor(static_cast<double>(x) * scale) + scale;
    return t > 0 ? static_cast<int>(std::min(t, 2 * scale - 1)) : 0;
}

constexpr int kMaxDegree = 12, kMaxDepth = 10, kLimit = 31, kSymbols = 2 * kLimit + 1;
constexpr int kClasses = 12, kFine = 8, kPrecision = 14, kHeader = 24;
constexpr std::int64_t kRootActivity = std::int64_t(1) << 20;

constexpr std::array<std::uint32_t, 256> crc_table() {
    std::array<std::uint32_t, 256> table{};
    for (std::uint32_t n = 0; n < 256; ++n) {
        std::uint32_t c = n;
        for (int bit = 0; bit < 8; ++bit) c = c & 1 ? 0xEDB88320u ^ (c >> 1) : c >> 1;
        table[n] = c;
    }
    return table;
}

inline std::uint32_t crc32(const std::uint8_t* p, std::size_t n, std::uint32_t crc = 0) {
    static constexpr auto table = crc_table();
    crc = ~crc;
    while (n--) crc = table[(crc ^ *p++) & 255] ^ (crc >> 8);
    return ~crc;
}

inline std::uint32_t u16(const std::uint8_t* p) { return p[0] | std::uint32_t(p[1]) << 8; }
inline std::uint32_t u32(const std::uint8_t* p) { return u16(p) | u16(p + 2) << 16; }
inline float f32(const std::uint8_t* p) {
    static_assert(std::numeric_limits<float>::is_iec559 && sizeof(float) == 4, "needs IEEE floats");
    const std::uint32_t bits = u32(p);
    float value;
    std::memcpy(&value, &bits, 4);
    return value;
}

inline int activity(std::int64_t total) {
    constexpr int threshold[] = {1, 2, 3, 5, 8, 13, 21, 34, 60, 120, 400};
    int c = 0;
    while (c < kClasses - 1 && threshold[c] <= total) ++c;
    return c;
}

// The symbols of one context: ranges [start[s], start[s + 1]) that fill [0, 2^14).
struct Model {
    std::uint16_t start[kSymbols + 1];
    std::uint8_t first[256];  // the symbol that holds slot 64 * n

    explicit Model(const std::uint8_t* p) {
        std::int32_t count[kSymbols], rest = (1 << kPrecision) - kSymbols;
        std::fill(count, count + kSymbols, 1);
        const std::int32_t zero = rest * p[0] >> 8;
        rest -= zero;
        for (int m = 1; m <= kLimit; ++m) {
            const std::int32_t share = rest * p[m == 1 ? 1 : 2] >> 9;
            count[kLimit + m] += share;
            count[kLimit - m] += share;
            rest -= 2 * share;
        }
        count[kLimit] += zero + rest;
        start[0] = 0;
        for (int s = 0; s < kSymbols; ++s) start[s + 1] = static_cast<std::uint16_t>(start[s] + count[s]);
        for (int n = 0, s = 0; n < 256; ++n) {
            while (start[s + 1] <= 64 * n) ++s;
            first[n] = static_cast<std::uint8_t>(s);
        }
    }

    int find(std::uint32_t slot) const {
        int s = first[slot >> 6];
        while (start[s + 1] <= slot) ++s;
        return s;
    }
};

// Entropy decoder. After a failure it returns zeros and `failed` stays set.
class Symbols {
public:
    bool failed = false;

    Symbols(const std::vector<Model>& models, const std::int16_t* row, const std::uint8_t* escapes,
            std::size_t escape_bytes, const std::uint8_t* stream, std::size_t stream_bytes, int lanes)
        : models_(models), row_(row), escape_(escapes), escape_end_(escapes + escape_bytes),
          word_(stream + 4 * lanes), word_end_(stream + stream_bytes), lanes_(lanes) {
        for (int i = 0; i < lanes; ++i) state_[i] = u32(stream + 4 * i);
    }

    void group() { lane_ = 0; }  // each group of values starts at the first lane

    std::int64_t next(int context) {
        if (failed || row_[context] < 0) return fail();
        const Model& model = models_[static_cast<std::size_t>(row_[context])];
        std::uint32_t& state = state_[lane_];
        lane_ = lane_ + 1 == lanes_ ? 0 : lane_ + 1;
        const std::uint32_t slot = state & ((1u << kPrecision) - 1);
        const int s = model.find(slot);
        state = (model.start[s + 1] - model.start[s]) * (state >> kPrecision) + slot - model.start[s];
        if (state < 1u << 16) {
            if (word_ == word_end_) return fail();
            state = state << 16 | u16(word_);
            word_ += 2;
        }
        const int value = s - kLimit;
        if (value == kLimit) return value + excess();
        if (value == -kLimit) return value - excess();
        return value;
    }

    bool finished() const {
        return !failed && word_ == word_end_ && escape_ == escape_end_ &&
               std::all_of(state_, state_ + lanes_, [](std::uint32_t s) { return s == 1u << 16; });
    }

private:
    std::int64_t fail() {
        failed = true;
        return 0;
    }

    std::int64_t excess() {  // below 2^42
        std::int64_t value = 0;
        for (int shift = 0; shift < 42; shift += 7) {
            if (escape_ == escape_end_) return fail();
            const std::uint8_t byte = *escape_++;
            value |= std::int64_t(byte & 127) << shift;
            if (byte < 128) return value;
        }
        return fail();
    }

    const std::vector<Model>& models_;
    const std::int16_t* row_;
    const std::uint8_t *escape_, *escape_end_, *word_, *word_end_;
    int lanes_, lane_ = 0;
    std::uint32_t state_[255];
};

// Everything that depends on the degree alone. Coefficients come lowest total
// degree first in a file, and ordered by i, j, k in memory.
struct Space {
    struct Entry {
        int from, to;
        double factor;
    };
    int terms;
    std::vector<int> place;           // file order to memory order
    std::vector<int> shell;           // where each total degree starts in file order
    std::vector<Entry> restrict_[8];  // a parent's polynomial on each of its children

    explicit Space(int degree) : terms((degree + 1) * (degree + 2) * (degree + 3) / 6) {
        // T_k((t + side) / 2) = sum of half[side][k][l] T_l(t), exact in float64.
        double half[2][kMaxDegree + 1][kMaxDegree + 2] = {};
        for (int h = 0; h < 2; ++h) {
            auto& m = half[h];
            const double side = 2 * h - 1;
            m[0][0] = 1;
            m[1][0] = side / 2;
            m[1][1] = 0.5;
            for (int k = 2; k <= degree; ++k) {
                for (int l = 0; l <= k; ++l) m[k][l] = side * m[k - 1][l] - m[k - 2][l];
                for (int l = 0; l < k; ++l) {  // 2 t T_l = T_(l+1) + T_|l-1|
                    m[k][l + 1] += m[k - 1][l] / 2;
                    m[k][l ? l - 1 : 1] += m[k - 1][l] / 2;
                }
            }
        }
        std::vector<std::array<int, 3>> e;
        int index[kMaxDegree + 1][kMaxDegree + 1][kMaxDegree + 1] = {}, next = 0;
        for (int n = 0; n <= degree; ++n) {
            shell.push_back(static_cast<int>(e.size()));
            for (int i = 0; i <= n; ++i)
                for (int j = 0; j <= n - i; ++j) {
                    index[i][j][n - i - j] = static_cast<int>(e.size());
                    e.push_back({i, j, n - i - j});
                }
        }
        shell.push_back(terms);
        place.resize(e.size());
        for (int i = 0; i <= degree; ++i)
            for (int j = 0; j <= degree - i; ++j)
                for (int k = 0; k <= degree - i - j; ++k) place[index[i][j][k]] = next++;
        // The order of `from` is part of the result: it is the order of summation.
        for (int child = 0; child < 8; ++child)
            for (int from = 0; from < terms; ++from) {
                const double* x = half[child >> 2][e[from][0]];
                const double* y = half[child >> 1 & 1][e[from][1]];
                const double* z = half[child & 1][e[from][2]];
                for (int i = 0; i <= e[from][0]; ++i)
                    for (int j = 0; j <= e[from][1]; ++j)
                        for (int k = 0; k <= e[from][2]; ++k) {
                            const double factor = x[i] * y[j] * z[k];
                            if (factor != 0) restrict_[child].push_back({from, index[i][j][k], factor});
                        }
            }
    }
};

}  // namespace detail

class AdaptiveField {
public:
    // Replaces the field by the one in these bytes. After an error it is empty.
    Status open(const void* data, std::size_t size) noexcept {
        degree_ = 0;
        try {
            const Status status = read(static_cast<const std::uint8_t*>(data), size);
            if (!status) clear();
            return status;
        } catch (const std::exception&) {
            clear();
            return {Error::out_of_memory, "out of memory"};
        }
    }

    int degree() const noexcept { return degree_; }
    std::size_t nodes() const noexcept { return child_.size(); }
    std::size_t leaves() const noexcept { return nodes() - nodes() / 8; }  // 8 s + 1 nodes, s of them split
    int terms() const noexcept { return (degree_ + 1) * (degree_ + 2) * (degree_ + 3) / 6; }
    // The first of eight children in a row, or -1 for a leaf. The root is node 0.
    const std::vector<std::int32_t>& children() const noexcept { return child_; }
    // terms() numbers for each node, ordered by i, then j, then k.
    const std::vector<float>& coefficients() const noexcept { return coefficients_; }

    // Value at p in [-1, 1]^3 and, if asked for, the gradient of the polynomial of the
    // leaf that holds p. An empty field gives NaN. Outside the cube, and for NaN, the
    // nearest or first leaf is extended.
    float value(const float* p, float* gradient = nullptr) const noexcept {
        using namespace detail;
        if (!degree_) {
            const float nan = std::numeric_limits<float>::quiet_NaN();
            if (gradient) std::fill(gradient, gradient + 3, nan);
            return nan;
        }
        constexpr int half = 1 << (kMaxDepth - 1);
        const int cell[3] = {grid(p[0], half), grid(p[1], half), grid(p[2], half)};
        int shift = kMaxDepth;
        std::int32_t node = 0;
        while (child_[node] >= 0) {
            --shift;
            node = child_[node] + ((cell[0] >> shift & 1) << 2 | (cell[1] >> shift & 1) << 1 | (cell[2] >> shift & 1));
        }
        const float scale = static_cast<float>(1 << (kMaxDepth - shift));
        const float* c = coefficients_.data() + (static_cast<std::size_t>(node) + 1) * terms();
        float t[3][kMaxDegree + 1], d[3][kMaxDegree + 1];
        for (int a = 0; a < 3; ++a) {
            const float center = static_cast<float>(2 * (cell[a] >> shift) + 1) / scale - 1;
            const float x = (p[a] - center) * scale;
            t[a][0] = 1;
            t[a][1] = x;
            for (int k = 2; k <= degree_; ++k) t[a][k] = 2 * x * t[a][k - 1] - t[a][k - 2];
            if (!gradient) continue;
            d[a][0] = 0;
            d[a][1] = 1;
            for (int k = 2; k <= degree_; ++k) d[a][k] = 2 * (t[a][k - 1] + x * d[a][k - 1]) - d[a][k - 2];
        }
        // All sums run backwards, small terms first.
        float value = 0;
        if (!gradient) {
            for (int i = degree_; i >= 0; --i) {
                float plane = 0;
                for (int j = degree_ - i; j >= 0; --j) {
                    float line = 0;
                    for (int k = degree_ - i - j; k >= 0; --k) line += *--c * t[2][k];
                    plane += line * t[1][j];
                }
                value += plane * t[0][i];
            }
            return value;
        }
        float gx = 0, gy = 0, gz = 0;
        for (int i = degree_; i >= 0; --i) {
            float plane = 0, plane_y = 0, plane_z = 0;
            for (int j = degree_ - i; j >= 0; --j) {
                float line = 0, line_z = 0;
                for (int k = degree_ - i - j; k >= 0; --k) {
                    line += *--c * t[2][k];
                    line_z += *c * d[2][k];
                }
                plane += line * t[1][j];
                plane_y += line * d[1][j];
                plane_z += line_z * t[1][j];
            }
            value += plane * t[0][i];
            gx += plane * d[0][i];
            gy += plane_y * t[0][i];
            gz += plane_z * t[0][i];
        }
        gradient[0] = gx * scale;
        gradient[1] = gy * scale;
        gradient[2] = gz * scale;
        return value;
    }

    // points holds x, y, z for each of count points. gradients may be null.
    void values(const float* points, std::size_t count, float* out, float* gradients = nullptr) const noexcept {
        for (std::size_t n = 0; n < count; ++n)
            out[n] = value(points + 3 * n, gradients ? gradients + 3 * n : nullptr);
    }

private:
    void clear() noexcept {
        degree_ = 0;
        child_.clear();
        coefficients_.clear();
    }

    Status read(const std::uint8_t* p, std::size_t size) {
        using namespace detail;
        const Status corrupt{Error::corrupt, "damaged symbol stream"};
        clear();
        if (size < kHeader) return {Error::truncated, "truncated header"};
        const int degree = p[1], lanes = p[2];
        if (p[0] != 0xAC || p[3] || degree < 1 || degree > kMaxDegree || !lanes)
            return {Error::not_a_field, "not an adaptive Chebyshev field"};
        const double step = f32(p + 4), growth = f32(p + 8);
        if (!(step > 0 && step < 1e6 && growth >= 0 && growth <= 8)) return {Error::corrupt, "bad step"};
        if (crc32(p + kHeader, size - kHeader, crc32(p, 20)) != u32(p + 20))
            return {Error::checksum, "wrong checksum"};

        const int contexts = kClasses * (degree + 2) + kFine;
        const std::size_t mask = (static_cast<std::size_t>(contexts) + 7) / 8;
        if (size < kHeader + mask) return {Error::truncated, "truncated models"};
        std::vector<std::int16_t> row(contexts, -1);
        std::int16_t used = 0;
        for (int c = 0; c < contexts; ++c)
            if (p[kHeader + c / 8] >> (7 - c % 8) & 1) row[c] = used++;
        const std::uint32_t escape_bytes = u32(p + 12), stream_bytes = u32(p + 16);
        if (!used || size != std::uint64_t(kHeader) + mask + 3 * used + escape_bytes + stream_bytes)
            return {Error::truncated, "wrong length"};
        if (stream_bytes < 4u * lanes || stream_bytes % 2) return corrupt;
        std::vector<Model> models;
        const std::uint8_t* at = p + kHeader + mask;
        for (int m = 0; m < used; ++m, at += 3) models.emplace_back(at);
        Symbols read(models, row.data(), at, escape_bytes, at + escape_bytes, stream_bytes, lanes);

        const Space space(degree);
        const std::size_t terms = static_cast<std::size_t>(space.terms);
        // Of the depth above: the coefficients, the sums of |q|, the steps and the split nodes.
        std::vector<double> above, here;
        std::vector<std::int64_t> above_own, own, parent;
        std::vector<int> above_fine, fine;
        std::vector<std::size_t> above_split, split;
        for (int depth = 0;; ++depth) {
            const std::size_t n = depth ? 8 * above_split.size() : 1, first = child_.size();
            // Skewed statistics make symbols almost free, so a few hostile bytes could
            // describe 8^10 nodes. Real files stay far below this limit.
            if ((first + std::uint64_t(n)) * terms > 16 * std::uint64_t(size) + 4095)
                return {Error::too_dense, "more nodes than the file can hold"};
            fine.resize(n);
            parent.resize(n);
            own.assign(n, 0);
            here.assign(n * terms, 0);
            read.group();
            for (std::size_t m = 0; m < n; ++m) {
                const std::size_t up = depth ? above_split[m / 8] : 0;
                const int inherited = depth ? above_fine[up] : 0;
                const std::int64_t f = read.next(kClasses * (degree + 2) + inherited);
                if (f < 0 || f >= kFine) return {Error::corrupt, "bad step"};
                fine[m] = static_cast<int>(f);
                parent[m] = std::min((depth ? above_own[up] : kRootActivity) << f >> inherited, kRootActivity);
                if (!depth) continue;
                const double* from = &above[up * terms];
                double* to = &here[m * terms];
                for (const auto& entry : space.restrict_[m % 8])
                    to[entry.to] += rounded_product(from[entry.from], entry.factor);
            }
            const double base = step * std::pow(2.0, growth * depth);
            for (int d = 0; d <= degree; ++d) {
                read.group();
                for (std::size_t m = 0; m < n; ++m) {
                    const std::int64_t near = d ? (parent[m] + 3 * own[m]) / 2 : parent[m];
                    const int context = kClasses * (1 + d) + activity(near);
                    const double unit = base / (1 << fine[m]);
                    for (int i = space.shell[d]; i < space.shell[d + 1]; ++i) {
                        const std::int64_t q = read.next(context);
                        here[m * terms + i] += rounded_product(static_cast<double>(q), unit);
                        own[m] += q < 0 ? -q : q;
                    }
                }
                if (read.failed) return corrupt;
            }
            split.clear();
            child_.resize(first + n, -1);
            if (depth < kMaxDepth) {
                read.group();
                for (std::size_t m = 0; m < n; ++m) {
                    const std::int64_t flag = read.next(activity(own[m]));
                    if (flag != 0 && flag != 1) return {Error::corrupt, "bad split flag"};
                    if (!flag) continue;
                    child_[first + m] = static_cast<std::int32_t>(first + n + 8 * split.size());
                    split.push_back(m);
                }
                if (read.failed) return corrupt;
            }
            coefficients_.resize((first + n) * terms);
            for (std::size_t m = 0; m < n; ++m)
                for (std::size_t i = 0; i < terms; ++i) {
                    const double c = here[m * terms + i];
                    // From here on a float32 would round to infinity.
                    if (!(std::fabs(c) < 0x1.ffffffp127)) return {Error::corrupt, "coefficients out of range"};
                    coefficients_[(first + m) * terms + space.place[i]] =
                        static_cast<float>(std::min(std::max(c, double(-FLT_MAX)), double(FLT_MAX)));
                }
            if (split.empty()) break;
            above.swap(here);
            above_own.swap(own);
            above_fine.swap(fine);
            above_split.swap(split);
        }
        if (!read.finished()) return {Error::corrupt, "symbol stream does not end where it should"};
        degree_ = degree;
        return {};
    }

    int degree_ = 0;
    std::vector<std::int32_t> child_;
    std::vector<float> coefficients_;
};

}  // namespace ng
