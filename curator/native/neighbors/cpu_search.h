// CPU geometry and fused half-pair traversal. All cutoffs share a single
// candidate stream. Keep only the small wrapped translation during search;
// restore the original-coordinate shift when writing the requested layouts.
#pragma once

#include <algorithm>
#include <array>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <exception>
#include <limits>
#include <stdexcept>
#include <thread>
#include <tuple>
#include <type_traits>
#include <unordered_map>
#include <utility>
#include <vector>

namespace {

struct Vec3 {
    double x;
    double y;
    double z;
};

struct Mat3 {
    double m[3][3];
};

struct BinKey {
    int x;
    int y;
    int z;

    bool operator==(const BinKey& other) const noexcept {
        return x == other.x && y == other.y && z == other.z;
    }
};

struct BinKeyHash {
    std::size_t operator()(const BinKey& key) const noexcept {
        std::size_t h = static_cast<std::size_t>(key.x) * 73856093u;
        h ^= static_cast<std::size_t>(key.y) * 19349663u;
        h ^= static_cast<std::size_t>(key.z) * 83492791u;
        return h;
    }
};

unsigned resolve_thread_count(int requested, std::size_t blocks, double estimated_hits) {
    if (requested < 0) throw std::runtime_error("num_threads must be non-negative");
    if (blocks <= 1) return 1;
    if (requested) return static_cast<unsigned>(std::min<std::size_t>(requested, blocks));
    // Account for occupancy: the same number of sites can cost very
    // different amounts to scan at different radii. Bound the fan-out of
    // simultaneous data loader workers and avoid spawning for small jobs.
    constexpr unsigned max_auto_threads = 8;
    // Each additional worker must have enough work to repay thread startup.
    // Round to the nearest full share rather than creating a worker for a
    // short remainder. A caller can still request an explicit thread count.
    constexpr double hits_per_worker = 24576.;
    if (estimated_hits <= hits_per_worker) return 1;
    const unsigned available = std::max(1u, std::thread::hardware_concurrency());
    const auto useful = static_cast<unsigned>(std::min<double>(max_auto_threads,
                                                             std::round(estimated_hits / hits_per_worker)));
    return static_cast<unsigned>(std::min<std::size_t>(blocks, std::min(available, useful)));
}

double dot(const Vec3& a, const Vec3& b) {
    return a.x * b.x + a.y * b.y + a.z * b.z;
}

Vec3 cross(const Vec3& a, const Vec3& b) {
    return Vec3{
        a.y * b.z - a.z * b.y,
        a.z * b.x - a.x * b.z,
        a.x * b.y - a.y * b.x,
    };
}

double norm(const Vec3& a) {
    return std::sqrt(dot(a, a));
}

Vec3 row(const Mat3& cell, int index) {
    return Vec3{cell.m[index][0], cell.m[index][1], cell.m[index][2]};
}

Vec3 add(const Vec3& a, const Vec3& b) {
    return Vec3{a.x + b.x, a.y + b.y, a.z + b.z};
}

Vec3 sub(const Vec3& a, const Vec3& b) {
    return Vec3{a.x - b.x, a.y - b.y, a.z - b.z};
}

Vec3 scale(const Vec3& a, double value) {
    return Vec3{a.x * value, a.y * value, a.z * value};
}

Vec3 matmul_row(const Vec3& v, const Mat3& matrix) {
    return Vec3{
        v.x * matrix.m[0][0] + v.y * matrix.m[1][0] + v.z * matrix.m[2][0],
        v.x * matrix.m[0][1] + v.y * matrix.m[1][1] + v.z * matrix.m[2][1],
        v.x * matrix.m[0][2] + v.y * matrix.m[1][2] + v.z * matrix.m[2][2],
    };
}

double determinant(const Mat3& matrix) {
    const double a = matrix.m[0][0];
    const double b = matrix.m[0][1];
    const double c = matrix.m[0][2];
    const double d = matrix.m[1][0];
    const double e = matrix.m[1][1];
    const double f = matrix.m[1][2];
    const double g = matrix.m[2][0];
    const double h = matrix.m[2][1];
    const double i = matrix.m[2][2];
    return a * (e * i - f * h) - b * (d * i - f * g) + c * (d * h - e * g);
}

Mat3 inverse(const Mat3& matrix) {
    const double det = determinant(matrix);
    if (std::abs(det) <= 1.0e-14) {
        throw std::runtime_error("cell matrix is singular");
    }
    Mat3 out{};
    out.m[0][0] = (matrix.m[1][1] * matrix.m[2][2] - matrix.m[1][2] * matrix.m[2][1]) / det;
    out.m[0][1] = (matrix.m[0][2] * matrix.m[2][1] - matrix.m[0][1] * matrix.m[2][2]) / det;
    out.m[0][2] = (matrix.m[0][1] * matrix.m[1][2] - matrix.m[0][2] * matrix.m[1][1]) / det;
    out.m[1][0] = (matrix.m[1][2] * matrix.m[2][0] - matrix.m[1][0] * matrix.m[2][2]) / det;
    out.m[1][1] = (matrix.m[0][0] * matrix.m[2][2] - matrix.m[0][2] * matrix.m[2][0]) / det;
    out.m[1][2] = (matrix.m[0][2] * matrix.m[1][0] - matrix.m[0][0] * matrix.m[1][2]) / det;
    out.m[2][0] = (matrix.m[1][0] * matrix.m[2][1] - matrix.m[1][1] * matrix.m[2][0]) / det;
    out.m[2][1] = (matrix.m[0][1] * matrix.m[2][0] - matrix.m[0][0] * matrix.m[2][1]) / det;
    out.m[2][2] = (matrix.m[0][0] * matrix.m[1][1] - matrix.m[0][1] * matrix.m[1][0]) / det;
    return out;
}

Mat3 identity_matrix() {
    Mat3 out{};
    out.m[0][0] = 1.0;
    out.m[1][1] = 1.0;
    out.m[2][2] = 1.0;
    return out;
}

double cell_height(const Mat3& cell, int axis) {
    const Vec3 a = row(cell, 0);
    const Vec3 b = row(cell, 1);
    const Vec3 c = row(cell, 2);
    const double volume = std::abs(dot(a, cross(b, c)));
    Vec3 face{};
    if (axis == 0) {
        face = cross(b, c);
    } else if (axis == 1) {
        face = cross(c, a);
    } else {
        face = cross(a, b);
    }
    const double area = norm(face);
    if (area <= 1.0e-14) {
        return 0.0;
    }
    return volume / area;
}

bool offset_is_zero(int sx, int sy, int sz) {
    return sx == 0 && sy == 0 && sz == 0;
}

bool offset_is_positive(int sx, int sy, int sz) {
    return sx > 0 || (sx == 0 && sy > 0) || (sx == 0 && sy == 0 && sz > 0);
}

using Shift = std::array<int64_t, 3>;

struct Request {
    double cutoff;
    bool directed = false;
    bool group_images = false;
    bool csr = false;
    int cap = 0;
    bool distances = false;
    bool float_ranking = false;
    bool coincident = false;
    int capacity = 0;  // optional lower bound on output storage, never a cap
    bool strict_cutoff = false;
};

struct PairCutoffs {
    const int32_t* numbers = nullptr;
    const double* cutoffs = nullptr;
    int64_t rows = 0;
    int64_t cols = 0;

    bool accepts(int i, int j, double d2) const {
        const int zi = numbers[i], zj = numbers[j];
        if (zi < 0 || zj < 0 || zi >= rows || zj >= cols) return false;
        const double r = cutoffs[zi * cols + zj];
        return r > 0 && std::isfinite(r) && d2 <= r * r + 1.e-12;
    }
};

struct Image {
    Vec3 translation;
    std::array<int8_t, 3> shift;
};

struct Hit {
    int32_t i, j;
    std::array<int8_t, 3> shift;
};

struct Geometry {
    const double* raw;
    Mat3 cell;
    std::vector<Vec3> positions;
    std::vector<Shift> images;
    std::vector<Image> stencil;
    Vec3 lower{}, upper{};
    bool has_offsets = false;
    bool compact = true;
    double min_height = std::numeric_limits<double>::infinity();

    Geometry(const double* xyz, int n, Mat3 lattice, const bool pbc[3], double cutoff)
        : raw(xyz), cell(lattice), positions(n), images(n) {
        const bool periodic = pbc[0] || pbc[1] || pbc[2];
        const Mat3 inv = periodic ? inverse(cell) : identity_matrix();
        Shift min_image{}, max_image{};
        for (int i = 0; i < n; ++i) {
            const auto* v = xyz + 3 * static_cast<std::size_t>(i);
            Vec3 p{v[0], v[1], v[2]};
            if (periodic) {
                const Vec3 f = matmul_row(p, inv);
                const Vec3 m{pbc[0] ? std::floor(f.x) : 0.,
                             pbc[1] ? std::floor(f.y) : 0.,
                             pbc[2] ? std::floor(f.z) : 0.};
                constexpr double image_limit = 4503599627370496.0;
                if (!(std::abs(m.x) <= image_limit && std::abs(m.y) <= image_limit &&
                      std::abs(m.z) <= image_limit)) {
                    throw std::runtime_error("periodic image index is outside the exact floating-point range");
                }
                images[i] = {int64_t(m.x), int64_t(m.y), int64_t(m.z)};
                for (int k = 0; k < 3; ++k) {
                    const int64_t value = images[i][k];
                    min_image[k] = i ? std::min(min_image[k], value) : value;
                    max_image[k] = i ? std::max(max_image[k], value) : value;
                }
                p = sub(p, matmul_row(m, cell));
            }
            if (!std::isfinite(p.x) || !std::isfinite(p.y) || !std::isfinite(p.z)) {
                throw std::runtime_error("non-finite positions");
            }
            positions[i] = p;
            if (i == 0) {
                lower = upper = p;
            } else {
                lower = {std::min(lower.x, p.x), std::min(lower.y, p.y), std::min(lower.z, p.z)};
                upper = {std::max(upper.x, p.x), std::max(upper.y, p.y), std::max(upper.z, p.z)};
            }
        }
        if (!n) return;
        // Apply the same candidate tolerance to the periodic stencil and
        // spatial bounds as to the squared-distance filter.
        cutoff = std::sqrt(cutoff * cutoff + 1.e-12);
        int extent[3]{};
        for (int k = 0; k < 3; ++k) {
            if (!pbc[k]) continue;
            const double height = cell_height(cell, k);
            if (!(height > 1.e-14)) throw std::runtime_error("periodic cell axis is singular");
            min_height = std::min(height, min_height);
            const double count = std::ceil(cutoff / height);
            if (count > 127) throw std::runtime_error("periodic search exceeds 127 images along one axis");
            extent[k] = std::max(1, int(count));
            const int64_t span = max_image[k] - min_image[k];
            has_offsets |= span != 0;
            compact &= span + extent[k] <= INT32_MAX;
        }
        const Vec3 box = sub(upper, lower);
        const Vec3 a = row(cell, 0), b = row(cell, 1), c = row(cell, 2);
        for (int x = -extent[0]; x <= extent[0]; ++x) {
            for (int y = -extent[1]; y <= extent[1]; ++y) {
                for (int z = -extent[2]; z <= extent[2]; ++z) {
                    if (!(offset_is_zero(x, y, z) || offset_is_positive(x, y, z))) continue;
                    const Vec3 t = add(add(scale(a, x), scale(b, y)), scale(c, z));
                    if (std::abs(t.x) > box.x + cutoff || std::abs(t.y) > box.y + cutoff ||
                        std::abs(t.z) > box.z + cutoff) continue;
                    stencil.push_back({t, {int8_t(x), int8_t(y), int8_t(z)}});
                }
            }
        }
    }

    Shift original(const Hit& pair) const {
        if (!has_offsets) return {pair.shift[0], pair.shift[1], pair.shift[2]};
        const Shift& i = images[pair.i];
        const Shift& j = images[pair.j];
        return {pair.shift[0] + i[0] - j[0], pair.shift[1] + i[1] - j[1],
                pair.shift[2] + i[2] - j[2]};
    }

    double estimate(double radius) const {
        // Uniform density estimate used only for thread count and buffer hints.
        const auto span = sub(upper, lower);
        constexpr double half_ball = 2.0943951023931953;  // 2 pi / 3
        return (half_ball * positions.size()) *
               (radius / std::max(span.x, radius)) *
               (radius / std::max(span.y, radius)) *
               (radius / std::max(span.z, radius));
    }

    bool can_repeat(double cutoff) const {
        // The triangle inequality rules out a second image if every nonzero
        // lattice vector is longer than two (tolerance-expanded) cutoffs.
        return min_height <= 2. * std::sqrt(cutoff * cutoff + 1.e-12) *
                             (1. + 1.e-12);
    }
};

template<class Func>
void parallel_for(std::size_t n, unsigned workers, Func run) {
    if (workers <= 1) {
        for (std::size_t i = 0; i < n; ++i) run(i);
        return;
    }
    std::atomic<std::size_t> next{0};
    std::vector<std::thread> threads;
    std::vector<std::exception_ptr> errors(workers);
    auto execute = [&](unsigned worker) {
        try {
            for (;;) {
                const auto i = next.fetch_add(1, std::memory_order_relaxed);
                if (i >= n) break;
                run(i);
            }
        } catch (...) {
            errors[worker] = std::current_exception();
            next.store(n, std::memory_order_relaxed);
        }
    };
    try {
        for (unsigned i = 1; i < workers; ++i) threads.emplace_back(execute, i);
    } catch (...) {
        next.store(n, std::memory_order_relaxed);
        for (auto& t : threads) t.join();
        throw;
    }
    execute(0);
    for (auto& t : threads) t.join();
    for (auto& error : errors) if (error) std::rethrow_exception(error);
}

// Dense bins are cheap when most of the box is occupied. For isolated or
// sparse geometries the storage instead scales with the occupied bins.
struct Site {
    Vec3 position;
    int32_t index;
};
using Bin = std::vector<Site>;

struct Cells {
    Vec3 origin;
    double scale;
    BinKey size;
    std::vector<Bin> dense;
    std::unordered_map<BinKey, Bin, BinKeyHash> sparse;

    std::size_t slot(int x, int y, int z) const {
        return (std::size_t(x) * size.y + y) * size.z + z;
    }

    BinKey coordinates(Vec3 p) const {
        return {int(std::floor((p.x - origin.x) * scale)),
                int(std::floor((p.y - origin.y) * scale)),
                int(std::floor((p.z - origin.z) * scale))};
    }

    Cells(const Geometry& geom, double radius) : origin(geom.lower), scale(1. / radius) {
        const Vec3 span = sub(geom.upper, geom.lower);
        const double max_bin = std::numeric_limits<int>::max() - 8.;
        const double width = std::max({span.x, span.y, span.z});
        if (!std::isfinite(width)) throw std::overflow_error("neighbor search extent overflow");
        // A few isolated points can span more than INT_MAX empty bins.
        // Widening the bins keeps all candidates and the same 27-cell stencil.
        if (width * scale > max_bin) scale = max_bin / width;
        size = coordinates(geom.upper);
        ++size.x; ++size.y; ++size.z;
        const auto count = geom.positions.size();
        if (double(size.x) * size.y * size.z <= 4. * count) {
            dense.resize(std::size_t(size.x) * size.y * size.z);
            if (dense.size() < count / 4) {
                const std::size_t estimate = 2 * count / dense.size();
                for (auto& bin : dense) bin.reserve(estimate);
            }
        } else {
            sparse.reserve(count);
        }
        for (std::size_t i = 0; i < count; ++i) {
            const auto p = geom.positions[i];
            const auto b = coordinates(p);
            auto& bin = dense.empty() ? sparse[b] : dense[slot(b.x, b.y, b.z)];
            bin.push_back({p, static_cast<int32_t>(i)});
        }
    }
};

struct Fragment {
    double radius2;
    bool need_distances;
    bool coincident;
    std::vector<Hit> pairs;
    std::vector<double> distances;
    std::size_t start = 0;

    explicit Fragment(const Request& r)
        : radius2(r.strict_cutoff ? std::nextafter(r.cutoff * r.cutoff, -INFINITY)
                                 : r.cutoff * r.cutoff + 1.e-12),
          need_distances(r.distances), coincident(r.coincident) {}

    void record(Hit hit, double d2) {
        if (d2 <= radius2 && (d2 > 1.e-24 || coincident)) {
            pairs.push_back(hit);
            if (need_distances) distances.push_back(std::sqrt(d2));
        }
    }
};

using Block = std::vector<Fragment>;

template<bool Dense, bool Zero, bool Species>
void scan(const Geometry& geom, const Cells& cells, const PairCutoffs& species,
          std::size_t first, std::size_t last, const Image& image,
          double radius, double limit, Block& block) {
    const auto& lo = geom.lower;
    const auto& hi = geom.upper;
    for (std::size_t j = first; j < last; ++j) {
        const auto p = add(geom.positions[j], image.translation);
        if (!Zero && (p.x < lo.x - radius || p.x > hi.x + radius ||
                      p.y < lo.y - radius || p.y > hi.y + radius ||
                      p.z < lo.z - radius || p.z > hi.z + radius)) continue;
        const auto b = cells.coordinates(p);
        const int x1 = std::min(cells.size.x - 1, b.x + 1);
        const int y1 = std::min(cells.size.y - 1, b.y + 1);
        const int z1 = std::min(cells.size.z - 1, b.z + 1);
        // Compact a bounded tile without branching on each candidate's
        // distance. Only hits reach the output loop, sharing one d2 across
        // every requested cutoff. Tile exhaustion never drops a neighbor.
        struct Candidate { double d2; int32_t i; };
        constexpr std::size_t capacity = 128;
        Candidate found[capacity];
        std::size_t hits = 0;
        auto flush = [&] {
            for (std::size_t k = 0; k < hits; ++k) {
                const auto& c = found[k];
                if (Species && !species.accepts(c.i, int(j), c.d2)) continue;
                const Hit hit{c.i, static_cast<int32_t>(j), image.shift};
                for (auto& output : block) output.record(hit, c.d2);
            }
            hits = 0;
        };
        for (int x = std::max(0, b.x - 1); x <= x1; ++x) {
            for (int y = std::max(0, b.y - 1); y <= y1; ++y) {
                for (int z = std::max(0, b.z - 1); z <= z1; ++z) {
                    const Bin* bin;
                    if constexpr (Dense) {
                        bin = &cells.dense[cells.slot(x, y, z)];
                    } else {
                        const auto iter = cells.sparse.find({x, y, z});
                        if (iter == cells.sparse.end()) continue;
                        bin = &iter->second;
                    }
                    for (const auto& site : *bin) {
                        if (Zero && std::size_t(site.index) >= j) break;
                        const Vec3 d = sub(p, site.position);
                        const double d2 = dot(d, d);
                        found[hits] = {d2, site.index};
                        hits += d2 <= limit;
                        if (hits == capacity) flush();
                    }
                }
            }
        }
        flush();
    }
}

// Block boundaries depend on the input, never on the number of workers.
// Prefix offsets let the workers write final arrays directly in a stable
// traversal order, without merging or globally ordering the edge records.
struct Search {
    static constexpr std::size_t block_size = 64;
    std::vector<Block> blocks;
    unsigned threads;
    std::vector<std::size_t> sizes;

    Search(const Geometry& geom, const std::vector<Request>& requests, double cutoff,
           const PairCutoffs& species, int num_threads)
        : blocks((geom.positions.size() + block_size - 1) / block_size), sizes(requests.size()) {
        const auto n = geom.positions.size();
        const double limit = cutoff * cutoff + 1.e-12;
        const double radius = std::sqrt(limit);
        const Cells cells(geom, radius);
        threads = resolve_thread_count(num_threads, blocks.size(), n * geom.estimate(radius));
        parallel_for(blocks.size(), threads, [&](std::size_t index) {
            Block& block = blocks[index];
            block.reserve(requests.size());
            const std::size_t begin = index * block_size;
            const std::size_t end = std::min(begin + block_size, n);
            for (const auto& r : requests) {
                auto& part = block.emplace_back(r);
                const auto reserve = std::size_t(std::min(512., 1.25 * geom.estimate(r.cutoff)) * (end - begin));
                part.pairs.reserve(reserve);
                if (part.need_distances) part.distances.reserve(reserve);
            }
            auto process = [&](auto dense, auto species_table) {
                for (std::size_t k = 0; k < geom.stencil.size(); ++k) {
                    if (k == 0) {
                        scan<dense.value, true, species_table.value>(geom, cells, species,
                            begin, end, geom.stencil[k], radius, limit, block);
                    } else {
                        scan<dense.value, false, species_table.value>(geom, cells, species,
                            begin, end, geom.stencil[k], radius, limit, block);
                    }
                }
            };
            if (cells.dense.empty()) {
                if (species.cutoffs) process(std::false_type{}, std::true_type{});
                else process(std::false_type{}, std::false_type{});
            } else {
                if (species.cutoffs) process(std::true_type{}, std::true_type{});
                else process(std::true_type{}, std::false_type{});
            }
        });
        for (auto& block : blocks) {
            for (std::size_t k = 0; k < block.size(); ++k) {
                auto& part = block[k];
                part.start = sizes[k];
                sizes[k] += part.pairs.size();
            }
        }
    }
};

// The search and immutable half-list cache share the same output code.
// A Source enumerates raw halves in traversal order, independent of threads.
struct Source {
    std::size_t n;
    const double* positions;
    Mat3 cell;
    std::size_t size;
    const Geometry* geometry = nullptr;
    const Search* search = nullptr;
    std::size_t request = 0;
    const int32_t* i = nullptr;
    const int32_t* j = nullptr;
    const int64_t* shifts = nullptr;
    bool compact = true;

    template<class F>
    void each(F visit, bool concurrent = false) const {
        if (search) {
            // Output is mostly streaming writes. Small arrays seldom repay
            // the cost of starting all the search workers a second time.
            constexpr std::size_t edges_per_worker = 32768;
            const auto workers = concurrent ?
                std::min<std::size_t>(search->threads, 1 + size / edges_per_worker) : 1;
            parallel_for(search->blocks.size(), unsigned(workers), [&](std::size_t block) {
                const Fragment& f = search->blocks[block][request];
                for (std::size_t k = 0; k < f.pairs.size(); ++k) {
                    const auto& p = f.pairs[k];
                    visit(f.start + k, p.i, p.j, geometry->original(p),
                          f.distances.empty() ? 0. : f.distances[k]);
                }
            });
        } else {
            for (std::size_t k = 0; k < size; ++k) {
                const auto* t = shifts + 3 * k;
                visit(k, i[k], j[k], Shift{t[0], t[1], t[2]}, 0.);
            }
        }
    }

    // Match the precision of the downstream geometry at a nearest-neighbor
    // boundary. A cap can intentionally rank on FP32 vectors even though
    // the discrete search, and all periodic wrapping, use double precision.
    double distance(int a, int b, const Shift& t, bool single) const {
        const double* x = positions + 3 * std::size_t(a);
        const double* y = positions + 3 * std::size_t(b);
        const Vec3 delta = matmul_row({double(t[0]), double(t[1]), double(t[2])}, cell);
        const Vec3 d{(y[0] - x[0]) + delta.x, (y[1] - x[1]) + delta.y, (y[2] - x[2]) + delta.z};
        if (!single) return norm(d);
        const float dx = float(d.x), dy = float(d.y), dz = float(d.z);
        return std::sqrt(dx * dx + dy * dy + dz * dz);
    }
};

struct RankedEdge {
    double rank;
    double distance;
    std::size_t row;
    int32_t neighbor;
    bool reverse;
    Shift shift;

    bool operator<(const RankedEdge& other) const {
        // Match the old tie rule without globally ordering any candidates.
        return std::tie(rank, reverse, neighbor, shift) <
               std::tie(other.rank, other.reverse, other.neighbor, other.shift);
    }
};

struct Rows {
    std::vector<int64_t> ptr;
    std::vector<bool> over;
    std::size_t size;

    Rows(const Source& src, const Request& req) : size(src.size * (req.directed ? 2 : 1)) {
        if (!req.csr && !req.cap) return;
        ptr.resize(src.n + 1);
        src.each([&](std::size_t, int i, int j, Shift, double) {
            if (req.directed) {
                ++ptr[i + 1]; ++ptr[j + 1];
            } else {
                ++ptr[std::min(i, j) + 1];
            }
        });
        for (std::size_t i = 0; i < src.n; ++i) {
            if (req.cap && ptr[i + 1] > req.cap) {
                if (over.empty()) over.resize(src.n);
                over[i] = true;
                ptr[i + 1] = req.cap;
            }
            ptr[i + 1] += ptr[i];
        }
        size = ptr.back();
        if (over.empty() && !req.csr) ptr.clear();
    }
};

template<typename ShiftWord>
struct Output {
    int32_t* edges = nullptr;
    ShiftWord* shifts = nullptr;
    int32_t* pair_ids = nullptr;
    int32_t* unique = nullptr;
    int64_t* row_ptr = nullptr;
    double* distances = nullptr;
    int64_t* order = nullptr;

    void set(std::size_t index, int i, int j, const Shift& t, bool reverse,
             double distance, std::size_t original) const {
        edges[2 * index] = i;
        edges[2 * index + 1] = j;
        for (int k = 0; k < 3; ++k) shifts[3 * index + k] = reverse ? -t[k] : t[k];
        if (distances) distances[index] = distance;
        if (order) order[index] = static_cast<int64_t>(original);
    }

    void write(const Source& src, const Request& req, const Rows& rows) const {
        if (rows.ptr.empty()) {
            src.each([&](std::size_t k, int i, int j, const Shift& t, double distance) {
                if (!req.directed && i > j) {
                    set(k, j, i, t, true, distance, k);
                } else {
                    set(k, i, j, t, false, distance, k);
                    if (req.directed) set(k + src.size, j, i, t, true, distance, k + src.size);
                }
            }, src.size >= 20000);
            return;
        }

        if (row_ptr) std::copy(rows.ptr.begin(), rows.ptr.end(), row_ptr);
        // Reserve a bounded heap only for rows which actually exceed a cap.
        std::vector<std::vector<RankedEdge>> heaps(rows.over.size());
        std::vector<int64_t> cursor(rows.ptr);
        auto emit = [&](std::size_t k, int center, int neighbor, const Shift& shift, bool reverse,
                        double distance, double rank) {
            if (rows.over.empty() || !rows.over[center]) {
                set(cursor[center]++, center, neighbor, shift, reverse, distance, k);
                return;
            }
            auto& heap = heaps[center];
            RankedEdge candidate{rank, distance, k, neighbor, reverse, shift};
            if (heap.empty()) heap.reserve(req.cap);
            if (heap.size() == std::size_t(req.cap)) {
                if (!(candidate < heap.front())) return;
                std::pop_heap(heap.begin(), heap.end());
                heap.back() = candidate;
            } else {
                heap.push_back(candidate);
            }
            std::push_heap(heap.begin(), heap.end());
        };
        // Insert original halves before reverses, matching a stable scatter
        // into CSR rows while avoiding a separate full directed edge array.
        if (!rows.over.empty()) {
            src.each([&](std::size_t k, int i, int j, const Shift& t, double distance) {
                const double rank = rows.over[i] || rows.over[j]
                    ? src.distance(i, j, t, req.float_ranking) : 0.;
                emit(k, i, j, t, false, distance, rank);
                emit(k + src.size, j, i, t, true, distance, rank);
            });
        } else {
            for (int pass = 0; pass < (req.directed ? 2 : 1); ++pass) {
                src.each([&](std::size_t k, int i, int j, const Shift& t, double distance) {
                    const bool reverse = req.directed ? pass != 0 : i > j;
                    const int center = reverse ? j : i;
                    emit(k + pass * src.size, center, reverse ? i : j, t, reverse, distance, 0.);
                });
            }
        }
        for (std::size_t i = 0; i < heaps.size(); ++i) {
            for (const auto& h : heaps[i]) {
                set(cursor[i]++, int(i), h.neighbor, h.shift, h.reverse, h.distance, h.row);
            }
        }
    }
};

// Preserve orientations and arbitrary edge order. Allocate the inverse map
// in O(E) memory, including for very sparse externally supplied atom labels.
std::size_t group_pairs(const int32_t* edges, std::size_t n, std::size_t e,
                        int32_t* pair_ids, int32_t* unique, bool canonical) {
    int32_t total = 0;
    auto append = [&](int i, int j) {
        unique[2 * std::size_t(total)] = i;
        unique[2 * std::size_t(total) + 1] = j;
        return total++;
    };
    if (n > e) {
        std::unordered_map<uint64_t, int32_t> groups;
        groups.reserve(e);
        for (std::size_t k = 0; k < e; ++k) {
            const int i = edges[2 * k], j = edges[2 * k + 1];
            auto inserted = groups.try_emplace(uint64_t(i) * n + j, total);
            if (inserted.second) append(i, j);
            pair_ids[k] = inserted.first->second;
        }
        return total;
    }
    const auto possible = uint64_t(n) * (n + 1) / 2;
    if (canonical && possible <= e) {
        // A packed triangular lookup fits in the edge-sized scratch budget.
        std::vector<int32_t> next(possible, -1);
        for (std::size_t k = 0; k < e; ++k) {
            const int i = edges[2 * k], j = edges[2 * k + 1];
            auto& group = next[uint64_t(j) * (j + 1) / 2 + i];
            // A duplicate only touches the next unused slot, which is either
            // overwritten on the next insertion or discarded at resize.
            unique[2 * std::size_t(total)] = i;
            unique[2 * std::size_t(total) + 1] = j;
            const bool first = group < 0;
            group = first ? total : group;
            total += first;
            pair_ids[k] = group;
        }
        return total;
    }
    // The row-local lookup is reused for each source. Walking the linked
    // list of input records also works when this list isn't in CSR form.
    std::vector<int32_t> head(n, -1), lookup(n, -1), next(e);
    for (std::size_t k = e; k > 0; --k) {
        const int i = edges[2 * (k - 1)];
        next[k - 1] = head[i];
        head[i] = int32_t(k - 1);
    }
    for (std::size_t i = 0; i < n; ++i) {
        const int32_t start = total;
        for (int32_t k = head[i]; k >= 0; k = next[k]) {
            const int j = edges[2 * std::size_t(k) + 1];
            if (lookup[j] < start) lookup[j] = append(int(i), j);
            pair_ids[k] = lookup[j];
        }
    }
    return total;
}

}  // namespace
