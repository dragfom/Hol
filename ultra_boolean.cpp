// ultra_boolean.cpp
// Single-File C++20 Engine: Plane-Based Int256 Local BSP + Kleene 3-Valued Sparse Octree
// Compiles BOTH as:
//   1) WebAssembly (Emscripten): em++ ultra_boolean.cpp -o dist/ultra_boolean.js ...
//   2) Native Stress Test:       g++ -std=c++20 -O3 -fno-fast-math -ffp-contract=off -DRUN_STRESS_TEST ultra_boolean.cpp -o stress_test

#include <cstdint>
#include <cmath>
#include <cstring>
#include <vector>
#include <array>
#include <algorithm>
#include <unordered_map>
#include <numeric>
#include <limits>

#ifdef __EMSCRIPTEN__
#include <emscripten/emscripten.h>
#define WASM_EXPORT extern "C" EMSCRIPTEN_KEEPALIVE
#else
#define WASM_EXPORT extern "C"
#endif

namespace ultra_bool {

// ============================================================================
// SECTION 1: PORTABLE FIXED-WIDTH Int128 & Int256 (Pure uint64_t / WASM i64)
// ============================================================================

inline constexpr uint64_t add_u64_c(uint64_t a, uint64_t b, uint64_t& carry) noexcept {
    uint64_t s1 = a + b;
    uint64_t c1 = (s1 < a) ? 1ULL : 0ULL;
    uint64_t s2 = s1 + carry;
    uint64_t c2 = (s2 < s1) ? 1ULL : 0ULL;
    carry = c1 + c2;
    return s2;
}

inline constexpr void mul_u64_u64(uint64_t a, uint64_t b, uint64_t& hi, uint64_t& lo) noexcept {
    uint64_t a0 = a & 0xFFFFFFFFULL, a1 = a >> 32;
    uint64_t b0 = b & 0xFFFFFFFFULL, b1 = b >> 32;
    uint64_t p00 = a0 * b0;
    uint64_t p01 = a0 * b1;
    uint64_t p10 = a1 * b0;
    uint64_t p11 = a1 * b1;
    uint64_t mid = (p00 >> 32) + (p01 & 0xFFFFFFFFULL) + (p10 & 0xFFFFFFFFULL);
    lo = (p00 & 0xFFFFFFFFULL) | (mid << 32);
    hi = p11 + (p01 >> 32) + (p10 >> 32) + (mid >> 32);
}

inline constexpr uint64_t abs_i64_to_u64(int64_t v) noexcept {
    return (v < 0) ? (0ULL - static_cast<uint64_t>(v)) : static_cast<uint64_t>(v);
}

struct Int128 {
    uint64_t lo = 0;
    uint64_t hi = 0;

    static constexpr Int128 zero() noexcept { return {0ULL, 0ULL}; }

    static constexpr Int128 from_i64(int64_t v) noexcept {
        return {static_cast<uint64_t>(v), (v < 0) ? ~0ULL : 0ULL};
    }

    constexpr bool is_zero() const noexcept { return (lo | hi) == 0ULL; }
    constexpr bool is_neg()  const noexcept { return (hi >> 63) != 0ULL; }
    constexpr int  sign()    const noexcept { return is_zero() ? 0 : (is_neg() ? -1 : 1); }

    constexpr bool operator==(const Int128& o) const noexcept { return lo == o.lo && hi == o.hi; }
};

inline constexpr Int128 operator+(const Int128& a, const Int128& b) noexcept {
    uint64_t c = 0;
    uint64_t r0 = add_u64_c(a.lo, b.lo, c);
    uint64_t r1 = add_u64_c(a.hi, b.hi, c);
    return {r0, r1};
}

inline constexpr Int128 operator-(const Int128& a) noexcept {
    uint64_t c = 1;
    uint64_t r0 = add_u64_c(~a.lo, 0ULL, c);
    uint64_t r1 = add_u64_c(~a.hi, 0ULL, c);
    return {r0, r1};
}

inline constexpr Int128 operator-(const Int128& a, const Int128& b) noexcept {
    return a + (-b);
}

inline constexpr Int128 mul_i64_i64(int64_t a, int64_t b) noexcept {
    bool neg = (a < 0) ^ (b < 0);
    uint64_t hi = 0, lo = 0;
    mul_u64_u64(abs_i64_to_u64(a), abs_i64_to_u64(b), hi, lo);
    Int128 r{lo, hi};
    return neg ? -r : r;
}

inline double to_double(const Int128& a) noexcept {
    bool neg = a.is_neg();
    Int128 u = neg ? -a : a;
    constexpr double P64 = 18446744073709551616.0;
    double val = static_cast<double>(u.lo) + static_cast<double>(u.hi) * P64;
    return neg ? -val : val;
}

struct alignas(16) Int256 {
    uint64_t w[4] = {0, 0, 0, 0};

    static constexpr Int256 zero() noexcept { return {{0, 0, 0, 0}}; }

    static constexpr Int256 from_i128(const Int128& v) noexcept {
        uint64_t ext = v.is_neg() ? ~0ULL : 0ULL;
        return {{v.lo, v.hi, ext, ext}};
    }

    constexpr bool is_zero() const noexcept { return (w[0] | w[1] | w[2] | w[3]) == 0ULL; }
    constexpr bool is_neg()  const noexcept { return (w[3] >> 63) != 0ULL; }
    constexpr int  sign()    const noexcept { return is_zero() ? 0 : (is_neg() ? -1 : 1); }
};

inline constexpr Int256 operator+(const Int256& a, const Int256& b) noexcept {
    Int256 r{};
    uint64_t c = 0;
    for (int i = 0; i < 4; ++i) r.w[i] = add_u64_c(a.w[i], b.w[i], c);
    return r;
}

inline constexpr Int256 operator-(const Int256& a) noexcept {
    Int256 r{};
    uint64_t c = 1;
    for (int i = 0; i < 4; ++i) r.w[i] = add_u64_c(~a.w[i], 0ULL, c);
    return r;
}

inline constexpr Int256 operator-(const Int256& a, const Int256& b) noexcept {
    return a + (-b);
}

inline constexpr Int256 mul_i128_i128(const Int128& a, const Int128& b) noexcept {
    bool neg = a.is_neg() ^ b.is_neg();
    Int128 ua = a.is_neg() ? -a : a;
    Int128 ub = b.is_neg() ? -b : b;

    uint64_t r[4] = {0, 0, 0, 0};
    auto add_at = [&](int idx, uint64_t lo, uint64_t hi) {
        uint64_t c = 0;
        r[idx] = add_u64_c(r[idx], lo, c);
        if (idx + 1 < 4) r[idx + 1] = add_u64_c(r[idx + 1], hi, c);
        for (int k = idx + 2; k < 4 && c; ++k) r[k] = add_u64_c(r[k], 0ULL, c);
    };

    uint64_t lo = 0, hi = 0;
    mul_u64_u64(ua.lo, ub.lo, hi, lo); add_at(0, lo, hi);
    mul_u64_u64(ua.lo, ub.hi, hi, lo); add_at(1, lo, hi);
    mul_u64_u64(ua.hi, ub.lo, hi, lo); add_at(1, lo, hi);
    mul_u64_u64(ua.hi, ub.hi, hi, lo); add_at(2, lo, hi);

    Int256 res{{r[0], r[1], r[2], r[3]}};
    return neg ? -res : res;
}

inline constexpr Int256 mul_i256_i128(const Int256& a, const Int128& b) noexcept {
    bool neg = a.is_neg() ^ b.is_neg();
    Int256 ua = a.is_neg() ? -a : a;
    Int128 ub = b.is_neg() ? -b : b;

    uint64_t r[4] = {0, 0, 0, 0};
    auto add_at = [&](int idx, uint64_t lo, uint64_t hi) {
        uint64_t c = 0;
        r[idx] = add_u64_c(r[idx], lo, c);
        if (idx + 1 < 4) r[idx + 1] = add_u64_c(r[idx + 1], hi, c);
        for (int k = idx + 2; k < 4 && c; ++k) r[k] = add_u64_c(r[k], 0ULL, c);
    };

    uint64_t lo = 0, hi = 0;
    for (int i = 0; i < 4; ++i) {
        if (ua.w[i] == 0ULL) continue;
        mul_u64_u64(ua.w[i], ub.lo, hi, lo);
        add_at(i, lo, hi);
        if (ub.hi != 0ULL && i + 1 < 4) {
            mul_u64_u64(ua.w[i], ub.hi, hi, lo);
            add_at(i + 1, lo, hi);
        }
    }
    Int256 res{{r[0], r[1], r[2], r[3]}};
    return neg ? -res : res;
}

inline double to_double(const Int256& a) noexcept {
    bool neg = a.is_neg();
    Int256 u = neg ? -a : a;
    constexpr double P64  = 18446744073709551616.0;
    constexpr double P128 = P64 * P64;
    constexpr double P192 = P128 * P64;
    double val = static_cast<double>(u.w[0])
               + static_cast<double>(u.w[1]) * P64
               + static_cast<double>(u.w[2]) * P128
               + static_cast<double>(u.w[3]) * P192;
    return neg ? -val : val;
}

// ============================================================================
// SECTION 2: 26-BIT PLANE ALGEBRA, CANONICAL POOL & EXACT 3-WAY PREDICATES
// ============================================================================

struct Vec3i26 { int32_t x, y, z; };
struct Vec3d   { double  x, y, z; };

struct ExactPlane {
    int64_t  nx = 0, ny = 0, nz = 0;
    Int128   d{};
    double   fnx = 0, fny = 0, fnz = 0, fd = 0;
    uint32_t id = 0;
    uint8_t  dominant_axis = 0;
    int8_t   dominant_sign = 1;
    bool     is_wall = false;
};

struct PlaneKey {
    int64_t nx, ny, nz;
    Int128  d;
    bool operator==(const PlaneKey& o) const noexcept {
        return nx == o.nx && ny == o.ny && nz == o.nz && d == o.d;
    }
};

struct PlaneKeyHash {
    size_t operator()(const PlaneKey& k) const noexcept {
        uint64_t h = static_cast<uint64_t>(k.nx) * 0x9E3779B97F4A7C15ULL;
        h ^= static_cast<uint64_t>(k.ny) * 0xBF58476D1CE4E5B9ULL + (h << 6) + (h >> 2);
        h ^= static_cast<uint64_t>(k.nz) * 0x94D049BB133111EBULL + (h << 6) + (h >> 2);
        h ^= k.d.lo ^ (k.d.hi * 0xD6E8FEB86659FD93ULL);
        return static_cast<size_t>(h);
    }
};

struct Vec3i128 { Int128 x, y, z; };

inline Vec3i128 cross_exact(const ExactPlane& a, const ExactPlane& b) noexcept {
    return {
        mul_i64_i64(a.ny, b.nz) - mul_i64_i64(a.nz, b.ny),
        mul_i64_i64(a.nz, b.nx) - mul_i64_i64(a.nx, b.nz),
        mul_i64_i64(a.nx, b.ny) - mul_i64_i64(a.ny, b.nx)
    };
}

inline Int128 eval_plane_at_input_exact(const ExactPlane& p, const Vec3i26& v) noexcept {
    return mul_i64_i64(p.nx, v.x) + mul_i64_i64(p.ny, v.y) + mul_i64_i64(p.nz, v.z) + p.d;
}

enum class VKind : uint8_t { INPUT = 0, EDGE_PLANE = 1, THREE_PLANE = 2 };

struct DualVertex {
    VKind    kind = VKind::INPUT;
    uint32_t a = 0, b = 0, c = 0;

    static DualVertex make_input(uint32_t vid) noexcept {
        return {VKind::INPUT, vid, 0, 0};
    }
    static DualVertex make_edge_plane(uint32_t va, uint32_t vb, uint32_t pid) noexcept {
        if (va > vb) std::swap(va, vb);
        return {VKind::EDGE_PLANE, va, vb, pid};
    }
    static DualVertex make_three_plane(uint32_t p0, uint32_t p1, uint32_t p2) noexcept {
        if (p0 > p1) std::swap(p0, p1);
        if (p1 > p2) std::swap(p1, p2);
        if (p0 > p1) std::swap(p0, p1);
        return {VKind::THREE_PLANE, p0, p1, p2};
    }

    bool operator==(const DualVertex& o) const noexcept {
        return kind == o.kind && a == o.a && b == o.b && c == o.c;
    }
};

struct InputTri {
    uint32_t v0, v1, v2;
    uint32_t support_plane;
    uint16_t mesh_id;
    int8_t   normal_sign;
    int32_t  minx, miny, minz, maxx, maxy, maxz;
};

struct EngineContext {
    std::vector<Vec3i26>    input_verts;
    std::vector<ExactPlane> planes;
    std::unordered_map<PlaneKey, uint32_t, PlaneKeyHash> plane_map;

    double center_x = 0, center_y = 0, center_z = 0;
    double scale = 1.0;

    uint32_t intern_plane(int64_t nx, int64_t ny, int64_t nz, const Vec3i26& ref_pt,
                          bool is_wall, int8_t& out_sign) {
        if (nx == 0 && ny == 0 && nz == 0) { out_sign = 0; return UINT32_MAX; }
        out_sign = 1;
        if (nx < 0 || (nx == 0 && ny < 0) || (nx == 0 && ny == 0 && nz < 0)) {
            nx = -nx; ny = -ny; nz = -nz;
            out_sign = -1;
        }
        uint64_t g = std::gcd(abs_i64_to_u64(nx), std::gcd(abs_i64_to_u64(ny), abs_i64_to_u64(nz)));
        if (g > 1ULL) {
            nx /= static_cast<int64_t>(g);
            ny /= static_cast<int64_t>(g);
            nz /= static_cast<int64_t>(g);
        }
        Int128 d = -(mul_i64_i64(nx, ref_pt.x) + mul_i64_i64(ny, ref_pt.y) + mul_i64_i64(nz, ref_pt.z));
        PlaneKey key{nx, ny, nz, d};
        auto it = plane_map.find(key);
        if (it != plane_map.end()) {
            if (is_wall) planes[it->second].is_wall = true;
            return it->second;
        }
        uint32_t pid = static_cast<uint32_t>(planes.size());
        ExactPlane p{};
        p.nx = nx; p.ny = ny; p.nz = nz; p.d = d;
        p.fnx = static_cast<double>(nx);
        p.fny = static_cast<double>(ny);
        p.fnz = static_cast<double>(nz);
        p.fd  = to_double(d);
        p.id  = pid;
        p.is_wall = is_wall;
        uint64_t ax = abs_i64_to_u64(nx), ay = abs_i64_to_u64(ny), az = abs_i64_to_u64(nz);
        if (ax >= ay && ax >= az)      { p.dominant_axis = 0; p.dominant_sign = (nx > 0) ? 1 : -1; }
        else if (ay >= ax && ay >= az) { p.dominant_axis = 1; p.dominant_sign = (ny > 0) ? 1 : -1; }
        else                           { p.dominant_axis = 2; p.dominant_sign = (nz > 0) ? 1 : -1; }
        planes.push_back(p);
        plane_map.emplace(key, pid);
        return pid;
    }

    uint32_t intern_axis_wall(int axis, int32_t coord) {
        int8_t dummy = 1;
        if (axis == 0) return intern_plane(1, 0, 0, {coord, 0, 0}, true, dummy);
        if (axis == 1) return intern_plane(0, 1, 0, {0, coord, 0}, true, dummy);
        return intern_plane(0, 0, 1, {0, 0, coord}, true, dummy);
    }
};

// EXACT 3-WAY SIDE-OF-PLANE PREDICATE: returns +1 (front), 0 (EXACTLY ON), -1 (back)
// Never creates zero-area slivers or parallel-plane THREE_PLANE intersections!
inline int orient_dual_vertex_vs_plane_exact(const EngineContext& ctx,
                                             const DualVertex& v,
                                             uint32_t cut_pid) noexcept {
    const ExactPlane& p4 = ctx.planes[cut_pid];

    if (v.kind == VKind::INPUT) {
        const Vec3i26& pt = ctx.input_verts[v.a];
        double fv = p4.fnx * pt.x + p4.fny * pt.y + p4.fnz * pt.z + p4.fd;
        double mv = std::fabs(p4.fnx * pt.x) + std::fabs(p4.fny * pt.y)
                  + std::fabs(p4.fnz * pt.z) + std::fabs(p4.fd);
        if (std::fabs(fv) > 16.0 * 1.1102230246251565e-16 * mv) {
            return (fv > 0.0) ? 1 : -1;
        }
        return eval_plane_at_input_exact(p4, pt).sign();
    }

    if (v.kind == VKind::EDGE_PLANE) {
        if (v.c == cut_pid) return 0;
        const Vec3i26& va = ctx.input_verts[v.a];
        const Vec3i26& vb = ctx.input_verts[v.b];
        const ExactPlane& p1 = ctx.planes[v.c];

        Int128 ha = eval_plane_at_input_exact(p1, va);
        Int128 hb = eval_plane_at_input_exact(p1, vb);
        Int128 w  = ha - hb;
        int sw = w.sign();

        Int256 X = mul_i128_i128(ha, Int128::from_i64(vb.x)) - mul_i128_i128(hb, Int128::from_i64(va.x));
        Int256 Y = mul_i128_i128(ha, Int128::from_i64(vb.y)) - mul_i128_i128(hb, Int128::from_i64(va.y));
        Int256 Z = mul_i128_i128(ha, Int128::from_i64(vb.z)) - mul_i128_i128(hb, Int128::from_i64(va.z));

        Int256 N = mul_i256_i128(X, Int128::from_i64(p4.nx))
                 + mul_i256_i128(Y, Int128::from_i64(p4.ny))
                 + mul_i256_i128(Z, Int128::from_i64(p4.nz))
                 + mul_i128_i128(w, p4.d);
        return N.sign() * sw;
    }

    if (v.a == cut_pid || v.b == cut_pid || v.c == cut_pid) return 0;
    const ExactPlane& p1 = ctx.planes[v.a];
    const ExactPlane& p2 = ctx.planes[v.b];
    const ExactPlane& p3 = ctx.planes[v.c];

    constexpr double ERR_MULT = 64.0 * 1.1102230246251565e-16;
    double c23x = p2.fny * p3.fnz - p2.fnz * p3.fny;
    double c23y = p2.fnz * p3.fnx - p2.fnx * p3.fnz;
    double c23z = p2.fnx * p3.fny - p2.fny * p3.fnx;

    double ac23x = std::fabs(p2.fny * p3.fnz) + std::fabs(p2.fnz * p3.fny);
    double ac23y = std::fabs(p2.fnz * p3.fnx) + std::fabs(p2.fnx * p3.fnz);
    double ac23z = std::fabs(p2.fnx * p3.fny) + std::fabs(p2.fny * p3.fnx);

    double fw = p1.fnx * c23x + p1.fny * c23y + p1.fnz * c23z;
    double mw = std::fabs(p1.fnx) * ac23x + std::fabs(p1.fny) * ac23y + std::fabs(p1.fnz) * ac23z;

    if (std::fabs(fw) > ERR_MULT * mw) {
        double c31x = p3.fny * p1.fnz - p3.fnz * p1.fny;
        double c31y = p3.fnz * p1.fnx - p3.fnx * p1.fnz;
        double c31z = p3.fnx * p1.fny - p3.fny * p1.fnx;
        double c12x = p1.fny * p2.fnz - p1.fnz * p2.fny;
        double c12y = p1.fnz * p2.fnx - p1.fnx * p2.fnz;
        double c12z = p1.fnx * p2.fny - p1.fny * p2.fnx;

        double fx = -(p1.fd * c23x + p2.fd * c31x + p3.fd * c12x);
        double fy = -(p1.fd * c23y + p2.fd * c31y + p3.fd * c12y);
        double fz = -(p1.fd * c23z + p2.fd * c31z + p3.fd * c12z);
        double fN = p4.fnx * fx + p4.fny * fy + p4.fnz * fz + p4.fd * fw;

        double ac31x = std::fabs(p3.fny * p1.fnz) + std::fabs(p3.fnz * p1.fny);
        double ac31y = std::fabs(p3.fnz * p1.fnx) + std::fabs(p3.fnx * p1.fnz);
        double ac31z = std::fabs(p3.fnx * p1.fny) + std::fabs(p3.fny * p1.fnx);
        double ac12x = std::fabs(p1.fny * p2.fnz) + std::fabs(p1.fnz * p2.fny);
        double ac12y = std::fabs(p1.fnz * p2.fnx) + std::fabs(p1.fnx * p2.fnz);
        double ac12z = std::fabs(p1.fnx * p2.fny) + std::fabs(p1.fny * p2.fnx);

        double ad1 = std::fabs(p1.fd), ad2 = std::fabs(p2.fd), ad3 = std::fabs(p3.fd);
        double mx = ad1 * ac23x + ad2 * ac31x + ad3 * ac12x;
        double my = ad1 * ac23y + ad2 * ac31y + ad3 * ac12y;
        double mz = ad1 * ac23z + ad2 * ac31z + ad3 * ac12z;
        double mN = std::fabs(p4.fnx) * mx + std::fabs(p4.fny) * my
                  + std::fabs(p4.fnz) * mz + std::fabs(p4.fd) * mw;

        if (std::fabs(fN) > ERR_MULT * mN) {
            return ((fN > 0.0) == (fw > 0.0)) ? 1 : -1;
        }
    }

    Vec3i128 e23 = cross_exact(p2, p3);
    Vec3i128 e31 = cross_exact(p3, p1);
    Vec3i128 e12 = cross_exact(p1, p2);

    Int256 w = mul_i128_i128(Int128::from_i64(p1.nx), e23.x)
             + mul_i128_i128(Int128::from_i64(p1.ny), e23.y)
             + mul_i128_i128(Int128::from_i64(p1.nz), e23.z);
    int sw = w.sign();

    Int256 X = -(mul_i128_i128(p1.d, e23.x) + mul_i128_i128(p2.d, e31.x) + mul_i128_i128(p3.d, e12.x));
    Int256 Y = -(mul_i128_i128(p1.d, e23.y) + mul_i128_i128(p2.d, e31.y) + mul_i128_i128(p3.d, e12.y));
    Int256 Z = -(mul_i128_i128(p1.d, e23.z) + mul_i128_i128(p2.d, e31.z) + mul_i128_i128(p3.d, e12.z));

    Int256 N = mul_i256_i128(X, Int128::from_i64(p4.nx))
             + mul_i256_i128(Y, Int128::from_i64(p4.ny))
             + mul_i256_i128(Z, Int128::from_i64(p4.nz))
             + mul_i256_i128(w, p4.d);

    return N.sign() * sw;
}

inline Vec3d eval_dual_vertex_qspace(const EngineContext& ctx, const DualVertex& v) noexcept {
    if (v.kind == VKind::INPUT) {
        const Vec3i26& pt = ctx.input_verts[v.a];
        return {static_cast<double>(pt.x), static_cast<double>(pt.y), static_cast<double>(pt.z)};
    }
    if (v.kind == VKind::EDGE_PLANE) {
        const Vec3i26& va = ctx.input_verts[v.a];
        const Vec3i26& vb = ctx.input_verts[v.b];
        const ExactPlane& p1 = ctx.planes[v.c];
        Int128 ha = eval_plane_at_input_exact(p1, va);
        Int128 hb = eval_plane_at_input_exact(p1, vb);
        double t = to_double(ha) / to_double(ha - hb);
        return {
            va.x + t * (double(vb.x) - va.x),
            va.y + t * (double(vb.y) - va.y),
            va.z + t * (double(vb.z) - va.z)
        };
    }
    const ExactPlane& p1 = ctx.planes[v.a];
    const ExactPlane& p2 = ctx.planes[v.b];
    const ExactPlane& p3 = ctx.planes[v.c];
    Vec3i128 e23 = cross_exact(p2, p3);
    Vec3i128 e31 = cross_exact(p3, p1);
    Vec3i128 e12 = cross_exact(p1, p2);
    Int256 w = mul_i128_i128(Int128::from_i64(p1.nx), e23.x)
             + mul_i128_i128(Int128::from_i64(p1.ny), e23.y)
             + mul_i128_i128(Int128::from_i64(p1.nz), e23.z);
    Int256 X = -(mul_i128_i128(p1.d, e23.x) + mul_i128_i128(p2.d, e31.x) + mul_i128_i128(p3.d, e12.x));
    Int256 Y = -(mul_i128_i128(p1.d, e23.y) + mul_i128_i128(p2.d, e31.y) + mul_i128_i128(p3.d, e12.y));
    Int256 Z = -(mul_i128_i128(p1.d, e23.z) + mul_i128_i128(p2.d, e31.z) + mul_i128_i128(p3.d, e12.z));
    double inv_w = 1.0 / to_double(w);
    return {to_double(X) * inv_w, to_double(Y) * inv_w, to_double(Z) * inv_w};
}

// ============================================================================
// SECTION 3: DUAL POLYGON (3-WAY EXACT CLIPPER) & LOCAL BSP BUILDER
// ============================================================================

struct DualEdge {
    bool     is_input_edge = true;
    uint32_t a = 0;
    uint32_t b = 0;
};

struct DualPolygon {
    static constexpr uint8_t MAX_V = 64;
    uint32_t   support_plane = 0;
    uint16_t   mesh_id = 0;
    int8_t     normal_sign = 1;
    uint8_t    v_count = 0;
    DualVertex verts[MAX_V];
    DualEdge   edges[MAX_V];

    static DualPolygon from_input_tri(const InputTri& t) noexcept {
        DualPolygon p{};
        p.support_plane = t.support_plane;
        p.mesh_id       = t.mesh_id;
        p.normal_sign   = t.normal_sign;
        p.v_count       = 3;
        p.verts[0] = DualVertex::make_input(t.v0);
        p.verts[1] = DualVertex::make_input(t.v1);
        p.verts[2] = DualVertex::make_input(t.v2);
        p.edges[0] = {true, t.v0, t.v1};
        p.edges[1] = {true, t.v1, t.v2};
        p.edges[2] = {true, t.v2, t.v0};
        return p;
    }
};

// Exact 3-Way Sutherland-Hodgman Split: ONLY creates intersections on strict +1/-1 crossings!
inline void split_dual_polygon(const EngineContext& ctx,
                               const DualPolygon& poly,
                               uint32_t cut_pid,
                               DualPolygon& front_out, bool& has_front,
                               DualPolygon& back_out,  bool& has_back) noexcept {
    int8_t side[DualPolygon::MAX_V];
    int pos_cnt = 0, neg_cnt = 0;

    for (uint8_t i = 0; i < poly.v_count; ++i) {
        int s = orient_dual_vertex_vs_plane_exact(ctx, poly.verts[i], cut_pid);
        side[i] = static_cast<int8_t>(s);
        pos_cnt += (s > 0);
        neg_cnt += (s < 0);
    }

    if (neg_cnt == 0 && pos_cnt == 0) { has_front = false; has_back = false; return; }
    if (neg_cnt == 0) { front_out = poly; has_front = true;  has_back = false; return; }
    if (pos_cnt == 0) { back_out  = poly; has_front = false; has_back = true;  return; }

    front_out.support_plane = back_out.support_plane = poly.support_plane;
    front_out.mesh_id       = back_out.mesh_id       = poly.mesh_id;
    front_out.normal_sign   = back_out.normal_sign   = poly.normal_sign;
    front_out.v_count = back_out.v_count = 0;

    auto push_v = [](DualPolygon& dst, const DualVertex& v, const DualEdge& e) {
        if (dst.v_count < DualPolygon::MAX_V) {
            dst.verts[dst.v_count] = v;
            dst.edges[dst.v_count] = e;
            dst.v_count++;
        }
    };

    DualEdge cut_edge{false, cut_pid, 0};

    for (uint8_t i = 0; i < poly.v_count; ++i) {
        uint8_t nxt = (i + 1 == poly.v_count) ? 0 : (i + 1);
        int8_t s0 = side[i], s1 = side[nxt];
        const DualEdge& ep = poly.edges[i];

        if (s0 > 0) {
            push_v(front_out, poly.verts[i], ep);
            if (s1 < 0) {
                DualVertex iv = ep.is_input_edge
                    ? DualVertex::make_edge_plane(ep.a, ep.b, cut_pid)
                    : DualVertex::make_three_plane(poly.support_plane, ep.a, cut_pid);
                push_v(front_out, iv, cut_edge);
                push_v(back_out,  iv, ep);
            }
        } else if (s0 < 0) {
            push_v(back_out, poly.verts[i], ep);
            if (s1 > 0) {
                DualVertex iv = ep.is_input_edge
                    ? DualVertex::make_edge_plane(ep.a, ep.b, cut_pid)
                    : DualVertex::make_three_plane(poly.support_plane, ep.a, cut_pid);
                push_v(back_out,  iv, cut_edge);
                push_v(front_out, iv, ep);
            }
        } else {
            // s0 == 0: vertex lies EXACTLY ON cut_pid -> shared cleanly by BOTH sides!
            // Outgoing edge goes to front if s1 > 0, to back if s1 < 0, or along cut_pid if s1 == 0
            if (s1 > 0) {
                push_v(front_out, poly.verts[i], ep);
                push_v(back_out,  poly.verts[i], cut_edge);
            } else if (s1 < 0) {
                push_v(front_out, poly.verts[i], cut_edge);
                push_v(back_out,  poly.verts[i], ep);
            } else {
                push_v(front_out, poly.verts[i], cut_edge);
                push_v(back_out,  poly.verts[i], cut_edge);
            }
        }
    }
    has_front = (front_out.v_count >= 3);
    has_back  = (back_out.v_count  >= 3);
}

inline bool clip_polygon_to_cell(const EngineContext& ctx,
                                 DualPolygon& poly,
                                 const uint32_t wall_pids[6]) noexcept {
    const bool want_front[6] = {true, false, true, false, true, false};
    for (int w = 0; w < 6; ++w) {
        if (poly.support_plane == wall_pids[w]) {
            if (!want_front[w]) return false;
            continue;
        }
        DualPolygon fp, bp;
        bool hf = false, hb = false;
        split_dual_polygon(ctx, poly, wall_pids[w], fp, hf, bp, hb);
        if (want_front[w]) {
            if (!hf) return false;
            poly = fp;
        } else {
            if (!hb) return false;
            poly = bp;
        }
    }
    return poly.v_count >= 3;
}

struct LocalBSPNode {
    uint32_t plane_id = 0;
    int32_t  front = -1;
    int32_t  back  = -1;
};

struct LocalBSPTree {
    std::vector<LocalBSPNode> nodes;

    int32_t build(const EngineContext& ctx, const std::vector<DualPolygon>& polys) {
        if (polys.empty()) return -1;

        std::vector<uint32_t> unique_planes;
        unique_planes.reserve(polys.size());
        for (const auto& p : polys) unique_planes.push_back(p.support_plane);
        std::sort(unique_planes.begin(), unique_planes.end());
        unique_planes.erase(std::unique(unique_planes.begin(), unique_planes.end()), unique_planes.end());

        uint32_t best_plane = unique_planes[0];
        int best_score = std::numeric_limits<int>::max();
        size_t stride = std::max<size_t>(1, unique_planes.size() / 8);
        for (size_t idx = 0; idx < unique_planes.size(); idx += stride) {
            uint32_t cand = unique_planes[idx];
            int f_cnt = 0, b_cnt = 0, s_cnt = 0;
            for (const auto& p : polys) {
                if (p.support_plane == cand) continue;
                int pos = 0, neg = 0;
                for (uint8_t k = 0; k < p.v_count; ++k) {
                    int s = orient_dual_vertex_vs_plane_exact(ctx, p.verts[k], cand);
                    pos += (s > 0); neg += (s < 0);
                }
                if (pos && neg) { ++f_cnt; ++b_cnt; ++s_cnt; }
                else if (pos)   { ++f_cnt; }
                else if (neg)   { ++b_cnt; }
            }
            int score = std::abs(f_cnt - b_cnt) + 2 * s_cnt;
            if (score < best_score) { best_score = score; best_plane = cand; }
        }

        int32_t my_idx = static_cast<int32_t>(nodes.size());
        nodes.push_back({best_plane, -1, -1});

        std::vector<DualPolygon> front_list, back_list;
        front_list.reserve(polys.size());
        back_list.reserve(polys.size());

        for (const auto& p : polys) {
            if (p.support_plane == best_plane) continue;
            DualPolygon fp, bp;
            bool hf = false, hb = false;
            split_dual_polygon(ctx, p, best_plane, fp, hf, bp, hb);
            if (hf) front_list.push_back(fp);
            if (hb) back_list.push_back(bp);
        }

        int32_t f_child = build(ctx, front_list);
        int32_t b_child = build(ctx, back_list);
        nodes[my_idx].front = f_child;
        nodes[my_idx].back  = b_child;
        return my_idx;
    }

    void partition_polygon(const EngineContext& ctx, int32_t node_idx,
                           const DualPolygon& poly,
                           std::vector<DualPolygon>& out_frags) const {
        if (node_idx < 0) {
            out_frags.push_back(poly);
            return;
        }
        const LocalBSPNode& node = nodes[node_idx];
        if (poly.support_plane == node.plane_id) {
            std::vector<DualPolygon> mid;
            partition_polygon(ctx, node.front, poly, mid);
            for (const auto& m : mid) {
                partition_polygon(ctx, node.back, m, out_frags);
            }
            return;
        }
        DualPolygon fp, bp;
        bool hf = false, hb = false;
        split_dual_polygon(ctx, poly, node.plane_id, fp, hf, bp, hb);
        if (hf) partition_polygon(ctx, node.front, fp, out_frags);
        if (hb) partition_polygon(ctx, node.back,  bp, out_frags);
    }
};

// ============================================================================
// SECTION 4: CSG BYTECODE, KLEENE 3-VALUED SPARSE OCTREE & SOLID CLASSIFIER
// ============================================================================

enum OpCode : uint8_t { OP_PUSH_MESH = 0, OP_AND = 1, OP_OR = 2, OP_SUB = 3, OP_NOT = 4 };
enum TriState : uint8_t { K_FALSE = 0, K_TRUE = 1, K_UNKNOWN = 2 };

inline bool eval_csg_bytecode(const uint8_t* code, uint32_t len, const int32_t* w_vec) noexcept {
    uint8_t st[128];
    int sp = 0;
    for (uint32_t i = 0; i < len; ) {
        switch (code[i++]) {
            case OP_PUSH_MESH: st[sp++] = (w_vec[code[i++]] != 0) ? 1 : 0; break;
            case OP_AND: { uint8_t b = st[--sp]; st[sp - 1] &= b; break; }
            case OP_OR:  { uint8_t b = st[--sp]; st[sp - 1] |= b; break; }
            case OP_SUB: { uint8_t b = st[--sp]; st[sp - 1] = st[sp - 1] & (b ^ 1u); break; }
            case OP_NOT: { st[sp - 1] ^= 1u; break; }
        }
    }
    return sp > 0 && st[0] != 0;
}

inline TriState eval_kleene_cell(const uint8_t* code, uint32_t len, const TriState* cell_st) noexcept {
    TriState st[128];
    int sp = 0;
    for (uint32_t i = 0; i < len; ) {
        switch (code[i++]) {
            case OP_PUSH_MESH: st[sp++] = cell_st[code[i++]]; break;
            case OP_AND: {
                TriState b = st[--sp], a = st[sp - 1];
                if (a == K_FALSE || b == K_FALSE)    st[sp - 1] = K_FALSE;
                else if (a == K_TRUE && b == K_TRUE) st[sp - 1] = K_TRUE;
                else                                 st[sp - 1] = K_UNKNOWN;
                break;
            }
            case OP_OR: {
                TriState b = st[--sp], a = st[sp - 1];
                if (a == K_TRUE || b == K_TRUE)        st[sp - 1] = K_TRUE;
                else if (a == K_FALSE && b == K_FALSE) st[sp - 1] = K_FALSE;
                else                                   st[sp - 1] = K_UNKNOWN;
                break;
            }
            case OP_SUB: {
                TriState b = st[--sp], a = st[sp - 1];
                TriState nb = (b == K_FALSE) ? K_TRUE : ((b == K_TRUE) ? K_FALSE : K_UNKNOWN);
                if (a == K_FALSE || nb == K_FALSE)    st[sp - 1] = K_FALSE;
                else if (a == K_TRUE && nb == K_TRUE) st[sp - 1] = K_TRUE;
                else                                  st[sp - 1] = K_UNKNOWN;
                break;
            }
            case OP_NOT: {
                TriState a = st[sp - 1];
                st[sp - 1] = (a == K_FALSE) ? K_TRUE : ((a == K_TRUE) ? K_FALSE : K_UNKNOWN);
                break;
            }
        }
    }
    return (sp > 0) ? st[0] : K_FALSE;
}

struct MeshBVHNode {
    int32_t minx, miny, minz, maxx, maxy, maxz;
    int32_t left = -1, right = -1;
};

struct MeshAccel {
    std::vector<MeshBVHNode> nodes;
    std::vector<uint32_t>    tri_order;

    int32_t build_rec(const std::vector<InputTri>& all_tris, uint32_t begin, uint32_t end) {
        int32_t idx = static_cast<int32_t>(nodes.size());
        nodes.push_back({});
        int32_t mnx = INT32_MAX, mny = INT32_MAX, mnz = INT32_MAX;
        int32_t mxx = INT32_MIN, mxy = INT32_MIN, mxz = INT32_MIN;
        for (uint32_t i = begin; i < end; ++i) {
            const auto& t = all_tris[tri_order[i]];
            mnx = std::min(mnx, t.minx); mny = std::min(mny, t.miny); mnz = std::min(mnz, t.minz);
            mxx = std::max(mxx, t.maxx); mxy = std::max(mxy, t.maxy); mxz = std::max(mxz, t.maxz);
        }
        nodes[idx].minx = mnx; nodes[idx].miny = mny; nodes[idx].minz = mnz;
        nodes[idx].maxx = mxx; nodes[idx].maxy = mxy; nodes[idx].maxz = mxz;

        uint32_t count = end - begin;
        if (count <= 8) {
            nodes[idx].left  = ~static_cast<int32_t>(begin);
            nodes[idx].right = static_cast<int32_t>(count);
            return idx;
        }
        int64_t dx = int64_t(mxx) - mnx, dy = int64_t(mxy) - mny, dz = int64_t(mxz) - mnz;
        int axis = (dx >= dy && dx >= dz) ? 0 : ((dy >= dz) ? 1 : 2);
        uint32_t mid = begin + count / 2;
        std::nth_element(tri_order.begin() + begin, tri_order.begin() + mid, tri_order.begin() + end,
            [&](uint32_t ia, uint32_t ib) {
                const auto& a = all_tris[ia];
                const auto& b = all_tris[ib];
                if (axis == 0) return (int64_t(a.minx) + a.maxx) < (int64_t(b.minx) + b.maxx);
                if (axis == 1) return (int64_t(a.miny) + a.maxy) < (int64_t(b.miny) + b.maxy);
                return (int64_t(a.minz) + a.maxz) < (int64_t(b.minz) + b.maxz);
            });
        int32_t l = build_rec(all_tris, begin, mid);
        int32_t r = build_rec(all_tris, mid, end);
        nodes[idx].left = l;
        nodes[idx].right = r;
        return idx;
    }

    void build(const std::vector<InputTri>& all_tris, uint16_t mesh_id) {
        nodes.clear(); tri_order.clear();
        for (uint32_t i = 0; i < all_tris.size(); ++i) {
            if (all_tris[i].mesh_id == mesh_id) tri_order.push_back(i);
        }
        if (!tri_order.empty()) build_rec(all_tris, 0, static_cast<uint32_t>(tri_order.size()));
    }
};

inline bool point_in_tri_2d_sos(double qu, double qv,
                                double au, double av,
                                double bu, double bv,
                                double cu, double cv) noexcept {
    double area = (bu - au) * (cv - av) - (bv - av) * (cu - au);
    if (area == 0.0) return false;
    if (area < 0.0) { std::swap(bu, cu); std::swap(bv, cv); }

    // Canonical endpoint ordering makes f(P->X) == -f(X->P) BIT-FOR-BIT!
    // Impossible for a ray on a shared diagonal to miss both or hit both triangles!
    auto edge_in = [&](double pu, double pv, double xu, double xv) -> bool {
        bool swapped = (xu < pu) || (xu == pu && xv < pv);
        double u0 = swapped ? xu : pu, v0 = swapped ? xv : pv;
        double u1 = swapped ? pu : xu, v1 = swapped ? pv : xv;
        double f = (u1 - u0) * (qv - v0) - (v1 - v0) * (qu - u0);
        if (swapped) f = -f;
        if (f > 0.0) return true;
        if (f < 0.0) return false;
        if (xv != pv) return xv < pv;
        return xu > pu;
    };
    return edge_in(au, av, bu, bv) && edge_in(bu, bv, cu, cv) && edge_in(cu, cv, au, av);
}

inline int32_t raycast_winding_and_coplanar(const EngineContext& ctx,
                                            const std::vector<InputTri>& all_tris,
                                            const MeshAccel& accel,
                                            const Vec3d& q,
                                            uint8_t axis, int8_t dir,
                                            uint32_t skip_plane,
                                            int32_t& out_coplanar_delta) noexcept {
    out_coplanar_delta = 0;
    if (accel.nodes.empty()) return 0;

    double qu, qv, qa;
    if (axis == 0)      { qa = q.x; qu = q.y; qv = q.z; }
    else if (axis == 1) { qa = q.y; qu = q.z; qv = q.x; }
    else                { qa = q.z; qu = q.x; qv = q.y; }

    int32_t winding = 0;
    int32_t stack[64];
    int sp = 0;
    stack[sp++] = 0;

    while (sp > 0) {
        const MeshBVHNode& nd = accel.nodes[stack[--sp]];
        if (axis == 0) {
            if (qu < nd.miny || qu > nd.maxy || qv < nd.minz || qv > nd.maxz) continue;
            if ((dir > 0 && qa > nd.maxx) || (dir < 0 && qa < nd.minx)) continue;
        } else if (axis == 1) {
            if (qu < nd.minz || qu > nd.maxz || qv < nd.minx || qv > nd.maxx) continue;
            if ((dir > 0 && qa > nd.maxy) || (dir < 0 && qa < nd.miny)) continue;
        } else {
            if (qu < nd.minx || qu > nd.maxx || qv < nd.miny || qv > nd.maxy) continue;
            if ((dir > 0 && qa > nd.maxz) || (dir < 0 && qa < nd.minz)) continue;
        }

        if (nd.left < 0) {
            uint32_t first = static_cast<uint32_t>(~nd.left);
            uint32_t count = static_cast<uint32_t>(nd.right);
            for (uint32_t i = 0; i < count; ++i) {
                const InputTri& t = all_tris[accel.tri_order[first + i]];
                const Vec3i26& v0 = ctx.input_verts[t.v0];
                const Vec3i26& v1 = ctx.input_verts[t.v1];
                const Vec3i26& v2 = ctx.input_verts[t.v2];

                double au, av, bu, bv, cu, cv;
                if (axis == 0)      { au = v0.y; av = v0.z; bu = v1.y; bv = v1.z; cu = v2.y; cv = v2.z; }
                else if (axis == 1) { au = v0.z; av = v0.x; bu = v1.z; bv = v1.x; cu = v2.z; cv = v2.x; }
                else                { au = v0.x; av = v0.y; bu = v1.x; bv = v1.y; cu = v2.x; cv = v2.y; }

                if (!point_in_tri_2d_sos(qu, qv, au, av, bu, bv, cu, cv)) continue;

                if (t.support_plane == skip_plane) {
                    out_coplanar_delta += t.normal_sign;
                    continue;
                }
                const ExactPlane& tp = ctx.planes[t.support_plane];
                double n_axis = (axis == 0 ? tp.fnx : (axis == 1 ? tp.fny : tp.fnz)) * t.normal_sign;
                if (n_axis == 0.0) continue;
                double p_val = (tp.fnx * q.x + tp.fny * q.y + tp.fnz * q.z + tp.fd) * t.normal_sign;
                double denom = dir * n_axis;
                if ((p_val < 0.0 && denom > 0.0) || (p_val > 0.0 && denom < 0.0)) {
                    winding += (denom > 0.0) ? 1 : -1;
                }
            }
        } else {
            stack[sp++] = nd.left;
            stack[sp++] = nd.right;
        }
    }
    return winding;
}

// ============================================================================
// SECTION 5: UNIVERSAL T-VERTEX STITCHER & WELDED MESH EXTRACTOR
// ============================================================================

struct KeptPolygon {
    uint32_t support_plane;
    bool     flip;
    std::vector<uint32_t> vids; // Already welded vertex indices
};

// Universal spatial T-junction stitcher: splits any polygon edge that passes through
// another welded vertex (eliminates T-junctions on walls, diagonals, and cut seams!)
inline void stitch_all_t_vertices(const std::vector<Vec3d>& welded_q,
                                  std::vector<KeptPolygon>& kept) {
    // Build fast spatial hash of all vertices that appear on any open/boundary half-edge
    std::unordered_map<uint64_t, int> he_cnt;
    he_cnt.reserve(kept.size() * 4);
    auto he_key = [](uint32_t u, uint32_t v) { return (uint64_t(u) << 32) | v; };

    for (const auto& kp : kept) {
        size_t n = kp.vids.size();
        for (size_t i = 0; i < n; ++i) {
            uint32_t u = kp.vids[i], v = kp.vids[(i + 1) % n];
            if (kp.flip) std::swap(u, v);
            he_cnt[he_key(u, v)]++;
        }
    }

    // Collect vertices incident to unmatched half-edges (only these can EVER be T-vertices!)
    std::vector<uint8_t> is_bnd_v(welded_q.size(), 0);
    std::vector<uint32_t> cand_verts;
    for (const auto& kv : he_cnt) {
        uint32_t u = uint32_t(kv.first >> 32), v = uint32_t(kv.first & 0xFFFFFFFFu);
        int opp = he_cnt.count(he_key(v, u)) ? he_cnt.at(he_key(v, u)) : 0;
        if (kv.second != opp) {
            if (!is_bnd_v[u]) { is_bnd_v[u] = 1; cand_verts.push_back(u); }
            if (!is_bnd_v[v]) { is_bnd_v[v] = 1; cand_verts.push_back(v); }
        }
    }
    if (cand_verts.empty()) return;

    // For every unmatched edge (u -> v), find any cand_vert strictly on segment (u, v)
    constexpr double DIST2_TOL = 1e-4; // In 26-bit quantized space (extent ~ 2^25)
    for (auto& kp : kept) {
        std::vector<uint32_t> out;
        size_t n = kp.vids.size();
        out.reserve(n);
        for (size_t i = 0; i < n; ++i) {
            uint32_t u = kp.vids[i], v = kp.vids[(i + 1) % n];
            out.push_back(u);

            uint32_t du = kp.flip ? v : u;
            uint32_t dv = kp.flip ? u : v;
            int c_fwd = he_cnt[he_key(du, dv)];
            int c_rev = he_cnt.count(he_key(dv, du)) ? he_cnt.at(he_key(dv, du)) : 0;
            if (c_fwd == c_rev) continue; // Already matched manifold edge!

            const Vec3d& p0 = welded_q[u];
            const Vec3d& p1 = welded_q[v];
            double dx = p1.x - p0.x, dy = p1.y - p0.y, dz = p1.z - p0.z;
            double len2 = dx * dx + dy * dy + dz * dz;
            if (len2 < 1e-12) continue;

            double mnx = std::min(p0.x, p1.x) - 1.0, mxx = std::max(p0.x, p1.x) + 1.0;
            double mny = std::min(p0.y, p1.y) - 1.0, mxy = std::max(p0.y, p1.y) + 1.0;
            double mnz = std::min(p0.z, p1.z) - 1.0, mxz = std::max(p0.z, p1.z) + 1.0;

            std::vector<std::pair<double, uint32_t>> mids;
            for (uint32_t cv : cand_verts) {
                if (cv == u || cv == v) continue;
                const Vec3d& pm = welded_q[cv];
                if (pm.x < mnx || pm.x > mxx || pm.y < mny || pm.y > mxy || pm.z < mnz || pm.z > mxz) continue;
                double rx = pm.x - p0.x, ry = pm.y - p0.y, rz = pm.z - p0.z;
                double d0_2 = rx * rx + ry * ry + rz * rz;
                double sx = pm.x - p1.x, sy = pm.y - p1.y, sz = pm.z - p1.z;
                double d1_2 = sx * sx + sy * sy + sz * sz;
                if (d0_2 <= 1e-4 || d1_2 <= 1e-4) continue;
                double t = (rx * dx + ry * dy + rz * dz) / len2;
                if (t <= 1e-9 || t >= 1.0 - 1e-9) continue;
                double ex = rx - t * dx, ey = ry - t * dy, ez = rz - t * dz;
                if (ex * ex + ey * ey + ez * ez <= DIST2_TOL) {
                    mids.emplace_back(t, cv);
                }
            }
            if (!mids.empty()) {
                std::sort(mids.begin(), mids.end(),
                          [](const auto& a, const auto& b) { return a.first < b.first; });
                for (const auto& m : mids) out.push_back(m.second);
            }
        }
        kp.vids.swap(out);
    }
}

// ============================================================================
// SECTION 6: FULL ENGINE ORCHESTRATOR & EMSCRIPTEN C-ABI
// ============================================================================

struct BooleanEngine {
    static constexpr int MAX_OCTREE_DEPTH = 7;
    static constexpr size_t MAX_CELL_TRIS = 24;
    static constexpr uint32_t MAX_MESHES  = 256;

    struct RawMeshInput {
        std::vector<float>    positions;
        std::vector<uint32_t> indices;
    };

    std::vector<RawMeshInput> raw_meshes;
    std::vector<float>        out_positions;
    std::vector<float>        out_normals;
    std::vector<uint32_t>     out_indices;

    void reset_inputs() {
        raw_meshes.clear();
        out_positions.clear();
        out_normals.clear();
        out_indices.clear();
    }

    uint32_t add_mesh(const float* pos, uint32_t v_count, const uint32_t* idx, uint32_t i_count) {
        RawMeshInput m;
        m.positions.assign(pos, pos + v_count * 3);
        m.indices.assign(idx, idx + i_count);
        uint32_t id = static_cast<uint32_t>(raw_meshes.size());
        raw_meshes.push_back(std::move(m));
        return id;
    }

    struct OctreeLeafTask {
        int32_t minx, miny, minz, maxx, maxy, maxz;
        bool    is_multi_mesh;
        bool    pass_flip;
        uint16_t pass_mesh_id;
        std::vector<uint32_t> tri_ids;
        std::vector<TriState> cell_state;
    };

    void evaluate_octree_rec(EngineContext& ctx,
                             const std::vector<InputTri>& all_tris,
                             const std::vector<MeshAccel>& accels,
                             const uint8_t* bytecode, uint32_t bc_len,
                             uint32_t num_meshes,
                             int32_t minx, int32_t miny, int32_t minz,
                             int32_t maxx, int32_t maxy, int32_t maxz,
                             const std::vector<uint32_t>& cell_tris,
                             const std::vector<TriState>& parent_state,
                             int depth,
                             std::vector<OctreeLeafTask>& leaves) {
        if (cell_tris.empty()) return;

        std::vector<uint32_t> mesh_tri_cnt(num_meshes, 0);
        for (uint32_t tid : cell_tris) mesh_tri_cnt[all_tris[tid].mesh_id]++;

        uint32_t active_meshes = 0;
        uint16_t sole_mesh = 0;
        Vec3d cell_center{0.5 * (double(minx) + maxx),
                          0.5 * (double(miny) + maxy),
                          0.5 * (double(minz) + maxz)};

        std::vector<TriState> st = parent_state;
        for (uint32_t m = 0; m < num_meshes; ++m) {
            if (mesh_tri_cnt[m] > 0) {
                st[m] = K_UNKNOWN;
                ++active_meshes;
                sole_mesh = static_cast<uint16_t>(m);
            } else if (st[m] == K_UNKNOWN) {
                int32_t dummy_cop = 0;
                int32_t w = raycast_winding_and_coplanar(ctx, all_tris, accels[m],
                                                         cell_center, 0, 1, UINT32_MAX, dummy_cop);
                st[m] = (w != 0) ? K_TRUE : K_FALSE;
            }
        }

        TriState cell_res = eval_kleene_cell(bytecode, bc_len, st.data());
        if (cell_res != K_UNKNOWN) return;

        if (active_meshes == 1) {
            std::vector<int32_t> w_vec(num_meshes, 0);
            for (uint32_t m = 0; m < num_meshes; ++m) w_vec[m] = (st[m] == K_TRUE) ? 1 : 0;
            w_vec[sole_mesh] = 1;
            bool in_true  = eval_csg_bytecode(bytecode, bc_len, w_vec.data());
            w_vec[sole_mesh] = 0;
            bool in_false = eval_csg_bytecode(bytecode, bc_len, w_vec.data());
            if (in_true == in_false) return;
            leaves.push_back({minx, miny, minz, maxx, maxy, maxz,
                              false, (!in_true && in_false), sole_mesh, cell_tris, st});
            return;
        }

        int32_t midx = minx + (maxx - minx) / 2;
        int32_t midy = miny + (maxy - miny) / 2;
        int32_t midz = minz + (maxz - minz) / 2;
        if (depth >= MAX_OCTREE_DEPTH || cell_tris.size() <= MAX_CELL_TRIS ||
            midx == minx || midy == miny || midz == minz) {
            leaves.push_back({minx, miny, minz, maxx, maxy, maxz,
                              true, false, 0, cell_tris, st});
            return;
        }

        int32_t xs[3] = {minx, midx, maxx};
        int32_t ys[3] = {miny, midy, maxy};
        int32_t zs[3] = {minz, midz, maxz};

        for (int oz = 0; oz < 2; ++oz) {
            for (int oy = 0; oy < 2; ++oy) {
                for (int ox = 0; ox < 2; ++ox) {
                    int32_t c_mnx = xs[ox], c_mxx = xs[ox + 1];
                    int32_t c_mny = ys[oy], c_mxy = ys[oy + 1];
                    int32_t c_mnz = zs[oz], c_mxz = zs[oz + 1];
                    std::vector<uint32_t> child_tris;
                    for (uint32_t tid : cell_tris) {
                        const InputTri& t = all_tris[tid];
                        if (t.maxx >= c_mnx && t.minx <= c_mxx &&
                            t.maxy >= c_mny && t.miny <= c_mxy &&
                            t.maxz >= c_mnz && t.minz <= c_mxz) {
                            child_tris.push_back(tid);
                        }
                    }
                    if (!child_tris.empty()) {
                        evaluate_octree_rec(ctx, all_tris, accels, bytecode, bc_len, num_meshes,
                                            c_mnx, c_mny, c_mnz, c_mxx, c_mxy, c_mxz,
                                            child_tris, st, depth + 1, leaves);
                    }
                }
            }
        }
    }

    int evaluate_csg(const uint8_t* bytecode, uint32_t bc_len, float crease_angle_deg) {
        out_positions.clear(); out_normals.clear(); out_indices.clear();
        uint32_t num_meshes = static_cast<uint32_t>(raw_meshes.size());
        if (num_meshes == 0 || num_meshes > MAX_MESHES || bc_len == 0) return 0;

        double bminx = 1e30, bminy = 1e30, bminz = 1e30;
        double bmaxx = -1e30, bmaxy = -1e30, bmaxz = -1e30;
        for (const auto& m : raw_meshes) {
            for (size_t i = 0; i + 2 < m.positions.size(); i += 3) {
                bminx = std::min<double>(bminx, m.positions[i]);
                bminy = std::min<double>(bminy, m.positions[i + 1]);
                bminz = std::min<double>(bminz, m.positions[i + 2]);
                bmaxx = std::max<double>(bmaxx, m.positions[i]);
                bmaxy = std::max<double>(bmaxy, m.positions[i + 1]);
                bmaxz = std::max<double>(bmaxz, m.positions[i + 2]);
            }
        }
        double extent = std::max({bmaxx - bminx, bmaxy - bminy, bmaxz - bminz, 1e-6});
        EngineContext ctx;
        ctx.center_x = 0.5 * (bminx + bmaxx);
        ctx.center_y = 0.5 * (bminy + bmaxy);
        ctx.center_z = 0.5 * (bminz + bmaxz);
        ctx.scale    = static_cast<double>(1 << 24) / (0.55 * extent);

        struct VKey {
            int32_t x, y, z;
            bool operator==(const VKey& o) const noexcept { return x == o.x && y == o.y && z == o.z; }
        };
        struct VKeyHash {
            size_t operator()(const VKey& k) const noexcept {
                uint64_t h = uint64_t(uint32_t(k.x)) * 73856093ULL
                           ^ uint64_t(uint32_t(k.y)) * 19349663ULL
                           ^ uint64_t(uint32_t(k.z)) * 83492791ULL;
                return static_cast<size_t>(h);
            }
        };
        std::unordered_map<VKey, uint32_t, VKeyHash> v_weld_map;
        std::vector<InputTri> all_tris;

        int32_t q_mnx = INT32_MAX, q_mny = INT32_MAX, q_mnz = INT32_MAX;
        int32_t q_mxx = INT32_MIN, q_mxy = INT32_MIN, q_mxz = INT32_MIN;

        for (uint32_t mid = 0; mid < num_meshes; ++mid) {
            const auto& m = raw_meshes[mid];
            uint32_t vc = static_cast<uint32_t>(m.positions.size() / 3);
            std::vector<uint32_t> remap(vc);
            for (uint32_t i = 0; i < vc; ++i) {
                int32_t qx = static_cast<int32_t>(std::llround((m.positions[3 * i]     - ctx.center_x) * ctx.scale));
                int32_t qy = static_cast<int32_t>(std::llround((m.positions[3 * i + 1] - ctx.center_y) * ctx.scale));
                int32_t qz = static_cast<int32_t>(std::llround((m.positions[3 * i + 2] - ctx.center_z) * ctx.scale));
                VKey key{qx, qy, qz};
                auto it = v_weld_map.find(key);
                if (it != v_weld_map.end()) {
                    remap[i] = it->second;
                } else {
                    uint32_t nvid = static_cast<uint32_t>(ctx.input_verts.size());
                    ctx.input_verts.push_back({qx, qy, qz});
                    v_weld_map.emplace(key, nvid);
                    remap[i] = nvid;
                    q_mnx = std::min(q_mnx, qx); q_mny = std::min(q_mny, qy); q_mnz = std::min(q_mnz, qz);
                    q_mxx = std::max(q_mxx, qx); q_mxy = std::max(q_mxy, qy); q_mxz = std::max(q_mxz, qz);
                }
            }
            for (size_t t = 0; t + 2 < m.indices.size(); t += 3) {
                uint32_t i0 = remap[m.indices[t]];
                uint32_t i1 = remap[m.indices[t + 1]];
                uint32_t i2 = remap[m.indices[t + 2]];
                if (i0 == i1 || i1 == i2 || i2 == i0) continue;
                const Vec3i26& a = ctx.input_verts[i0];
                const Vec3i26& b = ctx.input_verts[i1];
                const Vec3i26& c = ctx.input_verts[i2];
                int64_t ux = int64_t(b.x) - a.x, uy = int64_t(b.y) - a.y, uz = int64_t(b.z) - a.z;
                int64_t vx = int64_t(c.x) - a.x, vy = int64_t(c.y) - a.y, vz = int64_t(c.z) - a.z;
                int64_t nx = uy * vz - uz * vy;
                int64_t ny = uz * vx - ux * vz;
                int64_t nz = ux * vy - uy * vx;
                int8_t nsign = 1;
                uint32_t pid = ctx.intern_plane(nx, ny, nz, a, false, nsign);
                if (pid == UINT32_MAX) continue;
                all_tris.push_back({
                    i0, i1, i2, pid, static_cast<uint16_t>(mid), nsign,
                    std::min({a.x, b.x, c.x}), std::min({a.y, b.y, c.y}), std::min({a.z, b.z, c.z}),
                    std::max({a.x, b.x, c.x}), std::max({a.y, b.y, c.y}), std::max({a.z, b.z, c.z})
                });
            }
        }
        if (all_tris.empty()) return 0;

        std::vector<MeshAccel> accels(num_meshes);
        for (uint32_t m = 0; m < num_meshes; ++m) accels[m].build(all_tris, static_cast<uint16_t>(m));

        std::vector<uint32_t> root_tris(all_tris.size());
        std::iota(root_tris.begin(), root_tris.end(), 0u);
        std::vector<TriState> init_st(num_meshes, K_UNKNOWN);

        std::vector<OctreeLeafTask> leaves;
        evaluate_octree_rec(ctx, all_tris, accels, bytecode, bc_len, num_meshes,
                            q_mnx - 4, q_mny - 4, q_mnz - 4,
                            q_mxx + 4, q_mxy + 4, q_mxz + 4,
                            root_tris, init_st, 0, leaves);

        std::vector<uint8_t> is_active_tri(all_tris.size(), 0);
        for (const auto& leaf : leaves) {
            if (leaf.is_multi_mesh) {
                for (uint32_t tid : leaf.tri_ids) is_active_tri[tid] = 1;
            }
        }

        struct QWeldKey {
            int64_t x, y, z;
            bool operator==(const QWeldKey& o) const noexcept { return x == o.x && y == o.y && z == o.z; }
        };
        struct QWeldHash {
            size_t operator()(const QWeldKey& k) const noexcept {
                uint64_t h = uint64_t(k.x) * 73856093ULL ^ uint64_t(k.y) * 19349663ULL ^ uint64_t(k.z) * 83492791ULL;
                return static_cast<size_t>(h);
            }
        };
        std::unordered_map<QWeldKey, std::vector<uint32_t>, QWeldHash> weld_map;
        std::vector<Vec3d> welded_q;
        std::vector<float> welded_pos;
        weld_map.reserve(all_tris.size() * 2);
        welded_q.reserve(all_tris.size() * 2);
        welded_pos.reserve(all_tris.size() * 6);

        double inv_scale = 1.0 / ctx.scale;
        auto get_welded_vid = [&](const DualVertex& dv) -> uint32_t {
            Vec3d q = eval_dual_vertex_qspace(ctx, dv);
            int64_t gx = static_cast<int64_t>(std::floor(q.x));
            int64_t gy = static_cast<int64_t>(std::floor(q.y));
            int64_t gz = static_cast<int64_t>(std::floor(q.z));
            for (int64_t dz = -1; dz <= 1; ++dz) {
                for (int64_t dy = -1; dy <= 1; ++dy) {
                    for (int64_t dx = -1; dx <= 1; ++dx) {
                        auto it = weld_map.find({gx + dx, gy + dy, gz + dz});
                        if (it != weld_map.end()) {
                            for (uint32_t cand : it->second) {
                                const Vec3d& ex = welded_q[cand];
                                double rx = q.x - ex.x, ry = q.y - ex.y, rz = q.z - ex.z;
                                if (rx * rx + ry * ry + rz * rz <= 1e-4) return cand;
                            }
                        }
                    }
                }
            }
            uint32_t idx = static_cast<uint32_t>(welded_q.size());
            welded_q.push_back(q);
            welded_pos.push_back(static_cast<float>(q.x * inv_scale + ctx.center_x));
            welded_pos.push_back(static_cast<float>(q.y * inv_scale + ctx.center_y));
            welded_pos.push_back(static_cast<float>(q.z * inv_scale + ctx.center_z));
            weld_map[{gx, gy, gz}].push_back(idx);
            return idx;
        };

        auto emit_kept = [&](const DualPolygon& dp, bool flip, std::vector<KeptPolygon>& kept_polys) {
            KeptPolygon kp{dp.support_plane, flip, {}};
            kp.vids.reserve(dp.v_count);
            for (uint8_t i = 0; i < dp.v_count; ++i) {
                uint32_t vid = get_welded_vid(dp.verts[i]);
                if (kp.vids.empty() || kp.vids.back() != vid) kp.vids.push_back(vid);
            }
            if (kp.vids.size() > 1 && kp.vids.front() == kp.vids.back()) kp.vids.pop_back();
            if (kp.vids.size() >= 3) kept_polys.push_back(std::move(kp));
        };

        std::vector<uint8_t> passthrough_emitted(all_tris.size(), 0);
        std::vector<KeptPolygon> kept_polys;
        kept_polys.reserve(all_tris.size());

        std::vector<int32_t> w_front(num_meshes, 0);
        std::vector<int32_t> w_back(num_meshes, 0);

        for (const auto& leaf : leaves) {
            uint32_t wall_pids[6] = {
                ctx.intern_axis_wall(0, leaf.minx), ctx.intern_axis_wall(0, leaf.maxx),
                ctx.intern_axis_wall(1, leaf.miny), ctx.intern_axis_wall(1, leaf.maxy),
                ctx.intern_axis_wall(2, leaf.minz), ctx.intern_axis_wall(2, leaf.maxz)
            };

            if (!leaf.is_multi_mesh) {
                for (uint32_t tid : leaf.tri_ids) {
                    const InputTri& t = all_tris[tid];
                    if (!is_active_tri[tid]) {
                        if (passthrough_emitted[tid]) continue;
                        passthrough_emitted[tid] = 1;
                        emit_kept(DualPolygon::from_input_tri(t), leaf.pass_flip, kept_polys);
                    } else {
                        DualPolygon dp = DualPolygon::from_input_tri(t);
                        if (clip_polygon_to_cell(ctx, dp, wall_pids)) {
                            emit_kept(dp, leaf.pass_flip, kept_polys);
                        }
                    }
                }
                continue;
            }

            std::vector<DualPolygon> cell_polys;
            cell_polys.reserve(leaf.tri_ids.size());
            for (uint32_t tid : leaf.tri_ids) {
                DualPolygon dp = DualPolygon::from_input_tri(all_tris[tid]);
                if (clip_polygon_to_cell(ctx, dp, wall_pids)) {
                    cell_polys.push_back(dp);
                }
            }
            if (cell_polys.empty()) continue;

            // Cross-Mesh Local BSP: NEVER self-split a mesh against its own non-intersecting triangles!
            // Build one compact LocalBSP per distinct mesh present in this cell.
            std::vector<uint16_t> cell_meshes;
            for (const auto& cp : cell_polys) {
                if (std::find(cell_meshes.begin(), cell_meshes.end(), cp.mesh_id) == cell_meshes.end()) {
                    cell_meshes.push_back(cp.mesh_id);
                }
            }
            struct MeshBSP { uint16_t mesh_id; LocalBSPTree tree; int32_t root = -1; };
            std::vector<MeshBSP> mesh_bsps(cell_meshes.size());
            for (size_t bi = 0; bi < cell_meshes.size(); ++bi) {
                mesh_bsps[bi].mesh_id = cell_meshes[bi];
                std::vector<DualPolygon> m_polys;
                for (const auto& cp : cell_polys) {
                    if (cp.mesh_id == cell_meshes[bi]) m_polys.push_back(cp);
                }
                mesh_bsps[bi].root = mesh_bsps[bi].tree.build(ctx, m_polys);
            }

            std::vector<DualPolygon> frags, next_frags;
            for (const auto& poly : cell_polys) {
                frags.clear();
                frags.push_back(poly);
                for (const auto& mbsp : mesh_bsps) {
                    if (mbsp.mesh_id == poly.mesh_id || mbsp.root < 0) continue;
                    next_frags.clear();
                    for (const auto& cur : frags) {
                        mbsp.tree.partition_polygon(ctx, mbsp.root, cur, next_frags);
                    }
                    frags.swap(next_frags);
                    if (frags.empty()) break;
                }

                for (const auto& f : frags) {
                    Vec3d centroid{0.0, 0.0, 0.0};
                    for (uint8_t k = 0; k < f.v_count; ++k) {
                        Vec3d p = eval_dual_vertex_qspace(ctx, f.verts[k]);
                        centroid.x += p.x; centroid.y += p.y; centroid.z += p.z;
                    }
                    double inv_n = 1.0 / static_cast<double>(f.v_count);
                    centroid.x *= inv_n; centroid.y *= inv_n; centroid.z *= inv_n;

                    const ExactPlane& sp = ctx.planes[f.support_plane];
                    uint16_t min_diff_mesh = UINT16_MAX;

                    for (uint32_t m = 0; m < num_meshes; ++m) {
                        if (leaf.cell_state[m] != K_UNKNOWN) {
                            int32_t w_const = (leaf.cell_state[m] == K_TRUE) ? 1 : 0;
                            w_front[m] = w_const;
                            w_back[m]  = w_const;
                        } else {
                            int32_t cop_delta = 0;
                            int32_t wf = raycast_winding_and_coplanar(
                                ctx, all_tris, accels[m], centroid,
                                sp.dominant_axis, sp.dominant_sign, f.support_plane, cop_delta);
                            w_front[m] = wf;
                            w_back[m]  = wf + cop_delta;
                            if (cop_delta != 0 && m < min_diff_mesh) {
                                min_diff_mesh = static_cast<uint16_t>(m);
                            }
                        }
                    }

                    bool in_front = eval_csg_bytecode(bytecode, bc_len, w_front.data());
                    bool in_back  = eval_csg_bytecode(bytecode, bc_len, w_back.data());
                    if (in_front == in_back) continue;

                    if (min_diff_mesh != UINT16_MAX && f.mesh_id != min_diff_mesh) continue;

                    int8_t desired_sign = (in_back && !in_front) ? 1 : -1;
                    bool need_flip = (desired_sign != f.normal_sign);
                    emit_kept(f, need_flip, kept_polys);
                }
            }
        }

        // Universal T-Vertex Stitcher (eliminates 100% of T-junctions across walls, diagonals & seams)
        stitch_all_t_vertices(welded_q, kept_polys);

        std::vector<uint32_t> raw_tris;
        std::vector<float> tri_nx, tri_ny, tri_nz;
        raw_tris.reserve(kept_polys.size() * 6);

        // Non-collapsing Convex Ear-Clipper: preserves 100% of stitched collinear edges!
        auto tri_area_normal = [&](uint32_t i0, uint32_t i1, uint32_t i2,
                                   double& nx, double& ny, double& nz) -> double {
            const Vec3d& p0 = welded_q[i0];
            const Vec3d& p1 = welded_q[i1];
            const Vec3d& p2 = welded_q[i2];
            double ax = p1.x - p0.x, ay = p1.y - p0.y, az = p1.z - p0.z;
            double bx = p2.x - p0.x, by = p2.y - p0.y, bz = p2.z - p0.z;
            nx = ay * bz - az * by;
            ny = az * bx - ax * bz;
            nz = ax * by - ay * bx;
            return std::sqrt(nx * nx + ny * ny + nz * nz);
        };

        for (const auto& kp : kept_polys) {
            if (kp.vids.size() < 3) continue;
            std::vector<uint32_t> ring = kp.vids;
            if (kp.flip) std::reverse(ring.begin(), ring.end());

            // Compute Newell polygon normal to enforce strict convex ear orientation (zero fold-overs!)
            double rnx = 0.0, rny = 0.0, rnz = 0.0;
            for (size_t i = 0; i < ring.size(); ++i) {
                const Vec3d& a = welded_q[ring[i]];
                const Vec3d& b = welded_q[ring[(i + 1) % ring.size()]];
                rnx += (a.y - b.y) * (a.z + b.z);
                rny += (a.z - b.z) * (a.x + b.x);
                rnz += (a.x - b.x) * (a.y + b.y);
            }
            double rlen = std::sqrt(rnx * rnx + rny * rny + rnz * rnz);
            if (rlen < 1e-9) continue;
            rnx /= rlen; rny /= rlen; rnz /= rlen;

            // Project onto dominant axis plane for 2D ear-in-triangle check
            double arx = std::fabs(rnx), ary = std::fabs(rny), arz = std::fabs(rnz);
            int drop_axis = (arx >= ary && arx >= arz) ? 0 : ((ary >= arz) ? 1 : 2);
            auto proj2 = [&](uint32_t vid, double& u, double& v) {
                const Vec3d& p = welded_q[vid];
                if (drop_axis == 0)      { u = p.y; v = p.z; }
                else if (drop_axis == 1) { u = p.z; v = p.x; }
                else                     { u = p.x; v = p.y; }
            };

            while (ring.size() > 3) {
                size_t best_i = ring.size();
                double best_area = 1e300;
                double bnx = 0, bny = 0, bnz = 0;
                size_t m = ring.size();
                for (size_t i = 0; i < m; ++i) {
                    uint32_t vp = ring[(i + m - 1) % m];
                    uint32_t vc = ring[i];
                    uint32_t vn = ring[(i + 1) % m];
                    if (vp == vc || vc == vn || vn == vp) continue;
                    double nx, ny, nz;
                    double area = tri_area_normal(vp, vc, vn, nx, ny, nz);
                    if (area <= 1e-9) continue;
                    // Strict orientation check: reject concave/inverted ears!
                    if (nx * rnx + ny * rny + nz * rnz <= 0.0) continue;

                    // Verify no other ring vertex lies strictly inside (vp, vc, vn)
                    double au, av, bu, bv, cu, cv;
                    proj2(vp, au, av); proj2(vc, bu, bv); proj2(vn, cu, cv);
                    double tri2d = (bu - au) * (cv - av) - (bv - av) * (cu - au);
                    double sgn = (tri2d >= 0.0) ? 1.0 : -1.0;
                    bool blocked = false;
                    for (size_t k = 0; k < m; ++k) {
                        uint32_t vk = ring[k];
                        if (vk == vp || vk == vc || vk == vn) continue;
                        double qu, qv;
                        proj2(vk, qu, qv);
                        double e0 = ((bu - au) * (qv - av) - (bv - av) * (qu - au)) * sgn;
                        double e1 = ((cu - bu) * (qv - bv) - (cv - bv) * (qu - bu)) * sgn;
                        double e2 = ((au - cu) * (qv - cv) - (av - cv) * (qu - cu)) * sgn;
                        if (e0 > 1e-6 && e1 > 1e-6 && e2 > 1e-6) { blocked = true; break; }
                    }
                    if (blocked) continue;

                    if (area < best_area) {
                        best_area = area; best_i = i; bnx = nx; bny = ny; bnz = nz;
                    }
                }
                if (best_i == ring.size()) break;
                size_t m2 = ring.size();
                uint32_t vp = ring[(best_i + m2 - 1) % m2];
                uint32_t vc = ring[best_i];
                uint32_t vn = ring[(best_i + 1) % m2];
                raw_tris.push_back(vp); raw_tris.push_back(vc); raw_tris.push_back(vn);
                tri_nx.push_back(float(bnx / best_area));
                tri_ny.push_back(float(bny / best_area));
                tri_nz.push_back(float(bnz / best_area));
                ring.erase(ring.begin() + static_cast<std::ptrdiff_t>(best_i));
            }
            if (ring.size() == 3) {
                double nx, ny, nz;
                double area = tri_area_normal(ring[0], ring[1], ring[2], nx, ny, nz);
                if (area >= 1e-9 && (nx * rnx + ny * rny + nz * rnz > 0.0)) {
                    raw_tris.push_back(ring[0]); raw_tris.push_back(ring[1]); raw_tris.push_back(ring[2]);
                    tri_nx.push_back(float(nx / area));
                    tri_ny.push_back(float(ny / area));
                    tri_nz.push_back(float(nz / area));
                }
            }
        }

        // Cancel any exact opposite-orientation duplicate triangle pairs (zero-volume folds)
        {
            struct TriKey {
                uint32_t a, b, c;
                bool operator==(const TriKey& o) const noexcept { return a == o.a && b == o.b && c == o.c; }
            };
            struct TriKeyHash {
                size_t operator()(const TriKey& k) const noexcept {
                    return size_t(uint64_t(k.a) * 73856093ULL ^ uint64_t(k.b) * 19349663ULL ^ uint64_t(k.c) * 83492791ULL);
                }
            };
            auto canon = [](uint32_t i0, uint32_t i1, uint32_t i2, int& sign_out) -> TriKey {
                uint32_t arr[3] = {i0, i1, i2};
                sign_out = 1;
                if (arr[0] > arr[1]) { std::swap(arr[0], arr[1]); sign_out = -sign_out; }
                if (arr[1] > arr[2]) { std::swap(arr[1], arr[2]); sign_out = -sign_out; }
                if (arr[0] > arr[1]) { std::swap(arr[0], arr[1]); sign_out = -sign_out; }
                return {arr[0], arr[1], arr[2]};
            };
            std::unordered_map<TriKey, int, TriKeyHash> tri_net;
            tri_net.reserve(raw_tris.size() / 3);
            for (size_t t = 0; t < raw_tris.size() / 3; ++t) {
                int s = 1;
                TriKey k = canon(raw_tris[3*t], raw_tris[3*t+1], raw_tris[3*t+2], s);
                tri_net[k] += s;
            }
            std::vector<uint32_t> clean_tris;
            std::vector<float> clean_nx, clean_ny, clean_nz;
            clean_tris.reserve(raw_tris.size());
            for (size_t t = 0; t < raw_tris.size() / 3; ++t) {
                int s = 1;
                TriKey k = canon(raw_tris[3*t], raw_tris[3*t+1], raw_tris[3*t+2], s);
                auto it = tri_net.find(k);
                if (it != tri_net.end() && it->second * s > 0) {
                    clean_tris.push_back(raw_tris[3*t]);
                    clean_tris.push_back(raw_tris[3*t+1]);
                    clean_tris.push_back(raw_tris[3*t+2]);
                    clean_nx.push_back(tri_nx[t]);
                    clean_ny.push_back(tri_ny[t]);
                    clean_nz.push_back(tri_nz[t]);
                    it->second -= s;
                }
            }
            raw_tris.swap(clean_tris);
            tri_nx.swap(clean_nx); tri_ny.swap(clean_ny); tri_nz.swap(clean_nz);
        }

        uint32_t num_wv = static_cast<uint32_t>(welded_pos.size() / 3);
        uint32_t num_t  = static_cast<uint32_t>(raw_tris.size() / 3);
        if (num_t == 0) return 0;

        if (crease_angle_deg <= 0.0f) {
            out_positions.swap(welded_pos);
            out_indices.swap(raw_tris);
            out_normals.assign(num_wv * 3, 0.0f);
            for (uint32_t t = 0; t < num_t; ++t) {
                for (int k = 0; k < 3; ++k) {
                    uint32_t vi = out_indices[3 * t + k];
                    out_normals[3 * vi]     += tri_nx[t];
                    out_normals[3 * vi + 1] += tri_ny[t];
                    out_normals[3 * vi + 2] += tri_nz[t];
                }
            }
            for (uint32_t i = 0; i < num_wv; ++i) {
                float nx = out_normals[3 * i], ny = out_normals[3 * i + 1], nz = out_normals[3 * i + 2];
                float l = std::sqrt(nx * nx + ny * ny + nz * nz);
                if (l > 1e-12f) {
                    out_normals[3 * i] /= l; out_normals[3 * i + 1] /= l; out_normals[3 * i + 2] /= l;
                }
            }
        } else {
            float cos_thresh = std::cos(crease_angle_deg * 3.14159265358979323846f / 180.0f);
            std::vector<std::vector<uint32_t>> v_incident(num_wv);
            for (uint32_t t = 0; t < num_t; ++t) {
                v_incident[raw_tris[3 * t]].push_back(t);
                v_incident[raw_tris[3 * t + 1]].push_back(t);
                v_incident[raw_tris[3 * t + 2]].push_back(t);
            }
            out_positions.reserve(num_t * 9);
            out_normals.reserve(num_t * 9);
            out_indices.resize(num_t * 3);

            for (uint32_t t = 0; t < num_t; ++t) {
                float fnx = tri_nx[t], fny = tri_ny[t], fnz = tri_nz[t];
                for (int k = 0; k < 3; ++k) {
                    uint32_t wv = raw_tris[3 * t + k];
                    float sx = 0.0f, sy = 0.0f, sz = 0.0f;
                    for (uint32_t nb : v_incident[wv]) {
                        float dot = fnx * tri_nx[nb] + fny * tri_ny[nb] + fnz * tri_nz[nb];
                        if (dot >= cos_thresh) { sx += tri_nx[nb]; sy += tri_ny[nb]; sz += tri_nz[nb]; }
                    }
                    float l = std::sqrt(sx * sx + sy * sy + sz * sz);
                    if (l > 1e-12f) { sx /= l; sy /= l; sz /= l; }
                    else            { sx = fnx; sy = fny; sz = fnz; }

                    uint32_t out_v = static_cast<uint32_t>(out_positions.size() / 3);
                    out_positions.push_back(welded_pos[3 * wv]);
                    out_positions.push_back(welded_pos[3 * wv + 1]);
                    out_positions.push_back(welded_pos[3 * wv + 2]);
                    out_normals.push_back(sx); out_normals.push_back(sy); out_normals.push_back(sz);
                    out_indices[3 * t + k] = out_v;
                }
            }
        }
        return static_cast<int>(out_indices.size() / 3);
    }
};

static BooleanEngine g_engine;

} // namespace ultra_bool

// ============================================================================
// EMSCRIPTEN C-ABI EXPORTS
// ============================================================================

WASM_EXPORT void engine_reset() {
    ultra_bool::g_engine.reset_inputs();
}

WASM_EXPORT uint32_t engine_add_mesh(const float* pos, uint32_t v_count,
                                     const uint32_t* idx, uint32_t i_count) {
    return ultra_bool::g_engine.add_mesh(pos, v_count, idx, i_count);
}

WASM_EXPORT int engine_evaluate_csg(const uint8_t* bytecode, uint32_t bc_len, float crease_angle_deg) {
    return ultra_bool::g_engine.evaluate_csg(bytecode, bc_len, crease_angle_deg);
}

WASM_EXPORT const float* engine_get_positions_ptr() {
    return ultra_bool::g_engine.out_positions.data();
}

WASM_EXPORT uint32_t engine_get_vertex_count() {
    return static_cast<uint32_t>(ultra_bool::g_engine.out_positions.size() / 3);
}

WASM_EXPORT const float* engine_get_normals_ptr() {
    return ultra_bool::g_engine.out_normals.data();
}

WASM_EXPORT const uint32_t* engine_get_indices_ptr() {
    return ultra_bool::g_engine.out_indices.data();
}

WASM_EXPORT uint32_t engine_get_index_count() {
    return static_cast<uint32_t>(ultra_bool::g_engine.out_indices.size());
}

// ============================================================================
// BUILT-IN NATIVE STRESS TEST SUITE (Compile with -DRUN_STRESS_TEST)
// ============================================================================
#ifdef RUN_STRESS_TEST
#include <iostream>
#include <chrono>
#include <iomanip>

struct TestMesh {
    std::vector<float> pos;
    std::vector<uint32_t> idx;
};

static TestMesh make_box(float cx, float cy, float cz, float sx, float sy, float sz) {
    float hx = sx * 0.5f, hy = sy * 0.5f, hz = sz * 0.5f;
    TestMesh m;
    m.pos = {
        cx-hx, cy-hy, cz-hz,  cx+hx, cy-hy, cz-hz,  cx+hx, cy+hy, cz-hz,  cx-hx, cy+hy, cz-hz,
        cx-hx, cy-hy, cz+hz,  cx+hx, cy-hy, cz+hz,  cx+hx, cy+hy, cz+hz,  cx-hx, cy+hy, cz+hz
    };
    m.idx = {
        0,2,1, 0,3,2,  4,5,6, 4,6,7,  0,1,5, 0,5,4,
        2,3,7, 2,7,6,  0,4,7, 0,7,3,  1,2,6, 1,6,5
    };
    return m;
}

static TestMesh make_sphere(float cx, float cy, float cz, float r, int wseg, int hseg) {
    TestMesh m;
    constexpr float PI = 3.14159265358979323846f;
    for (int y = 0; y <= hseg; ++y) {
        float v = float(y) / float(hseg);
        float phi = v * PI;
        for (int x = 0; x <= wseg; ++x) {
            if (y == 0) {
                m.pos.push_back(cx); m.pos.push_back(cy + r); m.pos.push_back(cz);
            } else if (y == hseg) {
                m.pos.push_back(cx); m.pos.push_back(cy - r); m.pos.push_back(cz);
            } else {
                int wx = (x == wseg) ? 0 : x;
                float u = float(wx) / float(wseg);
                float theta = u * 2.0f * PI;
                m.pos.push_back(cx - r * std::cos(theta) * std::sin(phi));
                m.pos.push_back(cy + r * std::cos(phi));
                m.pos.push_back(cz + r * std::sin(theta) * std::sin(phi));
            }
        }
    }
    int row = wseg + 1;
    for (int y = 0; y < hseg; ++y) {
        for (int x = 0; x < wseg; ++x) {
            uint32_t a = y * row + x;
            uint32_t b = a + 1;
            uint32_t c = (y + 1) * row + x;
            uint32_t d = c + 1;
            if (y != 0)        { m.idx.push_back(a); m.idx.push_back(d); m.idx.push_back(b); }
            if (y != hseg - 1) { m.idx.push_back(a); m.idx.push_back(c); m.idx.push_back(d); }
        }
    }
    return m;
}

struct Audit {
    uint32_t V = 0, E = 0, F = 0, boundary = 0, non_manifold = 0, nans = 0;
    double volume = 0.0;
};

static Audit audit_output() {
    const float* pos = engine_get_positions_ptr();
    uint32_t vc = engine_get_vertex_count();
    const uint32_t* idx = engine_get_indices_ptr();
    uint32_t ic = engine_get_index_count();

    Audit a;
    a.V = vc; a.F = ic / 3;
    for (uint32_t i = 0; i < vc * 3; ++i) {
        if (!std::isfinite(pos[i])) a.nans++;
    }
    std::unordered_map<uint64_t, uint32_t> he;
    he.reserve(ic);
    auto key_of = [](uint32_t u, uint32_t v) { return (uint64_t(u) << 32) | v; };
    for (uint32_t t = 0; t < a.F; ++t) {
        uint32_t i0 = idx[3*t], i1 = idx[3*t+1], i2 = idx[3*t+2];
        double x0 = pos[3*i0], y0 = pos[3*i0+1], z0 = pos[3*i0+2];
        double x1 = pos[3*i1], y1 = pos[3*i1+1], z1 = pos[3*i1+2];
        double x2 = pos[3*i2], y2 = pos[3*i2+1], z2 = pos[3*i2+2];
        a.volume += (x0*(y1*z2 - z1*y2) + y0*(z1*x2 - x1*z2) + z0*(x1*y2 - y1*x2)) / 6.0;
        he[key_of(i0, i1)]++; he[key_of(i1, i2)]++; he[key_of(i2, i0)]++;
    }
    for (const auto& kv : he) {
        uint32_t u = uint32_t(kv.first >> 32), v = uint32_t(kv.first & 0xFFFFFFFFu);
        if (u > v && he.count(key_of(v, u))) continue;
        a.E++;
        uint32_t c1 = kv.second;
        uint32_t c2 = he.count(key_of(v, u)) ? he.at(key_of(v, u)) : 0;
        if (c1 + c2 == 1) a.boundary++;
        else if (c1 + c2 > 2) a.non_manifold++;
    }
    return a;
}

static bool run_case(const char* name, const std::vector<TestMesh>& meshes,
                     const std::vector<uint8_t>& bc, double expected_vol, double tol = 1e-2) {
    engine_reset();
    for (const auto& m : meshes) {
        engine_add_mesh(m.pos.data(), uint32_t(m.pos.size() / 3), m.idx.data(), uint32_t(m.idx.size()));
    }
    auto t0 = std::chrono::high_resolution_clock::now();
    int tris = engine_evaluate_csg(bc.data(), uint32_t(bc.size()), 0.0f);
    auto t1 = std::chrono::high_resolution_clock::now();
    double ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
    Audit a = audit_output();
    bool ok = (tris > 0) && (a.nans == 0) && (a.boundary == 0) && (a.non_manifold == 0)
           && (expected_vol < 0.0 || std::fabs(a.volume - expected_vol) <= tol);
    std::cout << (ok ? "[PASS] " : "[FAIL] ") << std::left << std::setw(32) << name
              << " | " << std::fixed << std::setprecision(2) << std::setw(6) << ms << " ms"
              << " | F=" << std::setw(5) << a.F
              << " | Bnd=" << a.boundary << " NM=" << a.non_manifold
              << " | Vol=" << std::setprecision(4) << a.volume << "\n";
    return ok;
}

int main() {
    using namespace ultra_bool;
    bool all_ok = true;
    std::vector<uint8_t> sub_bc   = {OP_PUSH_MESH, 0, OP_PUSH_MESH, 1, OP_SUB};
    std::vector<uint8_t> union_bc = {OP_PUSH_MESH, 0, OP_PUSH_MESH, 1, OP_OR};

    all_ok &= run_case("1. Standard Box - Box",
        {make_box(0,0,0, 2,2,2), make_box(0.5f,0.5f,0.5f, 2,2,2)}, sub_bc, 8.0 - 3.375);

    all_ok &= run_case("2. Coplanar Flush Union",
        {make_box(0,0,0, 2,2,2), make_box(1,0,0, 2,2,2)}, union_bc, 12.0);

    all_ok &= run_case("3. Coplanar Flush Subtract",
        {make_box(0,0,0, 2,2,2), make_box(1,0,0, 2,2,2)}, sub_bc, 4.0);

    all_ok &= run_case("4. Micro-Offset Grazing",
        {make_box(0,0,0, 2,2,2), make_box(0.5f,0.0001f,0.0001f, 2,2,2)}, sub_bc, -1.0);

    all_ok &= run_case("5. Sphere(48x36) - Box",
        {make_sphere(0,0,0, 1.0f, 48, 36), make_box(0.4f,0,0, 1.2f,0.8f,2.5f)}, sub_bc, -1.0);

    std::vector<TestMesh> swiss;
    swiss.push_back(make_box(0, 0, 0, 4, 4, 4));
    std::vector<uint8_t> swiss_bc = {OP_PUSH_MESH, 0};
    for (int i = 0; i < 10; ++i) {
        float x = -1.5f + 0.33f * i;
        float y = (i % 2 == 0) ? 0.5f : -0.5f;
        swiss.push_back(make_box(x, y, 0, 0.25f, 0.25f, 5.0f));
        swiss_bc.push_back(OP_PUSH_MESH);
        swiss_bc.push_back(static_cast<uint8_t>(i + 1));
        swiss_bc.push_back(OP_SUB);
    }
    all_ok &= run_case("6. N-ary 10-Cut Single-Pass", swiss, swiss_bc, -1.0);

    return all_ok ? 0 : 1;
}
#endif
