// The static world's triangles on the CPU: gpu/world_geometry.h says what it is.
#include "gpu/world_geometry.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstring>
#include <functional>
#include <memory>
#include <mutex>
#include <thread>
#include <unordered_set>
#include <vector>

#include "core/log.h"
#include "gpu/baked_ao.h"
#include "gpu/state.h"
#include "gpu/vertex.h"
#include "kernel/kernel.h"

namespace gpu::geo {
namespace {

using Clock = std::chrono::steady_clock;

// a hierarchy over a scene's triangles: nodes in depth first order, a leaf's triangles a run of tri (9 floats each)
struct Node {
    float lo[3], hi[3];
    uint32_t first, count;  // a leaf: its triangles; an inner node: count 0, its right child at first (left is next)
};
struct Bvh {
    uint32_t scene = 0;
    std::vector<float> tri;
    std::vector<Node> nodes;
};

constexpr uint32_t kLeaf = 8;

void Build(Bvh& b) {
    const uint32_t n = uint32_t(b.tri.size() / 9);
    std::vector<uint32_t> order(n);
    std::vector<float> cen(size_t(n) * 3);
    for (uint32_t i = 0; i < n; i++) {
        order[i] = i;
        const float* t = &b.tri[size_t(i) * 9];
        for (int k = 0; k < 3; k++) cen[size_t(i) * 3 + k] = (t[k] + t[3 + k] + t[6 + k]) / 3;
    }
    b.nodes.clear();
    b.nodes.reserve(size_t(n) / kLeaf * 2 + 1);
    struct Job {
        uint32_t lo, hi, node;
    };
    std::vector<Job> stack;
    auto bound = [&](uint32_t lo, uint32_t hi, Node& nd) {
        for (int k = 0; k < 3; k++) nd.lo[k] = 1e30f, nd.hi[k] = -1e30f;
        for (uint32_t i = lo; i < hi; i++) {
            const float* t = &b.tri[size_t(order[i]) * 9];
            for (int v = 0; v < 3; v++)
                for (int k = 0; k < 3; k++) nd.lo[k] = std::min(nd.lo[k], t[v * 3 + k]), nd.hi[k] = std::max(nd.hi[k], t[v * 3 + k]);
        }
    };
    // depth first: a node's left child is the next node, its right one is placed once the left subtree is done
    std::function<void(uint32_t, uint32_t)> make = [&](uint32_t lo, uint32_t hi) {
        const uint32_t me = uint32_t(b.nodes.size());
        b.nodes.push_back({});
        bound(lo, hi, b.nodes[me]);
        if (hi - lo <= kLeaf) {
            b.nodes[me].first = lo, b.nodes[me].count = hi - lo;
            return;
        }
        int axis = 0;
        float ext = -1;
        for (int k = 0; k < 3; k++)
            if (b.nodes[me].hi[k] - b.nodes[me].lo[k] > ext) ext = b.nodes[me].hi[k] - b.nodes[me].lo[k], axis = k;
        const uint32_t mid = lo + (hi - lo) / 2;
        std::nth_element(order.begin() + lo, order.begin() + mid, order.begin() + hi,
                         [&](uint32_t x, uint32_t y) { return cen[size_t(x) * 3 + axis] < cen[size_t(y) * 3 + axis]; });
        make(lo, mid);
        b.nodes[me].first = uint32_t(b.nodes.size()), b.nodes[me].count = 0;
        make(mid, hi);
    };
    if (n) make(0, n);
    // the triangles in the leaves' order
    std::vector<float> sorted(b.tri.size());
    for (uint32_t i = 0; i < n; i++) std::memcpy(&sorted[size_t(i) * 9], &b.tri[size_t(order[i]) * 9], 36);
    b.tri.swap(sorted);
}

struct Store {
    std::mutex mu;
    std::condition_variable cv;
    uint32_t scene = 0;
    std::vector<float> all;      // every triangle of the scene so far
    size_t built = 0;            // how many floats of all the current hierarchy holds
    std::shared_ptr<const Bvh> bvh;
    bool started = false;
};
Store& S() {
    static Store s;
    return s;
}

void Worker() {
    Store& st = S();
    for (;;) {
        std::vector<float> copy;
        uint32_t scene;
        {
            std::unique_lock lock(st.mu);
            // rebuild when a tenth more has arrived, or anything after two seconds
            st.cv.wait_for(lock, std::chrono::seconds(2), [&] { return st.all.size() > st.built + st.built / 10 + 9 * 4096; });
            if (st.all.size() == st.built) continue;
            copy = st.all;
            scene = st.scene;
            st.built = st.all.size();
        }
        auto b = std::make_shared<Bvh>();
        b->scene = scene;
        b->tri = std::move(copy);
        const auto t0 = Clock::now();
        Build(*b);
        const double ms = std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
        std::lock_guard lock(st.mu);
        if (st.scene != scene) continue;
        LOGR_FIRST(8, "world geometry: scene %u, %zu triangles in %zu nodes, built in %.0f ms", scene, b->tri.size() / 9,
                   b->nodes.size(), ms);
        st.bvh = std::move(b);
    }
}

struct Key {
    uint32_t data, iaddr, count, base, prim, start;
    bool operator==(const Key&) const = default;
};
struct KeyHash {
    size_t operator()(const Key& k) const {
        uint64_t h = 1469598103934665603ull;
        const auto* p = reinterpret_cast<const uint8_t*>(&k);
        for (size_t i = 0; i < sizeof k; i++) h = (h ^ p[i]) * 1099511628211ull;
        return size_t(h);
    }
};

// Moller-Trumbore, both faces
inline float HitTri(const float* t, const float o[3], const float d[3], float best) {
    const float e1[3] = {t[3] - t[0], t[4] - t[1], t[5] - t[2]}, e2[3] = {t[6] - t[0], t[7] - t[1], t[8] - t[2]};
    const float p[3] = {d[1] * e2[2] - d[2] * e2[1], d[2] * e2[0] - d[0] * e2[2], d[0] * e2[1] - d[1] * e2[0]};
    const float det = e1[0] * p[0] + e1[1] * p[1] + e1[2] * p[2];
    if (std::fabs(det) < 1e-9f) return best;
    const float inv = 1 / det, s[3] = {o[0] - t[0], o[1] - t[1], o[2] - t[2]};
    const float u = (s[0] * p[0] + s[1] * p[1] + s[2] * p[2]) * inv;
    if (u < 0 || u > 1) return best;
    const float q[3] = {s[1] * e1[2] - s[2] * e1[1], s[2] * e1[0] - s[0] * e1[2], s[0] * e1[1] - s[1] * e1[0]};
    const float v = (d[0] * q[0] + d[1] * q[1] + d[2] * q[2]) * inv;
    if (v < 0 || u + v > 1) return best;
    const float dist = (e2[0] * q[0] + e2[1] * q[1] + e2[2] * q[2]) * inv;
    return dist > 1e-3f && dist < best ? dist : best;
}
inline bool HitBox(const Node& n, const float o[3], const float inv[3], float best) {
    float t0 = 0, t1 = best;
    for (int k = 0; k < 3; k++) {
        float a = (n.lo[k] - o[k]) * inv[k], b = (n.hi[k] - o[k]) * inv[k];
        if (a > b) std::swap(a, b);
        t0 = std::max(t0, a), t1 = std::min(t1, b);
        if (t0 > t1) return false;
    }
    return true;
}

}  // namespace

void Note(const State& s, uint32_t prim, uint32_t start, uint32_t count, const uint8_t* indices) {
    if (!g_enabled.load(std::memory_order_relaxed) || !ao::g_eligible || !ao::g_eligible(s)) return;
    const uint32_t scene = ao::g_scene.load(std::memory_order_relaxed);
    if (!scene) return;
    Store& st = S();
    static uint32_t current = 0;
    static std::unordered_set<Key, KeyHash> seen;
    if (scene != current) {
        current = scene;
        seen.clear();
        std::lock_guard lock(st.mu);
        st.scene = scene;
        st.all.clear();
        st.built = 0;
        st.bvh.reset();
        if (!st.started) {
            st.started = true;
            std::thread(Worker).detach();
        }
    }
    const Key key{kernel::R32(s.streams[0].vb + 4), indices ? uint32_t(indices - kernel::g_base) : 0, count, s.base_vertex, prim,
                  indices ? 0 : start};
    if (!seen.insert(key).second) return;
    thread_local std::vector<float> xyz;
    xyz.clear();
    if (!DrawTriangles(s, prim, start, count, indices, 0, xyz) || xyz.size() < 9) return;
    std::lock_guard lock(st.mu);
    if (st.scene != scene) return;
    st.all.insert(st.all.end(), xyz.begin(), xyz.end());
    st.cv.notify_one();
}

float Ray(const float o[3], const float d[3], float max_dist) {
    std::shared_ptr<const Bvh> b;
    {
        Store& st = S();
        std::lock_guard lock(st.mu);
        b = st.bvh;
    }
    if (!b || b->nodes.empty()) return -1;
    const float inv[3] = {1 / (std::fabs(d[0]) > 1e-12f ? d[0] : 1e-12f), 1 / (std::fabs(d[1]) > 1e-12f ? d[1] : 1e-12f),
                          1 / (std::fabs(d[2]) > 1e-12f ? d[2] : 1e-12f)};
    float best = max_dist;
    uint32_t stack[64];
    int sp = 0;
    stack[sp++] = 0;
    while (sp) {
        const Node& n = b->nodes[stack[--sp]];
        if (!HitBox(n, o, inv, best)) continue;
        if (n.count) {
            for (uint32_t i = 0; i < n.count; i++) best = HitTri(&b->tri[size_t(n.first + i) * 9], o, d, best);
            continue;
        }
        const uint32_t me = uint32_t(&n - b->nodes.data());
        if (sp < 62) stack[sp++] = n.first, stack[sp++] = me + 1;
    }
    return best < max_dist ? best : -1;
}

uint32_t Scene() {
    Store& st = S();
    std::lock_guard lock(st.mu);
    return st.bvh ? st.bvh->scene : 0;
}
uint64_t Triangles() {
    Store& st = S();
    std::lock_guard lock(st.mu);
    return st.bvh ? st.bvh->tri.size() / 9 : 0;
}

}  // namespace gpu::geo
