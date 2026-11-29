#pragma once
// The static world's triangles on the CPU, for queries other than drawing (a title's sound: how far the walls are,
// whether there is a ceiling). Any backend: the draws the title calls static world geometry in world coordinates
// (gpu::ao::g_eligible, the same test the Metal baked AO uses) are read once each per scene with DrawTriangles on the
// thread that issues them, and a bounding volume hierarchy over all of the scene's triangles so far is rebuilt in the
// background as more arrive. Off until a title enables it, so it costs nothing otherwise.
#include <atomic>
#include <cstdint>

namespace gpu {
struct State;
namespace geo {

inline std::atomic<bool> g_enabled{false};

// on the thread that issues draws, before they are queued (gpu/render_thread.cpp)
void Note(const State& s, uint32_t prim, uint32_t start, uint32_t count, const uint8_t* indices);

// any thread: the distance along dir (unit length) from origin to the nearest triangle within max_dist, or a negative
// value for none (or no geometry yet)
float Ray(const float origin[3], const float dir[3], float max_dist);

// the scene the hierarchy is of (gpu::ao::g_scene, 0 none) and how many triangles it holds
uint32_t Scene();
uint64_t Triangles();

}  // namespace geo
}  // namespace gpu
