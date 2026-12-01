#pragma once
#include <algorithm>
#include <array>
#include <cstdint>
#include <memory>
#include <vector>

// Everything the title handed to the XDK Direct3D API, as the API defines it. The renderer translates
// this to D3D12; nothing here models the console's GPU.
namespace gpu {

// ultrawide 2D: guest pixels from the frame's left or right edge that a vertex may be and still count as on it
// (DrawSpan, the shaders' 1.5, the reference renderer)
constexpr float kEdgeNear = 1.5f;

// D3DRS indices of the XDK 5849 build this title links, taken from its own tables
enum : uint32_t {
    kRsDeferredFirst = 92,
    kRsFogEnable = 92,
    kRsFogTableMode = 93,
    kRsFogStart = 94,
    kRsFogEnd = 95,
    kRsFogDensity = 96,
    kRsRangeFogEnable = 97,
    kRsWrap0 = 98,
    kRsLighting = 102,
    kRsSpecularEnable = 103,
    kRsLocalViewer = 104,
    kRsColorVertex = 105,
    kRsSpecularMaterialSource = 110,
    kRsDiffuseMaterialSource = 111,
    kRsAmbientMaterialSource = 112,
    kRsEmissiveMaterialSource = 113,
    kRsAmbient = 115,
    kRsPointSize = 116,
    kRsPointSizeMin = 117,
    kRsPointSpriteEnable = 118,
    kRsPointScaleEnable = 119,
    kRsPointScaleA = 120,
    kRsPointScaleB = 121,
    kRsPointScaleC = 122,
    kRsPointSizeMax = 123,
    kRsPresentationInterval = 127,
    kRsComplexFirst = 136,
    kRsPsTextureModes = 136,
    kRsVertexBlend = 137,
    kRsFogColor = 138,
    kRsFillMode = 139,
    kRsBackFillMode = 140,
    kRsTwoSidedLighting = 141,
    kRsNormalizeNormals = 142,
    kRsZEnable = 143,
    kRsStencilEnable = 144,
    kRsStencilFail = 145,
    kRsFrontFace = 146,
    kRsCullMode = 147,
    kRsTextureFactor = 148,
    kRsZBias = 149,
    kRsLogicOp = 150,
    kRsEdgeAntiAlias = 151,
    kRsMultiSampleAntiAlias = 152,
    kRsMultiSampleMask = 153,
    kRsMultiSampleMode = 154,
    kRsMultiSampleRenderTargetMode = 155,
    kRsShadowFunc = 156,
    kRsLineWidth = 157,
    kRsSampleAlpha = 158,
    kRsDxt1NoiseEnable = 159,
    kRsYuvEnable = 160,
    kRsOcclusionCullEnable = 161,
    kRsStencilCullEnable = 162,
    kRsRopZCmpAlwaysRead = 163,
    kRsRopZRead = 164,
    kRsDoNotCullUncompressed = 165,
    kRsMax = 166,
};

// Simple render states reach the API as (method, value) pairs; the method is the key the XDK's own
// D3DSIMPLERENDERSTATEENCODE table assigns to each state.
enum : uint32_t {
    kMAlphaTestEnable = 0x300,
    kMBlendEnable = 0x304,
    kMDitherEnable = 0x310,
    kMAlphaFunc = 0x33C,
    kMAlphaRef = 0x340,
    kMSrcBlend = 0x344,
    kMDestBlend = 0x348,
    kMBlendColor = 0x34C,
    kMBlendOp = 0x350,
    kMZFunc = 0x354,
    kMColorWriteEnable = 0x358,
    kMZWriteEnable = 0x35C,
    kMStencilWriteMask = 0x360,
    kMStencilFunc = 0x364,
    kMStencilRef = 0x368,
    kMStencilMask = 0x36C,
    kMStencilZFail = 0x374,
    kMStencilPass = 0x378,
    kMShadeMode = 0x37C,
    kMSolidOffsetEnable = 0x338,
    kMSlopeScale = 0x384,
    kMDepthOffset = 0x388,
    kMPsAlphaInputs = 0x260,     // 8
    kMPsFinalAbcd = 0x288,
    kMPsFinalEfgh = 0x28C,
    kMPsConstant0 = 0xA60,       // 8
    kMPsConstant1 = 0xA80,       // 8
    kMPsAlphaOutputs = 0xAA0,    // 8
    kMPsRgbInputs = 0xAC0,       // 8
    kMPsCompareMode = 0x17F8,
    kMPsFinalConstant0 = 0x1E20,
    kMPsFinalConstant1 = 0x1E24,
    kMPsRgbOutputs = 0x1E40,     // 8
    kMPsCombinerCount = 0x1E60,
    kMPsDotMapping = 0x1E74,
    kMPsInputTexture = 0x1E78,
    kMDepthClipControl = 0x1D78,
    // visibility tests, sent as raw commands rather than render states
    kMClearReport = 0x17C8,
    kMCountEnable = 0x17CC,
    kMGetReport = 0x17D0,
    // vertex shader constants, sent as raw commands: the slot to load, then a window of 32 dwords (8 constants)
    kMConstantLoad = 0x1EA4,
    kMConstant = 0xB80,
    kMConstantEnd = 0xC00,
};

// texture stage state indices
enum : uint32_t {
    kTssAddressU = 0, kTssAddressV, kTssAddressW, kTssMagFilter, kTssMinFilter, kTssMipFilter, kTssMipLodBias,
    kTssMaxMipLevel, kTssMaxAnisotropy, kTssColorKeyOp, kTssColorSign, kTssAlphaKill, kTssColorOp, kTssColorArg0,
    kTssColorArg1, kTssColorArg2, kTssAlphaOp, kTssAlphaArg0, kTssAlphaArg1, kTssAlphaArg2, kTssResultArg,
    kTssTextureTransformFlags, kTssBumpEnvMat00, kTssBumpEnvMat01, kTssBumpEnvMat11, kTssBumpEnvMat10,
    kTssBumpEnvLScale, kTssBumpEnvLOffset, kTssTexCoordIndex, kTssBorderColor, kTssColorKeyColor, kTssCount = 32
};

struct VertexShader {
    uint32_t handle = 0;       // guest handle, record address | 1
    std::vector<uint32_t> decl;
    std::vector<uint32_t> program;  // 4 dwords per instruction
    uint32_t program_type = 0;      // 0x2078 vertex, 0x7378 state, 0x7778 read/write
    uint64_t hash = 0;
    // stream layout parsed from the declaration: register -> stream, offset, type
    struct Input {
        int stream = -1;
        uint32_t offset = 0;
        uint32_t type = 0;  // D3DVSDT
    };
    std::array<Input, 16> inputs{};
    std::array<uint32_t, 16> stream_stride{};  // bytes consumed per stream by the declaration
    std::vector<std::pair<uint32_t, std::array<float, 4>>> constants;  // D3DVSD_CONST tokens
    mutable int screen = -1;  // gpu::ScreenDraw's answer for the program, -1 not yet asked
    mutable int matrix = -2;  // gpu::MatrixProgram's, -2 not yet asked
};

struct PixelShader {
    uint32_t handle = 0;
    uint32_t def[0xF0 / 4] = {};  // D3DPIXELSHADERDEF
};

struct Viewport {
    uint32_t x = 0, y = 0, w = 640, h = 480;
    float min_z = 0, max_z = 1;
};

struct Surface {
    uint32_t header = 0;  // guest D3DSurface
    uint32_t data = 0, format = 0, size = 0;
    // format and size describe it rather than its header: an in-between frame's replay of a draw, with the size its target had
    // when drawn (a title may describe another size in the same header later in the step)
    bool as_drawn = false;
    // a front buffer only: a title showing its frames blended (SetFrameBlend; Direct3D 12): how much of this image
    // over the last one, and whether the image is a new one
    float blend = 1;
    bool blend_new = false;
};

// a v register's value before a title sets one: colours 1, the rest 0 0 0 1
inline std::array<std::array<float, 4>, 16> DefaultVertexAttributes() {
    std::array<std::array<float, 4>, 16> a{};
    for (size_t r = 0; r < a.size(); r++) a[r] = r == 3 ? std::array<float, 4>{1, 1, 1, 1} : std::array<float, 4>{0, 0, 0, 1};
    return a;
}

struct State {
    std::array<uint32_t, 0x800> simple{};  // simple render states indexed by method / 4
    // the value a v register holds when a draw gives it no stream: the last one pushed (SetVertexData4f and its kin), which
    // the hardware keeps (True Crime sets v3 and v4 to 1 before its meshes and relies on them: its health bars were black)
    // (here, between simple and textures: render_thread.cpp sends State in ranges, and a field outside them never arrives)
    std::array<std::array<float, 4>, 16> vattr = DefaultVertexAttributes();
    // SetDepthClipPlanes for vertex programs, in depth buffer units, when a title has set them: outside them nothing draws
    // (True Crime's far city is clipped this way short of the camera, or it covers the buildings near it)
    bool depth_clip = false;
    float depth_clip_near = 0, depth_clip_far = 0;
    std::array<uint32_t, kRsMax> rs{};     // deferred and complex render states by D3DRS
    std::array<std::array<uint32_t, kTssCount>, 4> tss{};
    std::array<uint32_t, 4> textures{};    // guest D3DBaseTexture pointers
    std::array<uint32_t, 4> palettes{};    // guest D3DPalette pointers, the colours of the stage's P8 texture
    struct Stream {
        uint32_t vb = 0;  // guest D3DVertexBuffer
        uint32_t stride = 0;
    };
    std::array<Stream, 16> streams{};
    // SetVertexShaderInput: streams that replace streams, with the attribute layout below
    std::array<Stream, 16> input_streams{};
    uint32_t index_buffer = 0, index_data = 0, base_vertex = 0;
    // SetVertexShaderInput: while set, draws read their attributes by this layout (the stream offsets added) from
    // input_streams, in place of the vertex shader's declaration and SetStreamSource's streams
    bool input_active = false;
    std::array<VertexShader::Input, 16> input_layout{};
    uint32_t vs_handle = 0;  // programmable when bit 0 set, otherwise an FVF
    std::shared_ptr<VertexShader> vs;
    std::shared_ptr<PixelShader> ps;
    std::array<std::array<float, 4>, 192> vsc{};  // hardware order: D3D register + 96
    // the render thread's count of vsc's changes, 0 when not counted (no render thread): a backend compares vsc then.
    // The render thread sets it after applying each state change (the title's own copy stays 0)
    uint64_t vsc_gen = 0;
    std::array<std::array<float, 4>, 16> psc{};
    Viewport viewport;
    Surface rt, zs;
    uint32_t scissor_count = 0;
    std::array<uint32_t, 4 * 8> scissors{};
    // fixed function
    std::array<std::array<float, 16>, 512> transforms{};  // by D3DTRANSFORMSTATETYPE
    std::array<float, 17> material{};
    std::array<std::array<uint32_t, 26>, 8> lights{};  // D3DLIGHT8
    uint32_t light_enable = 0;                         // bit per light
    float ss_offset_x = 0, ss_offset_y = 0;
    // the target's pixels per pixel drawn: D3DRS_MULTISAMPLEMODE (the back buffer) or _RENDERTARGETMODE (another
    // target) asking for more samples than the target was made with. The console then draws the target as a smaller
    // one, each pixel covering aa_x by aa_y of its samples (EoN's particles: 4X on its 640x480 buffer, drawn 320x240
    // and stretched). Positions, the viewport and scissors are in those larger pixels.
    uint32_t aa_x = 1, aa_y = 1;
    // the samples a console pixel holds on the bound target: a visibility test counts samples, not pixels (PGR2 divides
    // its counts by its multisample count, 2 on its 2X back buffer); the back buffer's made samples, else 1
    uint32_t count_samples = 1;
    // ultrawide: a game hook spreads the 2D being drawn wider than the 4:3 frame (a 4:3 HUD laid out at 16:9): each
    // draw moved by squeeze_shift guest pixels (a left panel left, a right one right, set per element) as it is
    // squeezed, its shape kept; no corner is kept on the frame's edges meanwhile (a letter's edge may fall on one)
    bool squeeze_beyond = false;
    // a game hook turns the draws whose stage 0 texture has this format (D3DFORMAT, the header's format byte; 0 none)
    // into a black clear of the target: EoN's menu movie (YUY2) behind the title art, which the console never shows; on
    // ultrawide it showed at the sides, or a stale picture did without it (the title clears nothing)
    uint32_t blank_format = 0;
    float squeeze_shift = 0;
    // a game hook draws full screen 2D of this shape (a 4:3 movie: 4/3; 0 none): screen space draws spanning the frame, and
    // with pillar_format set only those whose stage 0 texture has that format (the header's format byte), are squeezed
    // whole to it about the centre, pillarboxed instead of stretched across a wider frame
    float pillar_aspect = 0;
    uint32_t pillar_format = 0;
    // a game hook's shape for the 2D being drawn now, in place of GameInfo::hud_aspect (0 that): on a wider frame screen
    // space draws are squeezed into the centred part of it (gpu::HudSqueeze; PGR2's title 2D, laid out 4:3, over a 16:9
    // attract demo)
    float hud_aspect = 0;
    // set with pillar_aspect: such a picture is enlarged about the centre until it fills the frame's width (its top and
    // bottom cropped) instead of pillarboxed: not stretched, and nothing left uncovered at the sides
    bool pillar_fill = false;
    // ultrawide: the 2D being drawn is drawn past the frame's edge by a game hook to fill a margin of the squeezed picture:
    // clipped to that margin instead of the squeezed viewport (-1 left, 1 right, 0 no)
    int squeeze_margin = 0;
    float zscale = 16777215.0f;  // depth buffer units per 1.0
    // 1 / the projection's far w, as the XDK's SetTransform derives it (0x1C34A0). W-buffered, the fixed function and
    // pretransformed vertices have w scaled by zscale * inv_wfar (0x1C0FC0 folds it into the matrix, 0x1C0300 into
    // the pass-through program's c0.w); a vertex program's w is its own
    float inv_wfar = 1.0f;
    // what the title was drawing when it made the draw (gpu::g_pass_tag at the draw, set on the title's thread): the render
    // thread runs behind the title, so a game's globals read there describe a later draw, not this one
    uint32_t pass_tag = 0;
};
// set by a title's hooks on its own thread around a pass, copied into the D3D layer's State at every draw
inline uint32_t g_pass_tag = 0;

// Xbox point sprites (D3DRS_POINTSPRITEENABLE) give their coordinates to texture stage 3 alone, and a title drawing
// them through the fixed function sets its texture and operations on stage 3 (NightFire's snow: stage 0 still held
// the last draw's texture, which the flakes showed). The host draws such a draw with stage 3 as its first stage and
// stage 3 off (Cxbx-Reloaded does the same); a pixel shader names its stages itself. Returns that draw's state
// (a copy, per thread) or null when the draw is left as it is.
inline const State* PointSpriteStages(const State& s, uint32_t prim) {
    if (prim != 1 || !s.rs[kRsPointSpriteEnable] || s.ps || !s.textures[3]) return nullptr;
    thread_local std::unique_ptr<State> t;
    if (!t) t = std::make_unique<State>();
    *t = s;
    t->textures[0] = s.textures[3];
    t->palettes[0] = s.palettes[3];
    t->tss[0] = s.tss[3];
    t->textures[3] = 0;
    t->palettes[3] = 0;
    t->tss[3][kTssColorOp] = 1;  // D3DTOP_DISABLE
    t->tss[3][kTssAlphaOp] = 1;
    return t.get();
}

// what a title's code may change about one draw: g_draw_filter, set before the first frame, sees each draw's state
// (on the render thread when there is one) and may drop its depth test or the draw
// DrawAdjust::self_lamps: one light's depth map of the draw's own object. matrix, inv_size and map as self_matrix,
// 1 / self_size and self_map; weight, the share of the colour its shadow takes
constexpr uint32_t kSelfLamps = 16;
struct SelfLamp {
    float matrix[16] = {};
    float weight = 0, inv_size = 0;
    uint32_t map = 0;
};

// DrawAdjust::motion: how a pixel's place in this frame's view was placed in the last frame's. Matrices are of row
// vectors, view space to view space. proj: the projection's x and y scales and offsets (m00, m11, m20, m21), and
// proj_was the last frame's (a replay camera zooms); depth: the
// far plane, then the clip w's m23 and m33; the depth buffer's 0..1 is the view depth over the far plane. still: for
// what stands still. A pixel inside box_lo to box_hi once taken by a car's to_car into the car's own frame moves by that
// car's move instead, except one below box_lo.w that faces along the car's up axis (the road under it). valid false: no
// last frame (the first, or after a cut)
constexpr uint32_t kMotionCars = 8;
struct MotionSet {
    float proj[4] = {}, proj_was[4] = {}, depth[4] = {}, box_lo[4] = {}, box_hi[4] = {}, still[16] = {};
    struct Car {
        float to_car[16] = {}, move[16] = {};
    } car[kMotionCars];
    uint32_t cars = 0;
    bool valid = false;
};

struct DrawAdjust {
    bool depth_test = true;
    bool skip = false;
    int32_t depth_bias = 0;  // added to the polygon offset, in 24 bit depth units; negative draws nearer
    // the draw, for a filter that reads its vertices: indices (16 bit, base_vertex added) or from start, count of them
    uint32_t start = 0, count = 0;
    const uint8_t* indices = nullptr;
    uint32_t stage3 = 0;  // a guest texture in place of stage 3's, for this draw alone
    // ray traced reflections, on a backend that has them (Metal). frame: the frames presented so far, set for the filter
    uint64_t frame = 0;
    // trace_scene: the draw's triangles (input register 0, to the world by trace_world: 3 rows of 4) join this frame's
    // scene, which the next frame's reflections are traced against. A hit is shaded as the draw is: stage 0's texture
    // at input register 2's coordinates times trace_uv, times trace_colour (rgb) lit at each vertex from trace_light (xyz
    // toward the light, w the share of the colour shown unlit) by input register 1's normal, plus the cube along the
    // ray reflected there, trace_colour.a of it (scaled by the texture's alpha unless trace_glass)
    // trace_draw: the draw's number in the frame's scene (the filter's count); trace_self: a traced draw's own number
    // in the last frame's scene, 1 up (0 none). The backend groups a scene's draws into objects (the largest first,
    // each other draw joining the one whose bounds hold its centre) and a ray passes through its own object's triangles
    bool trace_scene = false, trace_glass = false;
    uint32_t trace_draw = 0, trace_self = 0;
    uint64_t trace_mesh = 0;  // the same vertices as every draw with this key (0 none): the backend keeps them
    float trace_world[12] = {}, trace_colour[4] = {}, trace_light[4] = {}, trace_uv = 0;
    // trace_reflect: stage 3's cube is read along a ray traced against the last frame's scene first, the cube where it
    // hits nothing. The ray starts at the pixel's place in that scene, trace_from (3 rows of 4) of (x w, y w, w, 1) with x
    // and y the console pixel and w the pixel's own, and goes along stage 3's direction turned by trace_turn (3 rows of
    // 4, w unused); trace_range: the longest ray, and how far from the pixel it starts
    bool trace_reflect = false;
    float trace_from[12] = {}, trace_turn[12] = {}, trace_range[2] = {};
    // raster_w: a W-buffered draw's depth from w at its vertices, interpolated across the screen (never nearer than the
    // pixel's own w), in place of the pixel shader writing it: early depth tests and hidden surface removal then skip
    // its hidden pixels (a traced car's rays among them)
    bool raster_w = false;
    // self_map: the draw shadows itself in the sun from this guest depth texture, on a backend that has it (Metal).
    // self_from: the pixel's place in the view the map was drawn for (3 rows of 4) of (x w, y w, w, 1), as trace_from;
    // self_matrix: that place (and 1) to the map, four dot products: x and y in the map's texels (self_size across) and
    // the depth in D16 units, all over the fourth. In place of stage 1's depth comparison where the draw has one (the
    // title's own sun shadow, applied as its combiners apply it), else the diffuse colour (v0) times it. self_tune: how
    // far the compared place moves along the surface's normal and toward the light, and the filter's tap spacing, all in
    // map texels; [3] how much of the light the shadow takes (0 to 1). self_debug 1: the shadow alone as the colour
    uint32_t self_map = 0;
    float self_from[12] = {}, self_matrix[16] = {}, self_tune[4] = {}, self_size = 0, self_debug = 0;
    // self_lamps: in place of self_map, up to kSelfLamps lights' maps (self_lamp_count of them, kept by the caller until the
    // frame is drawn): v0 times 1 less each one's weight where it is shadowed. self_from and self_tune as above, [3] on
    // the weights
    const SelfLamp* self_lamps = nullptr;
    uint32_t self_lamp_count = 0;
    // lights: a vertex program's draw lit by up to 4 more point or spot lights, added to its diffuse colour (oD0) before
    // it is clamped. Each light is 4 constants from hardware register lights_reg on: place (xyz, w its reach), colour
    // (rgb, w the fade: full to reach - fade, 0 at reach), way (xyz, the spot's middle; 0 for a point light) and the
    // spot (x the cosine of its full core, y of its edge). In the space of input register lights_place (a place) with
    // lights_normal the normal there (normalised in the shader)
    uint8_t lights = 0, lights_reg = 0, lights_place = 0, lights_normal = 1;
    // lens: this draw (a title's depth of field blend, its stage 0 texture the depth buffer) is not made: a backend that
    // has it (gpu::g_lens_blur_ready) blurs the colour target as a lens would instead. Depths as the depth buffer holds
    // them, 0 to 1: sharp from lens_near to lens_far. lens_radius: the widest blur's radius, a share of the target's
    // height. lens_debug 1: each pixel's blur size shown in place of the picture
    bool lens = false;
    float lens_near = 0, lens_far = 1, lens_radius = 0;
    uint32_t lens_debug = 0;
    // motion: the frame's motion, kept by the caller until the frame is drawn; for a title's depth of field blend as lens,
    // with it or not. motion_shutter over 0: the colour target is motion blurred after the lens blur, or after the draw
    // itself where lens is false, each pixel smeared along that share of its motion since the last frame (0.5: a film
    // camera's half open shutter). motion_debug (with lens), in place of the
    // lens blur: 1 the motion as colours (hue its way, strength its length), 2 the cars' pixels tinted, 3 red how far the
    // last frame carried over by the motion is from this one, green how far it is as it was, blue 1 on a car's pixels
    // (0.5 where the pixel was outside the last frame); 4 as 3, green how far with the cars taken to stand still
    const MotionSet* motion = nullptr;
    float motion_shutter = 0;
    uint32_t motion_debug = 0;
    uint32_t LightsKey() const {
        return lights ? uint32_t(std::min<uint8_t>(lights, 4)) | uint32_t(lights_reg) << 8 | uint32_t(lights_place & 15) << 16 |
                            uint32_t(lights_normal & 15) << 20
                      : 0;
    }
};
// The D3D layer's marks of what it changed in its one State since the render thread last took it: State::simple and State::vsc
// (8 KB and 3 KB, most of what is compared each draw) by 64 byte block. The render thread (render_thread.cpp SendState) then
// compares only the marked blocks of those two; the rest of the state is compared whole as before. A draw from any other State
// (a replayed push buffer, a copy) is compared whole and makes the next one whole too. XBE_STATE_MARKS=0: off
struct StateMarks {
    const State* state = nullptr;  // the D3D layer's
    uint64_t simple[2] = {};       // 128 blocks of State::simple
    uint64_t vsc = 0;              // 48 blocks of State::vsc
    bool all = true;               // compare everything at the next send
};
inline StateMarks g_state_marks;
inline void MarkSimple(uint32_t method) {
    const uint32_t b = (method >> 2) / 16;
    if (b < 128) g_state_marks.simple[b >> 6] |= 1ull << (b & 63);
}
inline void MarkVsc(uint32_t reg, uint32_t count = 1) {
    for (uint32_t r = reg; r < reg + count && r < 192; r++) g_state_marks.vsc |= 1ull << (r / 4);
}
inline void MarkAllState(const State* state) {
    g_state_marks.state = state;
    g_state_marks.all = true;
}

using DrawFilter = void (*)(const State&, DrawAdjust&);
inline DrawFilter g_draw_filter = nullptr;
// a draw with DrawAdjust::stage3 goes through the backend again with this copy of its state, and no second filter
inline thread_local bool g_draw_filtered = false;
inline const State* WithStage3(const State& s, uint32_t texture) {
    thread_local std::unique_ptr<State> t;
    if (!t) t = std::make_unique<State>();
    *t = s;
    t->textures[3] = texture;
    t->palettes[3] = 0;
    return t.get();
}

}  // namespace gpu
