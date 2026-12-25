// Headless checks of CRESSim-MPM against known physics and the behaviours that
// the paper shows (Figs. 4-9, 12). Lines: "CHECK,<group>,<name>,<PASS|FAIL>,<text>".
//   group paper   : behaviour shown or stated in the paper, conservation, contact
//   group physics : quantities that depend on the grid scaling, the material law
//                   and the mesh SDF
// Lines "INFO,<name>,<text>" were added later and are not judged.
// Usage: checks <folder with the .obj files>
#include <algorithm>
#include <cmath>
#include <cstdarg>
#include <cstdio>
#include <cstdlib>
#include <functional>
#include <random>
#include <string>
#include <vector>

#include <Eigen/Dense>

#include "mls_mpm_algorithm.h"
#include "obj_loader.h"
#include "particle_object.h"
#include "pb_mpm_algorithm.h"
#include "simulation_factory.h"
#include "standard_mpm_algorithm.h"
#include "transform.h"

using namespace crmpm;
using V3 = Eigen::Vector3d;

static int gTotal[2] = {0, 0}, gPassed[2] = {0, 0};

static void report(int group, const char *name, bool ok, const char *fmt, ...)
{
    char text[512];
    va_list a;
    va_start(a, fmt);
    std::vsnprintf(text, sizeof(text), fmt, a);
    va_end(a);
    gTotal[group]++;
    gPassed[group] += ok;
    std::printf("CHECK,%s,%s,%s,%s\n", group ? "physics" : "paper", name, ok ? "PASS" : "FAIL", text);
    std::fflush(stdout);
}

enum Solver
{
    MLS,
    PB,
    STD
};
static const char *NAME[] = {"MLS", "PB", "Standard"};
static const MpmSolverType GPU[] = {MpmSolverType::eGpuMlsMpmSolver, MpmSolverType::eGpuPbMpmSolver, MpmSolverType::eGpuStandardMpmSolver};
static const MpmSolverType CPU[] = {MpmSolverType::eCpuMlsMpmSolver, MpmSolverType::eCpuPbMpmSolver, MpmSolverType::eCpuStandardMpmSolver};

static float4 lame(float E, float nu)
{
    return make_float4(E * nu / ((1 + nu) * (1 - 2 * nu)), E / (2 * (1 + nu)), 0, 0);
}

// PB-MPM relaxation: 100 in the authors' examples; PB_RELAXATION overrides it.
static const float gPbRelaxation = std::getenv("PB_RELAXATION") ? std::atof(std::getenv("PB_RELAXATION")) : 100.0f;

struct World
{
    SimulationFactory *factory;
    Scene *scene;
    int n = 0;

    World(Solver s, float g, const Vec3f &lo, const Vec3f &hi, float cell = 0.2f, bool gpu = true, ShapeContactModel model = ShapeContactModel::eKinematic, float h = 0)
    {
        factory = createFactory(20000, 8, 8, 200000, true);
        SceneDesc d;
        d.solverType = gpu ? GPU[s] : CPU[s];
        d.numMaxParticles = 20000;
        d.gravity = Vec3f(0, -g, 0);
        d.gridBounds = Bounds3(lo, hi);
        d.gridCellSize = cell;
        d.solverIntegrationStepSize = h > 0 ? h : s == PB ? 0.02f : 0.002f;
        d.solverIterations = 20;
        d.contactModel = model;
        scene = factory->createScene(d);
    }
    ~World() { releaseFactory(factory); }

    ParticleObject *box(Solver s, V3 c, float half, float E = 5e5f)
    {
        Geometry *g = factory->createGeometry(GeometryType::eBox, make_float4(half, half, half, 0));
        ParticleObjectDesc d;
        d.particleSpacing = 0.1f;
        d.particleMass = 1.0f;
        d.geometry = g;
        d.position = Vec3f(c.x(), c.y(), c.z());
        d.rotation = Quat();
        d.invScale = Vec3f(1, 1, 1);
        d.materialType = ParticleMaterialType::eCoRotational;
        d.materialParams = s == PB ? make_float4(gPbRelaxation, 0.9f, 0, 0) : lame(E, 0.4f);
        ParticleObject *o = factory->createParticleObject(d);
        o->addToScene(*scene);
        n = scene->getNumAllocatedParticles();
        return o;
    }
    V3 x(int i)
    {
        const float4 &p = scene->getParticleData().positionMass[i];
        return V3(p.x, p.y, p.z);
    }
    double m(int i) { return scene->getParticleData().positionMass[i].w; }
    V3 v(int i)
    {
        const Vec3f &p = scene->getParticleData().velocity[i];
        return V3(p.x(), p.y(), p.z());
    }
    void setVelocity(const std::function<V3(V3)> &f)
    {
        for (int i = 0; i < n; ++i)
        {
            V3 a = f(x(i));
            scene->getParticleData().velocity[i] = Vec3f(a.x(), a.y(), a.z());
        }
        scene->markDirty(SceneDataDirtyFlags::eParticleVelocity);
    }
    double mass()
    {
        double s = 0;
        for (int i = 0; i < n; ++i)
            s += m(i);
        return s;
    }
    V3 com()
    {
        V3 s = V3::Zero();
        for (int i = 0; i < n; ++i)
            s += m(i) * x(i);
        return s / mass();
    }
    V3 momentum()
    {
        V3 s = V3::Zero();
        for (int i = 0; i < n; ++i)
            s += m(i) * v(i);
        return s;
    }
    V3 angular()
    {
        V3 c = com(), s = V3::Zero();
        for (int i = 0; i < n; ++i)
            s += m(i) * (x(i) - c).cross(v(i));
        return s;
    }
    void step(float dt = 0.02f)
    {
        scene->advance(dt);
        scene->fetchResults();
    }
    Shape *shape(Geometry *g, ShapeType t, V3 p, Quat q = Quat(), float fatten = 0.0f)
    {
        ShapeDesc d;
        d.type = t;
        d.transform.position = Vec3f(p.x(), p.y(), p.z());
        d.transform.rotation = q;
        d.invScale = Vec3f(1, 1, 1);
        d.sdfSmoothDistance = 0.0f;
        d.sdfFatten = fatten;
        d.drag = 1.0f; // factor on the remaining tangential velocity: 1 = no drag
        d.friction = 0.0f;
        d.comInvMass = make_float4(0, 0, 0, 0);
        d.inertiaInv0 = make_float4(0, 0, 0, 0);
        d.inertiaInv1 = make_float4(0, 0, 0, 0);
        Shape *s = factory->createShape(*g, d);
        scene->addShape(s);
        return s;
    }
};

static Transform pose(V3 p, Quat q = Quat())
{
    Transform t;
    t.position = Vec3f(p.x(), p.y(), p.z());
    t.rotation = q;
    return t;
}

static const Vec3f LO(-3, -3, -3), HI(3, 3, 3);

static void svdCheck()
{
    std::mt19937 rng(1);
    std::normal_distribution<float> N(0, 0.3f);
    double worstRec = 0, worstSv = 0;
    const int count = 100000;
    for (int k = 0; k < count; ++k)
    {
        Mat3x3f A, U, S, V; // F = I + noise, the kind of matrix the solvers decompose
        Eigen::Matrix3f e;
        for (int i = 0; i < 3; ++i)
            for (int j = 0; j < 3; ++j)
                A(i, j) = e(i, j) = (i == j) + N(rng);
        svd3(A, U, V, S);
        Mat3x3f R = U * S * V;
        Eigen::Matrix3f r;
        Eigen::Vector3f sv;
        for (int i = 0; i < 3; ++i)
        {
            sv(i) = std::fabs(S(i, i));
            for (int j = 0; j < 3; ++j)
                r(i, j) = R(i, j);
        }
        std::sort(sv.data(), sv.data() + 3, std::greater<float>());
        Eigen::Vector3f ref = Eigen::JacobiSVD<Eigen::Matrix3f>(e).singularValues();
        worstRec = std::max<double>(worstRec, (r - e).norm() / e.norm());
        worstSv = std::max<double>(worstSv, (sv - ref).norm() / ref.norm());
    }
    report(0, "svd", worstRec < 1e-2 && worstSv < 1e-2, "%d matrices I+N(0;0.3): worst relative error U*S*Vt %.2e; singular values vs Eigen %.2e (limit 1e-2)", count, worstRec, worstSv);
}

static void freeFall(Solver s)
{
    World w(s, 9.81f, LO, HI);
    w.box(s, V3(0, 1.5, 0), 0.5f);
    V3 c0 = w.com();
    for (int i = 0; i < 30; ++i)
        w.step();
    V3 d = w.com() - c0;
    const double h = s == PB ? 0.02 : 0.002, n = std::round(0.6 / h);
    const double lo = 9.81 * h * h * n * (n - 1) / 2, hi = 9.81 * h * h * n * (n + 1) / 2;
    const bool ok = -d.y() > 0.99 * lo && -d.y() < 1.01 * hi && std::hypot(d.x(), d.z()) < 1e-3;
    report(0, (std::string("free_fall_") + NAME[s]).c_str(), ok, "0.6 s: fell %.4f m; g*t^2/2 = %.4f; first-order integration %.4f to %.4f (limit 1%%); sideways %.1e m", -d.y(), 9.81 * 0.18, lo, hi, std::hypot(d.x(), d.z()));
}

static void momentum(Solver s)
{
    World w(s, 0.0f, LO, HI);
    w.box(s, V3(0, 0, 0), 0.5f);
    const V3 c = w.com();
    w.setVelocity([&](V3 p) { V3 r = p - c; return V3(1.0 + 0.5 * r.x(), 0.5 - 0.3 * r.z(), -0.2 + 0.4 * r.y()); });
    const double m0 = w.mass();
    const V3 p0 = w.momentum();
    for (int i = 0; i < 25; ++i)
        w.step();
    const double dm = std::fabs(w.mass() - m0) / m0, dp = (w.momentum() - p0).norm() / p0.norm();
    report(0, (std::string("mass_momentum_") + NAME[s]).c_str(), dm < 1e-6 && dp < 1e-3, "0.5 s in free flight: relative change of mass %.1e; linear momentum %.1e (limit 1e-3)", dm, dp);
}

static void resting(Solver s)
{
    World w(s, 9.81f, Vec3f(-3, -1, -3), HI);
    w.box(s, V3(0, 0.7, 0), 0.5f);
    Shape *plane = w.shape(w.factory->createGeometry(GeometryType::ePlane, make_float4(0, 0, 0, 0)), ShapeType::eDynamic, V3(0, 0, 0));
    double fy = 0;
    std::vector<V3> before(w.n);
    for (int i = 0; i < 200; ++i)
    {
        for (int j = 0; i == 199 && j < w.n; ++j)
            before[j] = w.x(j);
        w.step();
        if (i >= 150)
            fy += plane->getShapeForce().y / 0.02 / 50;
    }
    double speed = 0, low = 1e9;
    for (int i = 0; i < w.n; ++i)
    {
        speed += w.v(i).norm() / w.n;
        low = std::min(low, w.x(i).y());
    }
    double moved = 0; // PB-MPM adds g*dt to the stored velocity after moving the particles
    for (int i = 0; i < w.n; ++i)
        moved += (w.x(i) - before[i]).norm() / 0.02 / w.n;
    std::printf("INFO,resting_contact_%s,mean speed from the displacement in the last step %.4f m/s (stored velocity of PB-MPM already holds g*dt of the next step)\n", NAME[s], moved);
    const double weight = w.mass() * 9.81;
    report(0, (std::string("resting_contact_") + NAME[s]).c_str(), std::fabs(-fy / weight - 1) < 0.05 && speed < 0.02 && low > -0.02,
           "4 s on a plane: contact force %.0f N vs weight %.0f N (limit 5%%); mean speed %.4f m/s (limit 0.02); lowest particle %.4f m (limit -0.02)", -fy, weight, speed, low);
}

static void coupling(Solver s, ShapeContactModel model)
{
    // Free space: a rigid sphere hits a floating soft block. The rigid body is
    // integrated here, as Unity does in the paper (Sec. V-C), from the impulse.
    const double M[] = {500, 2000, 8000};
    double vEnd[3], worst = 0;
    char detail[256];
    int len = 0;
    for (int k = 0; k < 3; ++k)
    {
        World w(s, 0.0f, LO, HI, 0.2f, true, model);
        w.box(s, V3(0, 0, 0), 0.5f);
        Geometry *g = w.factory->createGeometry(GeometryType::eSphere, make_float4(0.5, 0, 0, 0));
        ShapeDesc d;
        d.type = ShapeType::eDynamic;
        V3 p(-1.3, 0, 0), v(1, 0, 0);
        d.transform = pose(p);
        d.sdfSmoothDistance = 0;
        d.comInvMass = make_float4(0, 0, 0, 1.0 / M[k]);
        const float ii = 1.0 / (0.4 * M[k] * 0.25);
        d.inertiaInv0 = make_float4(ii, ii, ii, 0);
        d.inertiaInv1 = make_float4(0, 0, 0, 0);
        Shape *ball = w.factory->createShape(*g, d);
        w.scene->addShape(ball);
        const float h = s == PB ? 0.02f : 0.002f;
        for (int i = 0; i < (int)std::round(1.0 / h); ++i)
        {
            p += v * h;
            ball->setKinematicTarget(pose(p), h);
            w.step(h);
            const float4 &f = ball->getShapeForce(); // momentum given to the body
            v += V3(f.x, f.y, f.z) / M[k];
        }
        const V3 total = w.momentum() + M[k] * v;
        const double change = (total - V3(M[k], 0, 0)).norm() / M[k];
        worst = std::isfinite(change) ? std::max(worst, change) : INFINITY; // NaN must not pass
        vEnd[k] = v.x();
        len += std::snprintf(detail + len, sizeof(detail) - len, "%s%.0f kg: ball %.3f soft %.3f m/s", k ? "; " : "", M[k], v.x(), w.momentum().x() / w.mass());
    }
    const bool ok = worst < 0.02 && vEnd[0] < vEnd[1] && vEnd[1] < vEnd[2] && vEnd[2] < 1;
    const std::string name = std::string(model == ShapeContactModel::eKinematic ? "two_way_coupling_" : "coupling_effective_mass_") + NAME[s];
    if (model == ShapeContactModel::eKinematic)
        report(0, name.c_str(), ok, "worst change of total momentum %.2e (limit 2e-2); %s (heavier ball must slow down less)", worst, detail);
    else
        std::printf("INFO,%s,worst change of total momentum %.2e; %s (experimental upstream; not judged)\n", name.c_str(), worst, detail);
}

// The first version of the cutting and thread checks put the blade or the line
// exactly on a layer of grid nodes (as examples/example_cutting does). They are kept
// and judged; "off" repeats them in a general position and is reported as INFO.
static void extra(double off, const std::string &name, bool ok, const char *fmt, ...)
{
    char text[512];
    va_list a;
    va_start(a, fmt);
    std::vsnprintf(text, sizeof(text), fmt, a);
    va_end(a);
    if (off == 0)
        report(0, name.c_str(), ok, "%s", text);
    else
        std::printf("INFO,%s_off_grid,%s with the same limits; %s\n", name.c_str(), ok ? "PASS" : "FAIL", text);
}

static void slicing(Solver s, double off = 0)
{
    // Two halves slide in opposite directions along the cutting plane.
    double keep[2];
    for (int cut = 0; cut < 2; ++cut)
    {
        World w(s, 0.0f, LO, HI);
        w.box(s, V3(0, 0, 0), 0.5f);
        std::vector<int> side(w.n);
        for (int i = 0; i < w.n; ++i)
            side[i] = w.x(i).y() > off ? 1 : -1;
        w.setVelocity([&](V3 p) { return V3(p.y() > off ? 0.5 : -0.5, 0, 0); });
        if (cut)
            w.shape(w.factory->createGeometry(GeometryType::eQuadSlicer, make_float4(2, 2, 0, 0)), ShapeType::eKinematic, V3(0, off, 0), Quat(), 0.1f);
        for (int i = 0; i < 15; ++i)
            w.step();
        double v[2] = {0, 0}, c[2] = {0, 0};
        for (int i = 0; i < w.n; ++i)
        {
            v[side[i] > 0] += w.v(i).x();
            c[side[i] > 0]++;
        }
        keep[cut] = v[1] / c[1] - v[0] / c[0];
    }
    extra(off, std::string("cutting_plane_") + NAME[s], keep[1] > 0.8 && keep[0] < 0.5, "relative velocity of the halves after 0.3 s (1 at start): %.3f with the slicer (limit > 0.8); %.3f without (limit < 0.5)", keep[1], keep[0]);
}

static void loadMesh(ObjLoader &l, const std::string &file, TriangleMesh &m)
{
    l.load(file);
    m.points = l.getVertices().data();
    m.numPoints = l.getVertices().size();
    m.triangles = l.getTriangles().data();
    m.numTriangles = l.getTriangles().size() / 3;
}

static void spineEdge(Solver s, const std::string &assets, double off = 0)
{
    // Fig. 6: the blade (plane.obj) enters the block with its edge or its spine.
    double v[2];
    for (int spine = 0; spine < 2; ++spine)
    {
        World w(s, 0.0f, LO, HI);
        w.box(s, V3(0.3, 0, 0), 0.5f);
        ObjLoader l;
        TriangleMesh m;
        loadMesh(l, assets + "/plane.obj", m);
        SdfDesc d;
        d.cellSize = 0.1f;
        d.fatten = 0.2f;
        d.slicerSpineArea = make_float4(-1, 0, 0, -0.5);
        Geometry *g = w.factory->createGeometry(GeometryType::eTriangleMeshSlicer, m, d);
        Quat q = spine ? Quat(0, 1, 0, 0) : Quat();
        V3 p(-1.5, off, 0);
        Shape *blade = w.shape(g, ShapeType::eKinematic, p, q, 0.1f);
        for (int i = 0; i < 50; ++i)
        {
            p.x() += 0.01;
            blade->setKinematicTarget(pose(p, q), 0.02f);
            w.step();
        }
        v[spine] = w.momentum().x() / w.mass();
    }
    extra(off, std::string("spine_and_edge_") + NAME[s], v[1] > 2 * std::fabs(v[0]) && v[1] > 0.05, "blade at 0.5 m/s for 1 s; block pushed to %.4f m/s by the spine side and %.4f m/s by the edge side (limit: spine > 0.05 and > 2 x edge)", v[1], v[0]);
}

static void suture(Solver s, bool arc, double off = 0)
{
    // Fig. 9: needle (arc) and thread (line) move freely along their tangent only.
    double d[2];
    for (int lateral = 0; lateral < 2; ++lateral)
    {
        World w(s, 0.0f, LO, HI);
        w.box(s, V3(arc ? 1 : 0, 0, 0), 0.4f);
        const V3 c0 = w.com();
        Vec3f pts[2] = {Vec3f(-1.5, 0, 0), Vec3f(1.5, 0, 0)};
        Geometry *g = arc ? w.factory->createGeometry(GeometryType::eArc, make_float4(-3, 3, 0, 0))
                          : w.factory->createGeometry(GeometryType::eConnectedLineSegments, 2, pts);
        Shape *t = w.shape(g, ShapeType::eKinematic, V3(0, off, off), Quat(), 0.2f);
        V3 p(0, off, off);
        double a = 0;
        for (int i = 0; i < 25; ++i)
        {
            Quat q;
            if (lateral)
                p.y() += 0.01;
            else if (arc)
            {
                a += 0.01;
                q = Quat(0, std::sin(a / 2), 0, std::cos(a / 2));
            }
            else
                p.x() += 0.01;
            t->setKinematicTarget(pose(p, q), 0.02f);
            w.step();
        }
        d[lateral] = (w.com() - c0).norm();
    }
    extra(off, std::string(arc ? "needle_arc_" : "thread_line_") + NAME[s], d[1] > 5 * d[0] && d[1] > 0.05, "0.25 m motion moves the block %.4f m sideways and %.4f m along the tangent (limit: sideways > 0.05 and > 5 x tangent)", d[1], d[0]);
}

static void cpuGpu(Solver s)
{
    std::vector<V3> out[2];
    for (int gpu = 0; gpu < 2; ++gpu)
    {
        World w(s, 9.81f, Vec3f(-1.5, -1, -1.5), Vec3f(1.5, 2, 1.5), 0.2f, gpu == 1);
        w.box(s, V3(0, 0.6, 0), 0.5f);
        w.setVelocity([](V3) { return V3(0.3, -1, 0); });
        w.shape(w.factory->createGeometry(GeometryType::ePlane, make_float4(0, 0, 0, 0)), ShapeType::eStatic, V3(0, 0, 0));
        for (int i = 0; i < 15; ++i)
            w.step();
        for (int i = 0; i < w.n; ++i)
            out[gpu].push_back(w.x(i));
    }
    double e = 0;
    for (size_t i = 0; i < out[0].size(); ++i)
        e += (out[0][i] - out[1][i]).squaredNorm() / out[0].size();
    report(0, (std::string("cpu_gpu_agree_") + NAME[s]).c_str(), std::sqrt(e) < 1e-3, "impact on a plane 0.3 s: RMS distance between CPU and GPU particles %.2e m (limit 1e-3)", std::sqrt(e));
}

// ---------------------------------------------------------------- physics group

static void velocityGradient(Solver s, float dx)
{
    // One particle in a grid with the linear velocity field v = A x. The grid to
    // particle transfer must give back A (quadratic B-splines are exact here).
    const int N = 8;
    const float A[3][3] = {{0.3f, -0.5f, 0.2f}, {0.7f, -0.1f, 0.4f}, {-0.6f, 0.1f, 0.25f}};
    std::vector<float4> node(N * N * N);
    for (int k = 0; k < N; ++k)
        for (int j = 0; j < N; ++j)
            for (int i = 0; i < N; ++i)
            {
                const float x = i * dx, y = j * dx, z = k * dx;
                node[i + N * j + N * N * k] = make_float4(A[0][0] * x + A[0][1] * y + A[0][2] * z, A[1][0] * x + A[1][1] * y + A[1][2] * z, A[2][0] * x + A[2][1] * y + A[2][2] * z, 1);
            }
    ShapeData sh{};
    GeometryData ge{};
    GeometrySdfData sd{};
    float4 x = make_float4(3.3f * dx, 3.8f * dx, 4.1f * dx, 1);
    Vec3f v;
    Mat3x3f F = Mat3x3f::Identity(), C;
    const float h = 0.002f;
    const Vec3f lo, hi(7 * dx, 7 * dx, 7 * dx);
    const Vec3i dim(N, N, N);
    if (s == MLS)
        mlsMpmGridToParticle<false>(lo, hi, 1 / dx, dx, dim, h, node.data(), 0, nullptr, sh, ge, sd, x, v, F, C);
    else if (s == PB)
        pbMpmGridToParticle(lo, hi, 1 / dx, dx, dx * dx * dx, dim, h, node.data(), 0, nullptr, sh, ge, sd, x, v, C);
    else
        standardMpmGridToParticle<false>(lo, hi, 1 / dx, dim, h, node.data(), 0, nullptr, sh, ge, sd, x, v, F);
    Eigen::Matrix3d L, T;
    for (int i = 0; i < 3; ++i)
        for (int j = 0; j < 3; ++j)
        {
            T(i, j) = A[i][j];
            L(i, j) = s == STD ? (F(i, j) - (i == j)) / h : C(i, j);
        }
    const double err = (L - T).norm() / T.norm();
    const double scale = (L.cwiseProduct(T)).sum() / T.squaredNorm(), scaleT = (L.cwiseProduct(T.transpose())).sum() / T.squaredNorm();
    const double errScaled = (L - scale * T).norm() / T.norm(), errT = (L - scaleT * T.transpose()).norm() / T.norm();
    char name[64];
    std::snprintf(name, sizeof(name), "velocity_gradient_%s_cell_%.1f", NAME[s], dx);
    report(1, name, err < 0.01, "field v = A x: relative error of the gradient %.3f (limit 0.01); best fit %.3f x A (rest %.3f) or %.3f x A^T (rest %.3f)", err, scale, errScaled, scaleT, errT);
}

static void columnSag(Solver s, float dx)
{
    // Column between frictionless walls under gravity: u(y) = rho g (H y - y^2/2) / M,
    // M = lambda + 2 mu. The case with cell size 1 is the same column in other units
    // (lengths x 5, stiffness x 5): the relative sag must not change.
    const float k = dx / 0.2f, sp = 0.1f * k, H = 2.0f * k, E = 5e5f * k, rho = 1000;
    World w(s, 9.81f, Vec3f(0, 0, 0), Vec3f(8 * dx, 14 * dx, 8 * dx), dx);
    const int nx = 12, ny = 20, n = nx * nx * ny;
    unsigned int off = 0;
    w.scene->allocateParticles(n, off);
    w.n = n;
    std::vector<double> y0(n);
    int id = 0;
    for (int a = 0; a < nx; ++a)
        for (int b = 0; b < ny; ++b)
            for (int c = 0; c < nx; ++c, ++id)
            {
                y0[id] = (b + 0.5) * sp;
                w.scene->getParticleData().positionMass[id] = make_float4(dx + (a + 0.5f) * sp, dx + y0[id], dx + (c + 0.5f) * sp, rho * sp * sp * sp);
                w.scene->getParticleData().velocity[id] = Vec3f();
                w.scene->getParticleMaterialData().params0[id] = lame(E, 0.4f);
                w.scene->getParticleMaterialData().type[id] = ParticleMaterialType::eCoRotational;
                w.scene->getComputeInitialDataIndices().pushBack(id);
            }
    w.scene->setActiveMaskRange(off, n, 1);
    w.scene->markDirty(SceneDataDirtyFlags::eAll);
    const float4 L = lame(E, 0.4f);
    const double M = L.x + 2 * L.y;
    auto u = [&](double y) { return rho * 9.81 * (H * y - y * y / 2) / M; };
    double sag = 0, ref = 0;
    const int steps = 400;
    for (int i = 0; i < steps; ++i)
    {
        w.step();
        if (i < steps - 100)
            continue;
        double top = 0, low = 0;
        for (int j = 0; j < n; ++j)
        {
            const double d = y0[j] - (w.x(j).y() - dx);
            if (y0[j] > H - sp)
                top += d / (nx * nx);
            else if (y0[j] > 0.25 * H && y0[j] < 0.25 * H + sp)
                low += d / (nx * nx);
        }
        sag += (top - low) / 100;
    }
    ref = u(H - sp / 2) - u(0.25 * H + sp / 2);
    char name[64];
    std::snprintf(name, sizeof(name), "column_stiffness_%s_cell_%.1f", NAME[s], dx);
    report(1, name, std::fabs(sag / ref - 1) < 0.2, "sag between 1/4 height and top %.4f %% of the height; elastic theory %.4f %%: ratio %.2f (limit 0.8 to 1.2)", 100 * sag / H, 100 * ref / H, sag / ref);
}

static void materialLaw()
{
    Mat3x3f F = Mat3x3f::Identity(), sel, co, li;
    F(0, 0) = 1.3f;
    const float4 L = lame(5e5f, 0.4f);
    computeStress(L, ParticleMaterialType::eCoRotational, F, Mat3x3f(), 1.3f, 1.0f, sel);
    computeCoRotationalStress(F, L.x, L.y, co);
    computeLinearElasticStress(F, L.x, L.y, li);
    report(1, "corotational_material", std::fabs(sel(0, 0) / co(0, 0) - 1) < 0.01, "stretch 1.3: eCoRotational gives %.4e Pa; co-rotational law %.4e; linear elastic law %.4e (limit 1%% from the co-rotational law)", sel(0, 0), co(0, 0), li(0, 0));
}

static void meshSdf(const std::string &assets)
{
    World w(MLS, 0.0f, LO, HI);
    ObjLoader l;
    TriangleMesh m;
    loadMesh(l, assets + "/sphere.obj", m);
    SdfDesc d;
    d.cellSize = 0.1f;
    d.fatten = 0.2f;
    Geometry *g = w.factory->createGeometry(GeometryType::eTriangleMesh, m, d);
    std::mt19937 rng(2);
    std::uniform_real_distribution<float> U(-1.05f, 1.05f);
    double sum = 0, worst = 0;
    const int n = 20000;
    for (int i = 0; i < n; ++i)
    {
        const V3 p(U(rng), U(rng), U(rng));
        float4 r;
        g->queryPointSdf(Vec3f(p.x(), p.y(), p.z()), r);
        const double e = r.w - (p.norm() - 1);
        sum += e * e;
        worst = std::max(worst, std::fabs(e));
    }
    report(1, "mesh_distance_field", std::sqrt(sum / n) < 0.01, "sphere.obj (radius 1), field cell 0.1: distance error RMS %.4f; worst %.4f (limit RMS 0.01)", std::sqrt(sum / n), worst);
}

static void spin(Solver s)
{
    World w(s, 0.0f, LO, HI);
    w.box(s, V3(0, 0, 0), 0.5f);
    const V3 c = w.com();
    w.setVelocity([&](V3 p) { return V3(0, 0, 2).cross(p - c); });
    w.step();
    const double a = w.angular().z();
    for (int i = 0; i < 25; ++i)
        w.step();
    const double b = w.angular().z();
    if (s != MLS)
    {
        std::printf("INFO,angular_momentum_%s,free rotation at 2 rad/s: %.1f %% of the angular momentum left after 0.5 s\n", NAME[s], 100 * b / a);
        return;
    }
    report(1, "angular_momentum_MLS", b / a > 0.95 && b / a < 1.05, "free rotation at 2 rad/s: %.1f %% of the angular momentum left after 0.5 s (limit 95 %%; APIC transfers conserve it)", 100 * b / a);
}

static void resetObject()
{
    World w(MLS, 9.81f, LO, HI);
    ParticleObject *o = w.box(MLS, V3(0, 1.5, 0), 0.5f);
    for (int i = 0; i < 25; ++i)
        w.step();
    const double before = w.momentum().y() / w.mass();
    o->reset();
    w.step();
    const double after = w.momentum().y() / w.mass();
    report(1, "reset_object", std::fabs(after) < 0.4, "velocity %.2f m/s before ParticleObject::reset() and %.2f m/s one 0.02 s step after it (initial state is rest; limit 0.4)", before, after);
}

// ---------------------------------------------------------------- added later, not judged

// The same column (same metres, density and Young's modulus) with other cell sizes.
static void columnInMetres(Solver s, float dx, int nx)
{
    const float sp = dx / 2, H = 2.0f, E = 5e5f, rho = 1000;
    SimulationFactory *factory = createFactory(60000, 8, 8, 200000, true);
    SceneDesc d;
    d.solverType = GPU[s];
    d.numMaxParticles = 60000;
    d.gravity = Vec3f(0, -9.81f, 0);
    d.gridBounds = Bounds3(Vec3f(0, 0, 0), Vec3f((nx / 2 + 2) * dx, H + 5 * dx, (nx / 2 + 2) * dx));
    d.gridCellSize = dx;
    d.solverIntegrationStepSize = 0.001f;
    d.solverIterations = 20;
    Scene *scene = factory->createScene(d);
    const int ny = std::lround(H / sp), n = nx * nx * ny;
    unsigned int off = 0;
    scene->allocateParticles(n, off);
    std::vector<double> y0(n);
    int id = 0;
    for (int a = 0; a < nx; ++a)
        for (int b = 0; b < ny; ++b)
            for (int c = 0; c < nx; ++c, ++id)
            {
                y0[id] = (b + 0.5) * sp;
                scene->getParticleData().positionMass[id] = make_float4(dx + (a + 0.5f) * sp, dx + y0[id], dx + (c + 0.5f) * sp, rho * sp * sp * sp);
                scene->getParticleData().velocity[id] = Vec3f();
                scene->getParticleMaterialData().params0[id] = lame(E, 0.4f);
                scene->getParticleMaterialData().type[id] = ParticleMaterialType::eCoRotational;
                scene->getComputeInitialDataIndices().pushBack(id);
            }
    scene->setActiveMaskRange(off, n, 1);
    scene->markDirty(SceneDataDirtyFlags::eAll);
    double sag = 0;
    for (int i = 0; i < 500; ++i)
    {
        scene->advance(0.02f);
        scene->fetchResults();
        for (int j = 0; i >= 350 && j < n; ++j)
            if (y0[j] > H - sp)
                sag += (y0[j] - (scene->getParticleData().positionMass[j].y - dx)) / (nx * nx) / 150;
    }
    const float4 L = lame(E, 0.4f);
    const double y = H - sp / 2, ref = rho * 9.81 * (H * y - y * y / 2) / (L.x + 2 * L.y);
    std::printf("INFO,column_in_metres_%s_cell_%.1f_width_%d,2 m column with E = 5e5 Pa: the top sinks %.1f mm; elastic theory %.1f mm; ratio %.2f\n", NAME[s], dx, nx, 1000 * sag, 1000 * ref, sag / ref);
    releaseFactory(factory);
}

// A stretched particle that is also rotated: the stress must rotate with it, its norm must not change.
static void rotatedStress()
{
    const float4 L = lame(5e5f, 0.4f);
    for (int deg : {0, 10, 30})
    {
        const double a = deg * M_PI / 180;
        Eigen::Matrix3d R, T;
        R << std::cos(a), -std::sin(a), 0, std::sin(a), std::cos(a), 0, 0, 0, 1;
        const Eigen::Matrix3d Fe = R * Eigen::Vector3d(1.1, 1.0, 0.95).asDiagonal();
        Mat3x3f F, t;
        for (int i = 0; i < 9; ++i)
            F(i / 3, i % 3) = Fe(i / 3, i % 3);
        computeStress(L, ParticleMaterialType::eCoRotational, F, Mat3x3f(), 1, 1, t);
        for (int i = 0; i < 9; ++i)
            T(i / 3, i % 3) = t(i / 3, i % 3);
        const double J = Fe.determinant();
        const Eigen::Matrix3d ref = 2 * L.y * (Fe - R) * Fe.transpose() + L.x * J * (J - 1) * Eigen::Matrix3d::Identity();
        std::printf("INFO,corotational_rotated_%d,stretch 1.1 x 1 x 0.95 turned by %d degrees: stress norm %.3e Pa; co-rotational law %.3e Pa\n", deg, deg, T.norm(), ref.norm());
    }
}

// A stiff block (E = 1e6 Pa) on a plane: is the time step still small enough?
static void settling(Solver s, float h)
{
    World w(s, 9.81f, Vec3f(-3, -1, -3), HI, 0.2f, true, ShapeContactModel::eKinematic, h);
    w.box(s, V3(0, 0.7, 0), 0.5f, 1e6f);
    w.shape(w.factory->createGeometry(GeometryType::ePlane, make_float4(0, 0, 0, 0)), ShapeType::eStatic, V3(0, 0, 0));
    for (int i = 0; i < 400; ++i)
        w.step();
    double speed = 0, top = -9;
    for (int i = 0; i < w.n; ++i)
    {
        speed += w.v(i).norm() / w.n;
        top = std::max(top, w.x(i).y());
    }
    std::printf("INFO,settling_%s_step_%.0f_ms,block with E = 1e6 Pa after 8 s on a plane: mean speed %.4f m/s; top at %.3f m\n", NAME[s], 1000 * h, speed, top);
}

int main(int argc, char **argv)
{
    const std::string assets = argc > 1 ? argv[1] : "assets";
    svdCheck();
    for (Solver s : {MLS, PB, STD})
    {
        freeFall(s);
        momentum(s);
        resting(s);
        coupling(s, ShapeContactModel::eKinematic);
        cpuGpu(s);
    }
    coupling(MLS, ShapeContactModel::eEffectiveMass);
    for (Solver s : {MLS, PB}) // the standard solver has no slicer support
    {
        slicing(s);
        spineEdge(s, assets);
        suture(s, true);
        suture(s, false);
        slicing(s, 0.07);
        spineEdge(s, assets, 0.07);
        suture(s, true, 0.07);
        suture(s, false, 0.07);
    }
    for (float dx : {1.0f, 0.2f})
    {
        for (Solver s : {MLS, PB, STD})
            velocityGradient(s, dx);
        for (Solver s : {MLS, STD})
            columnSag(s, dx);
    }
    materialLaw();
    meshSdf(assets);
    for (Solver s : {MLS, PB, STD})
        spin(s);
    resetObject();
    for (Solver s : {MLS, STD})
    {
        for (float dx : {0.4f, 0.2f, 0.1f})
            columnInMetres(s, dx, 12);
        columnInMetres(s, 0.2f, 48);
        for (float h : {0.002f, 0.001f})
            settling(s, h);
    }
    rotatedStress();
    std::printf("SUMMARY,paper %d/%d,physics %d/%d\n", gPassed[0], gTotal[0], gPassed[1], gTotal[1]);
    return gPassed[0] == gTotal[0] ? 0 : 1;
}
