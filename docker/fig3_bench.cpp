// Per-step time against number of particles: the scene of tests/test_benchmark
// (Fig. 3 of the paper), for the four solver settings of the figure.
// Same scene, sizes, 100 steps of 0.02 s; wall-clock time instead of clock().
// Usage: fig3_bench <label> <repeats>   -> CSV on stdout, lines "FIG3,..."
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <ctime>

#include "particle_object.h"
#include "simulation_factory.h"
#include "transform.h"

using namespace crmpm;

struct Setting
{
    const char *name;
    MpmSolverType type;
    float dt;
    int iterations;
};

static void runOne(const char *label, const Setting &s, float invSize, int repeat)
{
#ifdef CRESSIM_V1
    SimulationFactory *factory = createFactory(4, 4, 15000, true);
#else
    SimulationFactory *factory = createFactory(1000000, 4, 4, 15000, true);
#endif
    SceneDesc sd;
    sd.solverType = s.type;
    sd.numMaxParticles = 1000000;
    sd.gravity = Vec3f(0, -1, 0);
    sd.gridBounds = Bounds3(Vec3f(-5.5, -5.5, -5.5), Vec3f(5.5, 5.5, 5.5));
    sd.gridCellSize = 0.2f;
    sd.solverIntegrationStepSize = s.dt;
    sd.solverIterations = s.iterations;
    Scene *scene = factory->createScene(sd);

    const float E = 5e5f, nu = 0.4f;
    const float lambda = (E * nu) / ((1 + nu) * (1 - 2 * nu));
    const float mu = E / (2 * (1 + nu));
    const bool pb = s.type == MpmSolverType::eGpuPbMpmSolver;

    Geometry *box = factory->createGeometry(GeometryType::eBox, make_float4(0.5, 0.5, 0.5, 0));
    ParticleObjectDesc po;
    po.particleSpacing = 0.1f;
    po.particleMass = 10;
    po.geometry = box;
    po.position = Vec3f();
    po.rotation = Quat();
    po.invScale = Vec3f(invSize, invSize, invSize);
    po.materialType = ParticleMaterialType::eCoRotational;
    po.materialParams = pb ? make_float4(100, 0.9f, 0, 0) : make_float4(lambda, mu, 0, 0);
    ParticleObject *obj = factory->createParticleObject(po);
    obj->addToScene(*scene);

    const auto t0 = std::chrono::steady_clock::now();
    const clock_t c0 = clock();
    for (int i = 0; i < 100; ++i)
    {
        scene->advance(0.02);
        scene->fetchResults();
    }
    const double cpu = 1000.0 * (clock() - c0) / CLOCKS_PER_SEC / 100;
    const double wall = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count() / 100;
    std::printf("FIG3,%s,%s,%u,%d,%.3f,%.3f\n", label, s.name, scene->getNumAllocatedParticles(), repeat, wall, cpu);
    std::fflush(stdout);

    box->release();
    obj->release();
    scene->release();
    releaseFactory(factory);
}

int main(int argc, char **argv)
{
    const char *label = argc > 1 ? argv[1] : "current";
    const int repeats = argc > 2 ? std::atoi(argv[2]) : 3;
    const Setting settings[] = {
        {"MLS", MpmSolverType::eGpuMlsMpmSolver, 0.002f, 20},
        {"PB10", MpmSolverType::eGpuPbMpmSolver, 0.02f, 10},
        {"PB20", MpmSolverType::eGpuPbMpmSolver, 0.02f, 20},
        {"STD", MpmSolverType::eGpuStandardMpmSolver, 0.002f, 20},
    };
    const float sizes[] = {1.0f, 0.2f, 0.15f, 0.13f, 0.12f, 0.11f, 0.1f};
    for (int r = 0; r < repeats; ++r)
        for (const Setting &s : settings)
            for (float z : sizes)
                runOne(label, s, z, r);
    return 0;
}
