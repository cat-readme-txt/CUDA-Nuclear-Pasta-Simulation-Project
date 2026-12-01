#include <cuda_runtime.h>

#include "pasta_core.hpp"
#include "pasta_gpu_forces.cuh"

#include <algorithm>
#include <cmath>
#include <filesystem>
#include <iomanip>
#include <iostream>
#include <locale>
#include <sstream>
#include <stdexcept>
#include <utility>

namespace {

using namespace pasta;
namespace gp = pasta_gpu;

constexpr int step_threads = 256;
constexpr std::array<int, 5> tile_sizes{32, 64, 128, 256, 512};

void cuda_check(cudaError_t status) {
    if (status != cudaSuccess) throw std::runtime_error(cudaGetErrorString(status));
}

template <typename T>
class DeviceBuffer {
public:
    explicit DeviceBuffer(std::size_t count) {
        cuda_check(cudaMalloc(reinterpret_cast<void**>(&data_), count * sizeof(T)));
    }
    ~DeviceBuffer() { cudaFree(data_); }
    DeviceBuffer(const DeviceBuffer&) = delete;
    DeviceBuffer& operator=(const DeviceBuffer&) = delete;

    T* data() const { return data_; }

    void upload(const T* source, std::size_t count, std::size_t offset = 0) {
        cuda_check(cudaMemcpy(data_ + offset, source, count * sizeof(T), cudaMemcpyHostToDevice));
    }

    void download(T* destination, std::size_t count, std::size_t offset = 0) const {
        cuda_check(cudaMemcpy(destination, data_ + offset, count * sizeof(T), cudaMemcpyDeviceToHost));
    }

private:
    T* data_ = nullptr;
};

class Event {
public:
    Event() { cuda_check(cudaEventCreate(&event_)); }
    ~Event() { cudaEventDestroy(event_); }
    Event(const Event&) = delete;
    Event& operator=(const Event&) = delete;

    cudaEvent_t get() const { return event_; }

private:
    cudaEvent_t event_ = nullptr;
};

enum class Kernel { g1, g2 };

struct KernelConfig {
    Kernel kernel;
    int block;

    const char* name() const { return kernel == Kernel::g1 ? "g1" : "g2"; }
};

struct DeviceState {
    int count;
    double L, dt, mass, half_kick;
    double* xyz;
    double* velocity;
    double* force;
    double* potential;
    const int* species;
};

__global__ void forces_naive(DeviceState s, gp::Model model) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < s.count)
        gp::force_particle<true>(i, s.count, s.L, s.xyz, s.species, s.force, s.potential, model);
}

__global__ void forces_tiled(DeviceState s, gp::Model model) {
    extern __shared__ gp::Particle tile[];
    const int lane = threadIdx.x, width = blockDim.x;
    const int i = blockIdx.x * width + lane;
    const bool active = i < s.count;
    gp::Particle owned{};
    if (active) owned = gp::read_particle(i, s.count, s.xyz, s.species);
    gp::ForceSum sum{};

    for (int base = 0; base < s.count; base += width) {
        const int remaining = s.count - base;
        const int tile_count = remaining < width ? remaining : width;
        if (lane < tile_count)
            tile[lane] = gp::read_particle(base + lane, s.count, s.xyz, s.species);
        __syncthreads();
        if (active) {
            for (int j = 0; j < tile_count; ++j)
                if (base + j != i) gp::accumulate_pair<true>(owned, tile[j], s.L, model, sum);
        }
        __syncthreads(); // All threads must finish reading before any lane overwrites the tile.
    }
    if (active) gp::store_force<true>(i, s.count, sum, s.force, s.potential);
}

__global__ void first_kick_and_drift(DeviceState s) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= s.count) return;
    for (int k = 0; k < 3; ++k) {
        const int index = k * s.count + i;
        s.velocity[index] += s.half_kick * s.force[index];
        const double position = s.xyz[index] + s.dt * s.velocity[index];
        const double wrapped = position - s.L * floor(position / s.L);
        s.xyz[index] = (wrapped == 0.0 || wrapped >= s.L) ? 0.0 : wrapped;
    }
}

__global__ void second_kick(DeviceState s) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= s.count) return;
    for (int k = 0; k < 3; ++k) {
        const int index = k * s.count + i;
        s.velocity[index] += s.half_kick * s.force[index];
    }
}

template <bool Rescale>
__global__ void reduce_observables(DeviceState s, Observables* result, double target) {
    __shared__ Observables partial[step_threads];
    const int lane = threadIdx.x;
    Observables local{};
    for (int i = lane; i < s.count; i += step_threads) {
        const double vx = s.velocity[i], vy = s.velocity[s.count + i];
        const double vz = s.velocity[2 * s.count + i];
        local.kinetic += 0.5 * s.mass * (vx * vx + vy * vy + vz * vz);
        if constexpr (!Rescale) {
            local.potential += s.potential[i];
            local.px += s.mass * vx;
            local.py += s.mass * vy;
            local.pz += s.mass * vz;
        }
    }
    partial[lane] = local;
    __syncthreads();
    for (int stride = step_threads / 2; stride > 0; stride /= 2) {
        if (lane < stride) {
            const auto& source = partial[lane + stride];
            auto& destination = partial[lane];
            destination.kinetic += source.kinetic;
            if constexpr (!Rescale) {
                destination.potential += source.potential;
                destination.px += source.px;
                destination.py += source.py;
                destination.pz += source.pz;
            }
        }
        __syncthreads();
    }
    if constexpr (Rescale) {
        const double temperature = 2.0 * partial[0].kinetic / (3.0 * s.count - 3.0);
        const double scale = isfinite(temperature) && temperature > 0.0 ?
                                 sqrt(target / temperature) : NAN;
        for (int i = lane; i < 3 * s.count; i += step_threads)
            s.velocity[i] *= scale;
    } else if (lane == 0) {
        *result = partial[0];
    }
}

gp::Model device_model(const State& s) {
    const pasta::Model host = pasta::make_model(s);
    gp::Model model;
    model.a = s.model.a;
    model.width = s.model.width;
    model.lambda = s.model.lambda;
    model.cutoff = s.cutoff;
    for (std::size_t i = 0; i < host.pairs.size(); ++i) {
        const auto& pair = host.pairs[i];
        gp::Pair device_pair{pair.b, pair.k, 0.0, pair.cutoff_potential};
        device_pair.cutoff_force = gp::radial_force_at_cutoff(device_pair, model);
        model.pairs[i] = device_pair;
    }
    return model;
}

class GpuSimulation {
public:
    GpuSimulation(const State& s, KernelConfig config)
        : xyz_(3 * s.size()), velocity_(3 * s.size()), force_(3 * s.size()),
          potential_(s.size()), species_(s.size()), values_(1),
          device_{static_cast<int>(s.size()), s.box_length(), s.dt, s.model.mass,
                  s.dt / (2.0 * s.model.mass), xyz_.data(), velocity_.data(),
                  force_.data(), potential_.data(), species_.data()},
          model_(device_model(s)), config_(config) {
        const auto n = s.size();
        xyz_.upload(s.x.data(), n);
        xyz_.upload(s.y.data(), n, n);
        xyz_.upload(s.z.data(), n, 2 * n);
        velocity_.upload(s.vx.data(), n);
        velocity_.upload(s.vy.data(), n, n);
        velocity_.upload(s.vz.data(), n, 2 * n);
        species_.upload(s.species.data(), n);
        launch_forces(config_);
    }

    void launch_forces(KernelConfig config) const {
        const int blocks = (device_.count + config.block - 1) / config.block;
        if (config.kernel == Kernel::g1)
            forces_naive<<<blocks, config.block>>>(device_, model_);
        else
            forces_tiled<<<blocks, config.block, config.block * sizeof(gp::Particle)>>>
                (device_, model_);
        cuda_check(cudaGetLastError());
    }

    void advance(State& s) const {
        const int blocks = (device_.count + step_threads - 1) / step_threads;
        first_kick_and_drift<<<blocks, step_threads>>>(device_);
        cuda_check(cudaGetLastError());
        launch_forces(config_);
        second_kick<<<blocks, step_threads>>>(device_);
        cuda_check(cudaGetLastError());
        ++s.step;
        s.time += s.dt;
        if (rescale_due(s)) {
            reduce_observables<true><<<1, step_threads>>>(device_, values_.data(), target_temperature(s));
            cuda_check(cudaGetLastError());
        }
    }

    Observables observe() const {
        reduce_observables<false><<<1, step_threads>>>(device_, values_.data(), 0.0);
        cuda_check(cudaGetLastError());
        Observables values{};
        values_.download(&values, 1);
        return values;
    }

    void snapshot(State& s) const {
        const auto n = s.size();
        xyz_.download(s.x.data(), n);
        xyz_.download(s.y.data(), n, n);
        xyz_.download(s.z.data(), n, 2 * n);
        velocity_.download(s.vx.data(), n);
        velocity_.download(s.vy.data(), n, n);
        velocity_.download(s.vz.data(), n, 2 * n);
    }

    Forces forces() const {
        const auto n = static_cast<std::size_t>(device_.count);
        Forces values{std::vector<double>(n), std::vector<double>(n), std::vector<double>(n)};
        force_.download(values.x.data(), n);
        force_.download(values.y.data(), n, n);
        force_.download(values.z.data(), n, 2 * n);
        values.potential = observe().potential;
        return values;
    }

    double time_forces(KernelConfig config, int repeats) const {
        for (int i = 0; i < 3; ++i) launch_forces(config);
        const Event start, stop;
        cuda_check(cudaEventRecord(start.get()));
        for (int i = 0; i < repeats; ++i) launch_forces(config);
        cuda_check(cudaEventRecord(stop.get()));
        cuda_check(cudaEventSynchronize(stop.get()));
        float elapsed = 0.0F;
        cuda_check(cudaEventElapsedTime(&elapsed, start.get(), stop.get()));
        require(std::isfinite(elapsed) && elapsed > 0.0F, "CUDA event did not measure a positive time");
        return static_cast<double>(elapsed) / repeats;
    }

private:
    DeviceBuffer<double> xyz_, velocity_, force_, potential_;
    DeviceBuffer<int> species_;
    DeviceBuffer<Observables> values_;
    DeviceState device_;
    gp::Model model_;
    KernelConfig config_;
};

void print_device() {
    int device;
    cudaDeviceProp properties{};
    cuda_check(cudaGetDevice(&device));
    cuda_check(cudaGetDeviceProperties(&properties, device));
    std::cout << "GPU=" << properties.name << " CC=" << properties.major << '.' << properties.minor
              << " nvcc=" << __CUDACC_VER_MAJOR__ << '.' << __CUDACC_VER_MINOR__ << '\n';
}

int block_size(const std::string& text) {
    const auto value = parse_integer(text);
    for (int candidate : tile_sizes)
        if (value == static_cast<unsigned>(candidate)) return candidate;
    throw std::runtime_error("Use a block size of 32, 64, 128, 256 or 512");
}

KernelConfig kernel_config(const Options& options) {
    const std::string name = option_text(options, "--kernel", "g2");
    require(name == "g1" || name == "g2", "Use --kernel g1 or g2");
    return {name == "g1" ? Kernel::g1 : Kernel::g2,
            block_size(option_text(options, "--block", "256"))};
}

void run_gpu(State& s, const RunOptions& run, KernelConfig config) {
    print_device();
    std::cout << "Kernel=" << config.name() << " block=" << config.block << " FP64\n";
    const GpuSimulation gpu(s, config);
    RunLog log(run);
    Observables values = gpu.observe();
    log.record(s, values);
    for (std::uint64_t i = 0; i < run.steps; ++i) {
        gpu.advance(s);
        if ((i + 1) % run.log_every == 0 || i + 1 == run.steps) {
            values = gpu.observe();
            log.record(s, values);
        }
        if (run.should_checkpoint(s.step) && i + 1 < run.steps) {
            gpu.snapshot(s);
            save_checkpoint(s, run.checkpoint_path);
        }
    }
    gpu.snapshot(s);
    save_checkpoint(s, run.checkpoint_path);
    log.finish(s, values, run);
}

struct ForceErrors {
    double absolute = 0.0;
    double relative = 0.0;
    double zero_absolute = 0.0;
};

ForceErrors force_errors(const Forces& reference, const Forces& computed) {
    ForceErrors errors;
    for (const auto& components : {std::pair{&reference.x, &computed.x},
                                   std::pair{&reference.y, &computed.y},
                                   std::pair{&reference.z, &computed.z}}) {
        for (std::size_t i = 0; i < components.first->size(); ++i) {
            const double expected = (*components.first)[i], actual = (*components.second)[i];
            require(std::isfinite(expected) && std::isfinite(actual), "Nonfinite force");
            const double absolute = std::abs(expected - actual);
            errors.absolute = std::max(errors.absolute, absolute);
            if (expected == 0.0)
                errors.zero_absolute = std::max(errors.zero_absolute, absolute);
            else
                errors.relative = std::max(errors.relative, absolute / std::abs(expected));
        }
    }
    return errors;
}

double scaled_error(double expected, double actual) {
    require(std::isfinite(expected) && std::isfinite(actual), "Nonfinite comparison value");
    return std::abs(expected - actual) / std::max(1.0, std::abs(expected));
}

void check_forces(const Forces& reference, const Forces& computed, const char* label) {
    const auto e = force_errors(reference, computed);
    const double potential = scaled_error(reference.potential, computed.potential);
    std::cout << label << ": max force abs=" << e.absolute << " rel=" << e.relative
              << " abs_at_zero=" << e.zero_absolute << " scaled PE error=" << potential << '\n';
    require(e.relative < 1e-12 && e.zero_absolute <= 1e-12, "FP64 forces disagree");
    require(potential <= 1e-12, "FP64 potential energies disagree");
}

void test_short_trajectory(State initial, KernelConfig config) {
    State host = initial, device = initial;
    Forces forces = calculate_forces(host);
    const GpuSimulation gpu(initial, config);
    check_forces(forces, gpu.forces(), config.name());
    double maximum_energy_error = 0.0;
    double maximum_state_error = 0.0;
    for (int step = 1; step <= 128; ++step) {
        cpu_step(host, forces);
        gpu.advance(device);
        const auto cpu = observe_cpu(host, forces), cuda = gpu.observe();
        maximum_energy_error = std::max({maximum_energy_error,
            scaled_error(cpu.kinetic, cuda.kinetic), scaled_error(cpu.potential, cuda.potential),
            scaled_error(cpu.kinetic + cpu.potential, cuda.kinetic + cuda.potential)});
        if (step == 1) {
            gpu.snapshot(device);
            validate(device);
            for (const auto& axis : {std::pair{&host.x, &device.x},
                                     std::pair{&host.y, &device.y},
                                     std::pair{&host.z, &device.z}})
                for (std::size_t i = 0; i < host.size(); ++i)
                    maximum_state_error = std::max(maximum_state_error,
                        std::abs(minimum_image((*axis.first)[i] - (*axis.second)[i], host.box_length())));
            for (const auto& axis : {std::pair{&host.vx, &device.vx},
                                     std::pair{&host.vy, &device.vy},
                                     std::pair{&host.vz, &device.vz}})
                for (std::size_t i = 0; i < host.size(); ++i)
                    maximum_state_error = std::max(maximum_state_error,
                        scaled_error((*axis.first)[i], (*axis.second)[i]));
            require(host.step == device.step && same_bits(host.time, device.time),
                    "CPU and GPU clocks disagree");
        }
    }
    std::cout << config.name() << ": one-step state error=" << maximum_state_error
              << " max short-run scaled energy error=" << maximum_energy_error << '\n';
    require(maximum_state_error <= 1e-12, "One-step CPU/GPU state disagrees");
    require(maximum_energy_error <= 1e-10, "Short-run CPU/GPU energy disagrees");
}

std::string checkpoint_bytes(const State& state) {
    std::ostringstream bytes;
    write_checkpoint(state, bytes);
    return bytes.str();
}

State advance_and_download(State s, int steps, KernelConfig config) {
    const GpuSimulation gpu(s, config);
    for (int i = 0; i < steps; ++i) gpu.advance(s);
    gpu.snapshot(s);
    return s;
}

void test_restart(const State& initial, KernelConfig config, const std::string& path) {
    const State continuous = advance_and_download(initial, 2000, config);
    const auto expected = checkpoint_bytes(continuous);
    require(checkpoint_bytes(advance_and_download(initial, 2000, config)) == expected,
            "Same-device repeat changed checkpoint bytes");

    const State partial = advance_and_download(initial, 1000, config);
    save_checkpoint(partial, path);
    State restored = load_checkpoint(path, gpu_particle_limit);
    require(checkpoint_bytes(restored) == checkpoint_bytes(partial), "GPU checkpoint read changed bytes");
    const State resumed = advance_and_download(restored, 1000, config);
    require(checkpoint_bytes(resumed) == expected, "GPU resume changed final checkpoint bytes");

    if (initial.thermostat == "rescale") {
        for (const State* state : {&partial, &resumed})
            require(std::abs(measured_temperature(state->size(), kinetic_energy(*state)) -
                             target_temperature(*state)) < 1e-11, "GPU rescaling missed the target");
    }
    std::cout << "PASS: " << config.name() << ' ' << initial.thermostat
              << " same-device repeat and 2000 = 1000 + resume + 1000\n";
}

State make_gpu_test_state() {
    constexpr int count = 97;
    State s = make_initial_state(count, count / (32.0 * 32.0 * 32.0), 0.3, 4.0,
                                 0.125, 2.75, 13.0, 314159);
    const double L = s.box_length();
    // Isolated pairs exercise the strict component test without near-zero cancellation.
    // The first column straddles the box boundary, and 97 leaves an incomplete block.
    for (int i = 0; i < count - 1; ++i) {
        const int pair = i / 2, member = i % 2;
        s.x[i] = wrap(0.5 + 8.0 * (pair % 4) - 0.75 * member, L);
        s.y[i] = 0.5 + 8.0 * ((pair / 4) % 4) + 0.5 * member;
        s.z[i] = 0.5 + 8.0 * (pair / 16) + 1.25 * member;
    }
    s.x.back() = 28.0;
    s.y.back() = 28.0;
    s.z.back() = 24.0;
    std::fill(s.species.begin(), s.species.end(), 0);
    const auto protons = static_cast<std::size_t>(std::floor(s.proton_fraction * s.size()));
    s.species[3] = 1;
    std::fill_n(s.species.begin() + 4, protons - 1, 1);
    validate(s);
    return s;
}

void test_gpu(const Options& options) {
    check_options(options, {"--input", "--checkpoint"});
    print_device();
    const State initial = options.count("--input") ?
        load_checkpoint(options.at("--input"), cpu_particle_limit) : make_gpu_test_state();
    require(initial.thermostat == "nve" && initial.size() >= 2 && initial.step == 0,
            "Use the default test state or a step-zero NVE checkpoint");
    const std::string path = option_text(options, "--checkpoint", "checkpoints/gpu_test_restart.txt");
    if (options.count("--input"))
        require(std::filesystem::weakly_canonical(path) !=
                    std::filesystem::weakly_canonical(options.at("--input")),
                "Choose a separate test checkpoint output");

    const KernelConfig naive{Kernel::g1, 256};
    const KernelConfig tiled{Kernel::g2, 128};
    const GpuSimulation frozen(initial, naive);
    const auto reference = frozen.forces();
    for (int block : tile_sizes) {
        frozen.launch_forces({Kernel::g2, block});
        std::cout << "Tile " << block << ' ';
        check_forces(reference, frozen.forces(), "G1/G2");
    }
    test_short_trajectory(initial, naive);
    test_short_trajectory(initial, tiled);

    State anneal = initial;
    anneal.thermostat = "rescale";
    anneal.code_version = "M4-v1";
    anneal.schedule = {1.0, 20, 100, 1700};
    for (KernelConfig config : {naive, tiled}) {
        test_restart(initial, config, path);
        test_restart(anneal, config, path);
    }
    std::cout << "PASS: CUDA G1/G2 forces, Verlet, energy, annealing, determinism and restart\n";
}

State benchmark_state(const Options& options) {
    if (options.count("--input")) {
        require(!options.count("--n") && !options.count("--cutoff"),
                "A benchmark checkpoint supplies N and cutoff");
        return load_checkpoint(options.at("--input"), gpu_particle_limit);
    }
    const auto n = parse_integer(option_text(options, "--n", "4096"));
    require(n >= 2 && n <= gpu_particle_limit, "Benchmark N outside supported range");
    constexpr double density = 0.05;
    const double cutoff = options.count("--cutoff") ? parse_number(options.at("--cutoff")) :
                                                     std::min(6.0, 0.5 * std::cbrt(n / density));
    return make_initial_state(n, density, 0.3, 1.0, 0.5, cutoff, 10.0, 20261117);
}

void benchmark(const Options& options) {
    check_options(options, {"--input", "--n", "--cutoff", "--repeats", "--block", "--csv"});
    const auto repeats = parse_integer(option_text(options, "--repeats", "25"));
    require(repeats > 0 && repeats <= 10000, "Use 1 to 10000 benchmark repeats");
    const auto blocks = options.count("--block") ?
        std::vector<int>{block_size(options.at("--block"))} :
        std::vector<int>(tile_sizes.begin(), tile_sizes.end());
    const std::string path = option_text(options, "--csv", "checkpoints/g2_tiles.csv");
    if (options.count("--input"))
        require(std::filesystem::weakly_canonical(path) !=
                    std::filesystem::weakly_canonical(options.at("--input")),
                "Choose a separate benchmark CSV");

    print_device();
    const State state = benchmark_state(options);
    const KernelConfig baseline{Kernel::g1, 256};
    const GpuSimulation gpu(state, baseline);
    const double g1_ms = gpu.time_forces(baseline, static_cast<int>(repeats));
    const Forces reference = gpu.forces();
    std::ofstream csv(path);
    require(static_cast<bool>(csv), "Cannot open tile benchmark CSV");
    csv.imbue(std::locale::classic());
    csv << std::setprecision(std::numeric_limits<double>::max_digits10)
        << "N,density,cutoff_fm,lambda_fm,seed,repeats,block,g1_ms,g2_ms,speedup,"
           "max_force_abs,max_force_rel,max_force_abs_at_zero,scaled_potential_error\n";
    std::cout << "N=" << state.size() << " cutoff=" << state.cutoff << " repeats=" << repeats
              << " | G1 block=256: " << g1_ms << " ms per force-and-potential evaluation\n";
    for (int block : blocks) {
        const double g2_ms = gpu.time_forces({Kernel::g2, block}, static_cast<int>(repeats));
        const auto computed = gpu.forces();
        const auto errors = force_errors(reference, computed);
        const double potential = scaled_error(reference.potential, computed.potential);
        std::cout << "G2 block=" << block << ": " << g2_ms << " ms, speedup=" << g1_ms / g2_ms
                  << ", max force rel=" << errors.relative << ", scaled PE error=" << potential << '\n';
        require(errors.relative < 1e-12 && errors.zero_absolute <= 1e-12 && potential <= 1e-12,
                "Tiled benchmark disagrees with G1");
        csv << state.size() << ',' << state.density << ',' << state.cutoff << ','
            << state.model.lambda << ',' << state.seed << ',' << repeats << ',' << block << ','
            << g1_ms << ',' << g2_ms << ',' << g1_ms / g2_ms << ',' << errors.absolute << ','
            << errors.relative << ',' << errors.zero_absolute << ',' << potential << '\n';
    }
    csv.close();
    require(static_cast<bool>(csv), "Cannot write tile benchmark CSV");
    std::cout << "Tile benchmark CSV: " << path << '\n';
}

} // namespace

int main(int argc, char** argv) try {
    require(argc >= 2, "Usage: ./bin/pasta_cuda simulate|resume|test|bench [--option value ...]");
    const std::string command = argv[1];
    const auto options = parse_options(argc, argv, 2);
    if (command == "simulate" || command == "resume") {
        const bool resume = command == "resume";
        check_run_options(options, resume, {"--kernel", "--block"});
        State state = resume ? load_checkpoint(option_text(options, "--input", ""), gpu_particle_limit) :
                               initial_state_from_options(options, gpu_particle_limit);
        run_gpu(state, run_options(options, state, resume), kernel_config(options));
    } else if (command == "test") {
        test_gpu(options);
    } else if (command == "bench") {
        benchmark(options);
    } else {
        throw std::runtime_error("Use simulate, resume, test or bench");
    }
    return 0;
} catch (const std::exception& error) {
    std::cerr << "FAIL: " << error.what() << '\n';
    return 1;
}
