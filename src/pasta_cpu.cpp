// Build and run from the repository root: make tests
#include "pasta_core.hpp"

#include <algorithm>
#include <cmath>
#include <filesystem>
#include <iomanip>
#include <iostream>
#include <limits>
#include <locale>
#include <optional>
#include <utility>

namespace {

using namespace pasta;

void near(double actual, double expected) {
    require(std::abs(actual - expected) < 1e-12, "Geometry hand check failed");
}

State make_test_state() {
    State s;
    constexpr std::size_t N = 100;
    for (auto* array : {&s.x, &s.y, &s.z, &s.vx, &s.vy, &s.vz})
        array->resize(N);
    s.species.resize(N);
    s.rng.seed(s.seed);
    const double L = s.box_length();
    auto uniform = [&]() { return static_cast<double>(s.rng() >> 11) * 0x1.0p-53 * L; };
    const auto proton_count = static_cast<std::size_t>(std::floor(s.proton_fraction * N));
    for (std::size_t i = 0; i < N; ++i) {
        s.x[i] = uniform(); s.y[i] = uniform(); s.z[i] = uniform();
        s.species[i] = (i < proton_count) ? 1 : 0;
        // These are test data
        s.vx[i] = 0.001 * (static_cast<double>(i) - 50.0);
        s.vy[i] = -0.5 * s.vx[i];
        s.vz[i] = 0.25 * s.vx[i];
    }
    s.vx[0] = -0.0;  // Verification for zero sign
    validate(s);
    return s;
}

void test_model() {
    State s = make_test_state();
    const Model model = make_model(s);
    require(model.pairs[0].b == -2.0 && model.pairs[1].b == -50.0 &&
                model.pairs[2].b == -50.0 && model.pairs[3].b == -2.0 &&
                model.pairs[0].k == 0.0 && model.pairs[1].k == 0.0 &&
                model.pairs[3].k == 1.44, "Incorrect pair-parameter table");
    constexpr double h = 1e-5;
    std::mt19937_64 rng(20261117);
    std::uniform_real_distribution<double> separation(0.1 + h, s.cutoff - 0.1);
    double worst_relative = 0.0;
    for (int kind : {0, 1, 3}) {
        const PairParameters& pair = model.pairs[kind];
        for (int sample = 0; sample < 20; ++sample) {
            const double r = separation(rng);
            const double analytic = pair_radial_force(r, pair, model);
            const double finite_difference =
                -(pair_potential(r + h, pair, model) -
                  pair_potential(r - h, pair, model)) / (2.0 * h);
            const double relative = std::abs(analytic - finite_difference) /
                                    std::abs(analytic);
            require(std::isfinite(relative) && relative < 1e-8,
                    "Force does not match the potential gradient");
            worst_relative = std::max(worst_relative, relative);
        }
        require(pair_potential(model.cutoff, pair, model) == 0.0 &&
                    pair_radial_force(model.cutoff, pair, model) == 0.0,
                "Potential or force is nonzero at cutoff");
        require(std::abs(pair_potential(model.cutoff - 1e-6, pair, model)) < 1e-8 &&
                    std::abs(pair_radial_force(model.cutoff - 1e-6, pair, model)) < 1e-6,
                "Potential or force is discontinuous at cutoff");
    }
    State two = s;
    for (auto* array : {&two.x, &two.y, &two.z, &two.vx, &two.vy, &two.vz})
        array->resize(2, 0.0);
    two.species = {0, 1};
    two.proton_fraction = 0.5;
    two.density = 2.0 / (20.0 * 20.0 * 20.0);
    two.x = {9.0, 11.0};
    two.y = {10.0, 10.5};
    two.z = {10.0, 10.0};
    validate(two);
    const Forces f = calculate_forces(two);
    for (const auto* component : {&f.x, &f.y, &f.z})
        require((*component)[0] == -(*component)[1],
                "Pair force violates Newton's third law");
    const double dx = minimum_image(two.x[0] - two.x[1], two.box_length());
    const double dy = minimum_image(two.y[0] - two.y[1], two.box_length());
    require(std::abs(f.x[0] * dy - f.y[0] * dx) < 1e-12 && f.z[0] == 0.0,
            "Pair force is not parallel to separation");
    const std::array<std::array<double, 3>, 3> expected{{
        {26.6, 23.3, 21.1}, {15.6, 13.6, 12.3}, {12.4, 10.8, 9.8}}};
    const std::array<double, 3> densities{0.01, 0.05, 0.10};
    for (std::size_t i = 0; i < expected.size(); ++i)
        for (std::size_t j = 0; j < expected[i].size(); ++j)
            require(std::abs(thomas_fermi_lambda(densities[i],
                                                  0.2 + 0.1 * static_cast<double>(j)) -
                             expected[i][j]) < 0.15,
                    "Thomas-Fermi screening table disagrees with reference");
    std::cout << "PASS: pair table, 60 force gradients (worst relative "
              << worst_relative << "), cutoff continuity, Newton's law, screening\n";
}

void test_checkpoint(const State& a, const State& b) {
    require(a.size() == b.size() && a.step == b.step && a.seed == b.seed &&
                a.code_version == b.code_version && a.thermostat == b.thermostat &&
                a.species == b.species &&
                a.rng == b.rng && a.schedule.interval == b.schedule.interval &&
                a.schedule.hold_steps == b.schedule.hold_steps &&
                a.schedule.cool_steps == b.schedule.cool_steps,
            "Checkpoint metadata or RNG changed");
    for (const auto& pair : {std::pair{a.density, b.density},
                            std::pair{a.proton_fraction, b.proton_fraction},
                            std::pair{a.cutoff, b.cutoff}, std::pair{a.dt, b.dt},
                            std::pair{a.time, b.time},
                            std::pair{a.initial_temperature, b.initial_temperature},
                            std::pair{a.schedule.final_temperature,
                                      b.schedule.final_temperature},
                            std::pair{a.model.a, b.model.a},
                            std::pair{a.model.b, b.model.b},
                            std::pair{a.model.c, b.model.c},
                            std::pair{a.model.width, b.model.width},
                            std::pair{a.model.charge, b.model.charge},
                            std::pair{a.model.lambda, b.model.lambda},
                            std::pair{a.model.mass, b.model.mass},
                            std::pair{a.box_length(), b.box_length()}})
        require(same_bits(pair.first, pair.second), "Checkpoint scalar bits changed");
    for (const auto& pair : {std::pair{&a.x, &b.x}, std::pair{&a.y, &b.y},
                            std::pair{&a.z, &b.z}, std::pair{&a.vx, &b.vx},
                            std::pair{&a.vy, &b.vy}, std::pair{&a.vz, &b.vz}})
        for (std::size_t i = 0; i < a.size(); ++i)
            require(same_bits((*pair.first)[i], (*pair.second)[i]),
                    "Checkpoint particle bits changed");
    const double original_energy = total_energy(a);
    const double restored_energy = total_energy(b);
    require(std::isfinite(original_energy) && std::isfinite(restored_energy),
            "Nonfinite checkpoint energy");
    require(same_bits(original_energy, restored_energy),
            "Checkpoint total-energy bits changed");
}

void test_geometry() {
    constexpr double L = 20.0;
    near(distance(19, 0, 0, 0, 0, 0, L), 1.0);                 // Face.
    near(distance(19, 19, 0, 0, 0, 0, L), std::sqrt(2.0));     // Edge.
    near(distance(19, 19, 19, 0, 0, 0, L), std::sqrt(3.0));    // Corner.
    near(distance(10, 10, 10, 0, 0, 0, L), 10 * std::sqrt(3.0));
    near(minimum_image(61, L), 1.0);
    near(minimum_image(-61, L), -1.0);
    near(std::abs(minimum_image(10, L)), 10.0);
    near(minimum_image(10, L), -minimum_image(-10, L));
    near(wrap(-41.25, L), 18.75);
    near(wrap(61.25, L), 1.25);
    near(wrap(20.0, L), 0.0);
    for (double original : {-41.25, -0.25, 0.0, 19.75, 20.0, 61.25}) {
        const double image = std::floor(original / L);
        require(same_bits(original, wrap(original, L) + L * image),
                "Constructed wrap/unwrap check failed");
    }
    std::mt19937_64 rng(917);
    for (double box : {4.0, 20.0, 37.5}) {
        std::uniform_real_distribution<double> coordinate(-4.0 * box, 4.0 * box);
        const double bound = box * std::sqrt(3.0) / 2.0;
        for (int sample = 0; sample < 1000; ++sample) {
            const double x1 = coordinate(rng), y1 = coordinate(rng), z1 = coordinate(rng);
            const double x2 = coordinate(rng), y2 = coordinate(rng), z2 = coordinate(rng);
            require(distance(x1, y1, z1, x2, y2, z2, box) <= bound + 1e-12,
                    "Random minimum-image distance exceeds bound");
            for (double position : {x1, y1, z1, x2, y2, z2}) {
                const double wrapped = wrap(position, box);
                require(wrapped >= 0.0 && wrapped < box,
                        "Wrapped position outside [0,L)");
            }
        }
    }
}

bool is_invalid(const State& s) {
    try { validate(s); }
    catch (const std::runtime_error&) { return true; }
    return false;
}

void test_validation(const State& state) {
    const double L = state.box_length();
    State invalid = state;
    invalid.cutoff = 0.0;
    require(is_invalid(invalid), "Zero cutoff was accepted");
    invalid.cutoff = L / 2.0 + 1.0;
    require(is_invalid(invalid), "Cutoff above L/2 was accepted");
    invalid = state;
    invalid.x[0] = -0.1;
    require(is_invalid(invalid), "Negative position was accepted");
    invalid.x[0] = L;
    require(is_invalid(invalid), "Position at L was accepted");
    invalid = state;
    invalid.species[0] = 1 - invalid.species[0];
    require(is_invalid(invalid), "Wrong proton count was accepted");
    State boundary = state;
    boundary.cutoff = L / 2.0;
    validate(boundary);
}

void test_m3_fast(const std::string& checkpoint_path) {
    State initial = make_initial_state(64, 0.025, 0.3, 1.0, 0.25, 6.0, 10.0, 314159);
    const double measured_temperature = 2.0 * kinetic_energy(initial) /
                                        (3.0 * initial.size() - 3.0);
    require(std::abs(measured_temperature - 1.0) < 1e-12,
            "Initial velocity temperature is wrong");
    const auto initial_momentum = momentum(initial);
    double momentum_scale = 0.0;
    for (std::size_t i = 0; i < initial.size(); ++i)
        momentum_scale += initial.model.mass *
                          std::sqrt(initial.vx[i] * initial.vx[i] +
                                    initial.vy[i] * initial.vy[i] +
                                    initial.vz[i] * initial.vz[i]);
    State continuous = initial;
    Forces continuous_forces = calculate_forces(continuous);
    double maximum_momentum_error = 0.0;
    for (int step = 0; step < 40; ++step) {
        cpu_step(continuous, continuous_forces);
        const auto current = momentum(continuous);
        for (std::size_t axis = 0; axis < 3; ++axis)
            maximum_momentum_error = std::max(maximum_momentum_error,
                std::abs(current[axis] - initial_momentum[axis]) / momentum_scale);
        require(std::isfinite(kinetic_energy(continuous) + continuous_forces.potential),
                "Nonfinite NVE energy");
    }
    require(maximum_momentum_error < 1e-14, "NVE momentum drift is too large");
    State interrupted = initial;
    Forces interrupted_forces = calculate_forces(interrupted);
    for (int step = 0; step < 20; ++step) cpu_step(interrupted, interrupted_forces);
    save_checkpoint(interrupted, checkpoint_path);
    State resumed = load_checkpoint(checkpoint_path, cpu_particle_limit);
    test_checkpoint(interrupted, resumed);
    Forces resumed_forces = calculate_forces(resumed);
    for (int step = 0; step < 20; ++step) cpu_step(resumed, resumed_forces);
    test_checkpoint(continuous, resumed);
    std::cout << "PASS: NVE initialization, momentum (max relative drift "
              << maximum_momentum_error << "), and bit-identical restart\n";
}

void test_m3_slow(const std::string& csv_path) {
    constexpr std::size_t count = 200;
    constexpr double density = 0.05, proton_fraction = 0.3;
    constexpr double temperature = 1.0, cutoff = 7.0, lambda = 10.0;
    constexpr double duration = 64.0;
    constexpr std::uint64_t seed = 271828;
    const State initial = make_initial_state(count, density, proton_fraction,
                                              temperature, 0.5, cutoff, lambda, seed);
    constexpr std::array<double, 12> timesteps{
        2.0, 1.0, 0.5, 0.25, 0.125, 0.0625, 0.03125, 0.015625,
        1.0 / 128, 1.0 / 256, 1.0 / 512, 1.0 / 1024};
    constexpr std::size_t fit_start = 1;
    static_assert(timesteps[fit_start] / timesteps.back() >= 1000);
    std::array<double, timesteps.size()> errors{};
    std::ofstream csv(csv_path);
    require(static_cast<bool>(csv), "Cannot open timestep sweep CSV");
    csv.imbue(std::locale::classic());
    csv << std::setprecision(std::numeric_limits<double>::max_digits10);
    csv << "N,density,proton_fraction,lambda,cutoff,temperature,seed,duration,dt,epsilon\n";
    const auto starting_momentum = momentum(initial);
    double momentum_scale = 0.0, momentum_error = 0.0;
    for (std::size_t i = 0; i < count; ++i)
        momentum_scale += initial.model.mass *
                          std::sqrt(initial.vx[i] * initial.vx[i] +
                                    initial.vy[i] * initial.vy[i] +
                                    initial.vz[i] * initial.vz[i]);
    for (std::size_t sample = 0; sample < timesteps.size(); ++sample) {
        State s = initial;
        s.dt = timesteps[sample];
        Forces forces = calculate_forces(s);
        const int steps = static_cast<int>(duration / s.dt);
        double mean = 0.0, sum_squared = 0.0;
        for (int step = 1; step <= steps; ++step) {
            cpu_step(s, forces);
            const double energy = kinetic_energy(s) + forces.potential;
            require(std::isfinite(energy), "Nonfinite energy in timestep sweep");
            const double delta = energy - mean;
            mean += delta / step;
            sum_squared += delta * (energy - mean);
            if (timesteps[sample] == 0.5) {
                const auto current = momentum(s);
                for (std::size_t axis = 0; axis < 3; ++axis)
                    momentum_error = std::max(momentum_error,
                        std::abs(current[axis] - starting_momentum[axis]) /
                        momentum_scale);
            }
        }
        errors[sample] = std::sqrt(sum_squared / steps) / std::abs(mean);
        require(std::isfinite(errors[sample]) && errors[sample] > 0.0,
                "Invalid energy error in timestep sweep");
        csv << count << ',' << density << ',' << proton_fraction << ',' << lambda
            << ',' << cutoff << ',' << temperature << ',' << seed << ','
            << duration << ',' << s.dt << ',' << errors[sample] << '\n';
        std::cout << "M3 sweep: dt=" << s.dt << " epsilon=" << errors[sample] << '\n';
    }
    csv.close();
    require(static_cast<bool>(csv), "Cannot write timestep sweep CSV");
    double mean_x = 0.0, mean_y = 0.0;
    for (std::size_t i = fit_start; i < timesteps.size(); ++i) {
        mean_x += std::log(timesteps[i]);
        mean_y += std::log(errors[i]);
    }
    mean_x /= timesteps.size() - fit_start;
    mean_y /= timesteps.size() - fit_start;
    double covariance = 0.0, variance = 0.0;
    for (std::size_t i = fit_start; i < timesteps.size(); ++i) {
        const double x = std::log(timesteps[i]) - mean_x;
        covariance += x * (std::log(errors[i]) - mean_y);
        variance += x * x;
    }
    const double slope = covariance / variance;
    std::cout << "M3 sweep: log-log slope (1/1024 <= dt <= 1)=" << slope
              << " momentum drift=" << momentum_error << '\n';
    require(std::abs(slope - 2.0) <= 0.05, "Energy-error slope is not 2.00 +/- 0.05");
    require(momentum_error < 1e-14, "N=200 momentum drift is too large");

    State reversible = make_initial_state(2, 2.0 / 8000.0, 0.5, 0.01,
                                           0.001, 8.0, 10.0, seed);
    reversible.x = {9.0, 11.0}; reversible.y = {10.0, 10.0};
    reversible.z = {10.0, 10.0};
    reversible.vx = {-0.01, 0.01}; reversible.vy = {0.0, 0.0};
    reversible.vz = {0.0, 0.0};
    validate(reversible);
    const State starting_state = reversible;
    Forces reversible_forces = calculate_forces(reversible);
    for (int step = 0; step < 10000; ++step)
        cpu_step(reversible, reversible_forces);
    for (auto* component : {&reversible.vx, &reversible.vy, &reversible.vz})
        for (double& value : *component) value = -value;
    for (int step = 0; step < 10000; ++step)
        cpu_step(reversible, reversible_forces);
    double maximum_position_error = 0.0;
    for (std::size_t i = 0; i < reversible.size(); ++i)
        for (const auto& pair : {std::pair{&reversible.x, &starting_state.x},
                                 std::pair{&reversible.y, &starting_state.y},
                                 std::pair{&reversible.z, &starting_state.z}})
            maximum_position_error = std::max(maximum_position_error,
                std::abs(minimum_image((*pair.first)[i] - (*pair.second)[i],
                                       reversible.box_length())));
    std::cout << "M3 reversal: 10000 + 10000 steps, max position error="
              << maximum_position_error << " fm\n";
    require(maximum_position_error < 1e-9, "NVE reversal error exceeds 1e-9 fm");
    State periodic = make_initial_state(2, 2.0 / 8000.0, 0.0, 0.01,
                                         0.1, 8.0, 10.0, seed);
    periodic.x = {0.1, 10.1}; periodic.y = {10.0, 10.0};
    periodic.z = {10.0, 10.0};
    periodic.vx = {0.02, 0.02}; periodic.vy = {0.0, 0.0};
    periodic.vz = {0.0, 0.0};
    validate(periodic);
    const State periodic_start = periodic;
    Forces periodic_forces = calculate_forces(periodic);
    for (int step = 0; step < 10000; ++step) cpu_step(periodic, periodic_forces);
    for (double& velocity : periodic.vx) velocity = -velocity;
    for (int step = 0; step < 10000; ++step) cpu_step(periodic, periodic_forces);
    double periodic_error = 0.0;
    for (std::size_t i = 0; i < periodic.size(); ++i)
        periodic_error = std::max(periodic_error,
            std::abs(minimum_image(periodic.x[i] - periodic_start.x[i],
                                   periodic.box_length())));
    std::cout << "M3 periodic reversal: max position error=" << periodic_error
              << " fm\n";
    require(periodic_error < 1e-9, "Periodic reversal error exceeds 1e-9 fm");
    std::cout << "PASS: M3 timestep slope, momentum, and reversibility\n";
}

class RadialDistribution {
public:
    RadialDistribution(const State& s, std::size_t bins)
        : bins_(bins), width_(s.box_length() / (2.0 * bins)), box_(s.box_length()),
          pairs_(static_cast<double>(s.size()) * (s.size() - 1) / 2.0) {
        require(s.size() >= 2 && bins > 0, "g(r) needs two particles and at least one bin");
    }

    void sample(const State& s) {
        const double radius = box_ / 2.0;
        for (std::size_t i = 0; i < s.size(); ++i) {
            for (std::size_t j = i + 1; j < s.size(); ++j) {
                const double r = distance(s.x[i], s.y[i], s.z[i], s.x[j], s.y[j], s.z[j], box_);
                if (r < radius) {
                    const auto bin = std::min(static_cast<std::size_t>(r / width_),
                                              bins_.size() - 1);
                    ++bins_[bin];
                }
            }
        }
        ++frames_;
    }

    double inner_radius(std::size_t bin) const { return bin * width_; }

    double value(std::size_t bin) const {
        require(frames_ > 0, "No sampled frames for g(r)");
        const double lo = inner_radius(bin), hi = inner_radius(bin + 1);
        const double shell_volume = (4.0 * pi / 3.0) * (hi * hi * hi - lo * lo * lo);
        const double expected = frames_ * pairs_ * shell_volume / (box_ * box_ * box_);
        return bins_[bin] / expected;
    }

    void write(const std::string& path) const {
        require(frames_ > 0, "No sampled frames for g(r)");
        std::ofstream out(path);
        require(static_cast<bool>(out), "Cannot open g(r) CSV");
        out.imbue(std::locale::classic());
        out << std::setprecision(std::numeric_limits<double>::max_digits10);
        out << "r_inner_fm,r_outer_fm,g_r,pair_count,frames\n";
        for (std::size_t bin = 0; bin < bins_.size(); ++bin)
            out << inner_radius(bin) << ',' << inner_radius(bin + 1) << ',' << value(bin)
                << ',' << bins_[bin] << ',' << frames_ << '\n';
        out.close();
        require(static_cast<bool>(out), "Cannot write g(r) CSV");
    }

private:
    std::vector<std::uint64_t> bins_;
    double width_, box_, pairs_;
    std::uint64_t frames_ = 0;
};

void test_m4_fast(const std::string& path) {
    State s = make_initial_state(64, 0.025, 0.3, 4.0, 0.25, 6.0, 10.0, 90817, true);
    s.thermostat = "rescale";
    s.code_version = "M4-v1";
    s.schedule = {1.5, 5, 10, 30};
    Forces forces = calculate_forces(s);
    for (int i = 0; i < 17; ++i) {
        cpu_step(s, forces);
        if (rescale_due(s)) near(measured_temperature(s.size(), kinetic_energy(s)),
                                 s.step <= 10 ? 4.0 : 4.0 - (s.step - 10) * (2.5 / 30.0));
    }
    save_checkpoint(s, path);
    State restored = load_checkpoint(path, cpu_particle_limit);
    test_checkpoint(s, restored);
    Forces restored_forces = calculate_forces(restored);
    for (int i = 17; i < 60; ++i) {
        cpu_step(s, forces);
        cpu_step(restored, restored_forces);
        if (rescale_due(s)) {
            const double expected = s.step >= 40 ? 1.5 : 4.0 - (s.step - 10) * (2.5 / 30.0);
            near(measured_temperature(s.size(), kinetic_energy(s)), expected);
        }
    }
    test_checkpoint(s, restored);

    State two = make_initial_state(2, 2.0 / 8000.0, 0.5, 1.0, 0.1, 6.0, 10.0, 19);
    two.x = {0.5, 19.5};
    two.y = {1.0, 1.0};
    two.z = {1.0, 1.0};
    RadialDistribution radial(two, 5);
    radial.sample(two);
    near(radial.value(0), 8000.0 / (4.0 * pi * 8.0 / 3.0));
    near(radial.value(1), 0.0);
    std::cout << "PASS: M4 temperature schedule, anneal checkpoint and periodic g(r)\n";
}

struct BlockMean {
    double mean, standard_error;
};

BlockMean summarize_blocks(const std::vector<double>& samples) {
    double mean = 0.0;
    for (double value : samples) mean += value;
    mean /= samples.size();
    double variance_sum = 0.0;
    for (double value : samples) variance_sum += (value - mean) * (value - mean);
    return {mean, std::sqrt(variance_sum / (samples.size() * (samples.size() - 1)))};
}

constexpr std::size_t m4_bins = 32;
constexpr std::size_t m4_count = 64;
constexpr double m4_density = 0.025;

struct EquilibrationResult {
    BlockMean potential;
    BlockMean temperature;
    std::array<BlockMean, m4_bins> radial;
};

EquilibrationResult measure_equilibration(std::uint64_t seed, bool lattice) {
    constexpr int warmup = 10000, block_count = 12, block_steps = 2000, log_stride = 17;
    constexpr double temperature = 4.0;
    State s = make_initial_state(m4_count, m4_density, 0.3, temperature, 0.5, 6.0,
                                 10.0, seed, lattice);
    s.thermostat = "rescale";
    s.schedule = {temperature, 20, 0, 0};
    Forces forces = calculate_forces(s);
    for (int i = 0; i < warmup; ++i) cpu_step(s, forces);

    std::vector<double> potential_blocks, temperature_blocks;
    std::array<std::vector<double>, m4_bins> radial_blocks;
    for (int block = 0; block < block_count; ++block) {
        RadialDistribution radial(s, m4_bins);
        double potential = 0.0, measured = 0.0;
        int samples = 0;
        for (int i = 1; i <= block_steps; ++i) {
            cpu_step(s, forces);
            if (i % log_stride != 0) continue;
            potential += forces.potential / s.size();
            measured += measured_temperature(s.size(), kinetic_energy(s));
            radial.sample(s);
            ++samples;
        }
        potential_blocks.push_back(potential / samples);
        temperature_blocks.push_back(measured / samples);
        for (std::size_t bin = 0; bin < m4_bins; ++bin)
            radial_blocks[bin].push_back(radial.value(bin));
    }

    EquilibrationResult result{summarize_blocks(potential_blocks),
                               summarize_blocks(temperature_blocks), {}};
    for (std::size_t bin = 0; bin < m4_bins; ++bin)
        result.radial[bin] = summarize_blocks(radial_blocks[bin]);
    std::cout << "M4 " << (lattice ? "lattice" : "random") << " seed=" << seed
              << " T=" << result.temperature.mean << " +/- " << result.temperature.standard_error
              << " MeV, PE/N=" << result.potential.mean << " +/- "
              << result.potential.standard_error << " MeV (block standard errors)\n";
    require(std::abs(result.temperature.mean - temperature) < 0.05,
            "M4 mean temperature missed the 0.05 MeV fixture tolerance");
    for (double block_mean : temperature_blocks)
        require(std::abs(block_mean - temperature) < 0.05,
                "M4 temperature drifted outside the tolerance in a measurement block");
    return result;
}

void test_m4_equilibration(const std::string& path) {
    const auto first = measure_equilibration(314159, false);
    const auto second = measure_equilibration(271828, false);
    const auto lattice = measure_equilibration(173205, true);
    std::ofstream csv(path);
    require(static_cast<bool>(csv), "Cannot open M4 comparison CSV");
    csv.imbue(std::locale::classic());
    csv << std::setprecision(std::numeric_limits<double>::max_digits10)
        << "r_mid_fm,g_random_314159,se_random_314159,g_random_271828,se_random_271828,"
           "g_lattice_173205,se_lattice_173205\n";
    const double width = std::cbrt(m4_count / m4_density) / (2.0 * m4_bins);
    for (std::size_t bin = 0; bin < m4_bins; ++bin)
        csv << (bin + 0.5) * width
            << ',' << first.radial[bin].mean << ',' << first.radial[bin].standard_error
            << ',' << second.radial[bin].mean << ',' << second.radial[bin].standard_error
            << ',' << lattice.radial[bin].mean << ',' << lattice.radial[bin].standard_error
            << '\n';
    csv.close();
    require(static_cast<bool>(csv), "Cannot write M4 comparison CSV");

    for (const auto* other : {&second, &lattice}) {
        const double difference = std::abs(first.potential.mean - other->potential.mean);
        const double pooled_error = std::hypot(first.potential.standard_error,
                                               other->potential.standard_error);
        double sum_square = 0.0;
        for (std::size_t bin = 0; bin < m4_bins; ++bin) {
            const double delta = first.radial[bin].mean - other->radial[bin].mean;
            sum_square += delta * delta;
        }
        const double rms = std::sqrt(sum_square / m4_bins);
        std::cout << "M4 comparison: |delta PE/N|=" << difference
                  << " MeV, 3 pooled SE=" << 3.0 * pooled_error
                  << " MeV, g(r) RMS difference=" << rms << '\n';
        require(difference <= 3.0 * pooled_error, "M4 mean potential energies disagree");
        require(rms < 0.1, "M4 radial-distribution curves disagree");
    }
    std::cout << "PASS: M4 equilibration across two random seeds and a lattice start\n";
}

void run_cpu(State& s, const RunOptions& run, const Options& options) {
    const std::string gr_path = option_text(options, "--gr", "");
    require(!gr_path.empty() || (options.count("--gr") == 0 && options.count("--gr-start") == 0 &&
                                 options.count("--gr-every") == 0 && options.count("--gr-bins") == 0),
            "g(r) options require a path with --gr");
    const auto gr_bins = parse_integer(option_text(options, "--gr-bins", "40"));
    require(gr_bins > 0 && gr_bins <= 4096, "Use 1 to 4096 g(r) bins");
    const auto gr_every = parse_integer(option_text(options, "--gr-every", "10"));
    require(gr_every > 0, "g(r) sample interval must be positive");
    const auto gr_start = options.count("--gr-start") ? parse_integer(options.at("--gr-start")) :
                                                       s.step + 1;
    std::optional<RadialDistribution> radial;
    if (!gr_path.empty()) {
        const auto gr_output = std::filesystem::weakly_canonical(gr_path);
        require(gr_output != std::filesystem::weakly_canonical(run.csv_path) &&
                    gr_output != std::filesystem::weakly_canonical(run.checkpoint_path) &&
                    (!options.count("--input") ||
                     gr_output != std::filesystem::weakly_canonical(options.at("--input"))),
                "g(r) needs a separate output path");
        const auto first = std::max(s.step, gr_start);
        const auto remainder = (first - gr_start) % gr_every;
        const auto offset = remainder == 0 ? 0 : gr_every - remainder;
        require(first <= s.step + run.steps && offset <= s.step + run.steps - first,
                "The requested g(r) cadence has no samples in this run");
        radial.emplace(s, gr_bins);
    }

    Forces forces = calculate_forces(s);
    RunLog log(run);
    Observables values = observe_cpu(s, forces);
    log.record(s, values);
    auto sample_radial = [&] {
        if (radial && s.step >= gr_start && (s.step - gr_start) % gr_every == 0)
            radial->sample(s);
    };
    sample_radial();

    for (std::uint64_t i = 0; i < run.steps; ++i) {
        cpu_step(s, forces);
        if ((i + 1) % run.log_every == 0 || i + 1 == run.steps) {
            values = observe_cpu(s, forces);
            log.record(s, values);
        }
        sample_radial();
        if (run.should_checkpoint(s.step) && i + 1 < run.steps)
            save_checkpoint(s, run.checkpoint_path);
    }
    save_checkpoint(s, run.checkpoint_path);
    if (radial) radial->write(gr_path);
    log.finish(s, values, run);
}

void run_cli(int argc, char** argv) {
    const bool resume = std::string(argv[1]) == "resume";
    const auto options = parse_options(argc, argv, 2);
    check_run_options(options, resume, {"--gr", "--gr-start", "--gr-every", "--gr-bins"});
    State s = resume ? load_checkpoint(option_text(options, "--input", ""), cpu_particle_limit) :
                       initial_state_from_options(options, cpu_particle_limit);
    run_cpu(s, run_options(options, s, resume), options);
}

} // namespace

int main(int argc, char** argv) try {
    if (argc >= 2 && (std::string(argv[1]) == "simulate" ||
                      std::string(argv[1]) == "resume")) {
        run_cli(argc, argv);
        return 0;
    }
    if (argc >= 2 && std::string(argv[1]) == "test-slow") {
        require(argc <= 3, "Usage: ./bin/exec test-slow [csv_path]");
        test_m3_slow(argc == 3 ? argv[2] : "checkpoints/m3_energy_scaling.csv");
        return 0;
    }
    if (argc >= 2 && std::string(argv[1]) == "test-m4") {
        require(argc <= 3, "Usage: ./bin/exec test-m4 [csv_path]");
        test_m4_equilibration(argc == 3 ? argv[2] : "checkpoints/m4_equilibration.csv");
        return 0;
    }
    require(argc <= 2, "Usage: ./bin/exec [checkpoint_path] or simulate/resume/test-slow/test-m4");
    const std::string path = (argc == 2) ? argv[1] : "./checkpoints/m1_checkpoint.txt";
    test_geometry();
    std::cout << "PASS: face, edge, corner, half-box, multi-box and random geometry checks\n";

    const State state = make_test_state();
    const double L = state.box_length();
    const double bound = L * std::sqrt(3.0) / 2.0;
    double maximum = 0.0;
    for (std::size_t i = 0; i < state.size(); ++i)
        for (std::size_t j = i + 1; j < state.size(); ++j) {
            const double d = distance(state.x[i], state.y[i], state.z[i],
                                      state.x[j], state.y[j], state.z[j], L);
            require(d <= bound + 1e-12, "3D minimum-image distance exceeds bound");
            maximum = std::max(maximum, d);
        }
    std::cout << "PASS: all particle pairs satisfy the 3D distance bound\n"
              << "N=" << state.size() << " L=" << L << " max_distance=" << maximum
              << " bound=" << bound << '\n';

    test_validation(state);
    std::cout << "PASS: cutoff, position and proton-count invariants\n";

    test_model();

    save_checkpoint(state, path);
    test_checkpoint(state, load_checkpoint(path, cpu_particle_limit));
    std::cout << "PASS: state, parameters, RNG and total energy round-trip bit-identically\n"
              << "Saved " << path << '\n';
    test_m3_fast(path + ".restart");
    test_m4_fast(path + ".anneal");
    return 0;
} catch (const std::exception& error) {
    std::cerr << "FAIL: " << error.what() << '\n';
    return 1;
}
