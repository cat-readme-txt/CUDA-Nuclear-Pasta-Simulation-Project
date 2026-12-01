#pragma once

#include <array>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <fstream>
#include <map>
#include <random>
#include <string>
#include <vector>

namespace pasta {

inline constexpr std::size_t cpu_particle_limit = 1000;
inline constexpr std::size_t gpu_particle_limit = 100000;
inline constexpr double pi = 3.141592653589793238462643383279502884;

struct ThermostatSchedule {
    double final_temperature = 0.0;
    std::uint64_t interval = 0;
    std::uint64_t hold_steps = 0;
    std::uint64_t cool_steps = 0;
};

struct State {
    double density = 100.0 / (20.0 * 20.0 * 20.0);
    double proton_fraction = 0.3;
    double cutoff = 8.0;
    double checkpoint_box_length = 0.0;
    struct ModelParameters {
        double a = 110.0, b = -26.0, c = 24.0;
        double width = 1.25, charge = 1.44, lambda = 10.0, mass = 939.0;
    } model;
    double initial_temperature = 1.0;
    std::string thermostat = "nve";
    ThermostatSchedule schedule;
    double dt = 0.5;
    double time = 0.0;
    std::uint64_t step = 0;
    std::uint64_t seed = 20261006;
    std::string code_version = "M3-v1";
    std::mt19937_64 rng;
    std::vector<double> x, y, z, vx, vy, vz;
    std::vector<int> species;

    std::size_t size() const { return x.size(); }
    double box_length() const;
};

struct PairParameters {
    double a, b, k, cutoff_potential, cutoff_force;
};

struct Model {
    State::ModelParameters parameters;
    double cutoff;
    std::array<PairParameters, 4> pairs; // nn, np, pn, pp.
};

struct Forces {
    std::vector<double> x, y, z;
    double potential = 0.0;
};

struct Observables {
    double kinetic, potential;
    double px, py, pz;
};

void require(bool condition, const char* message);
bool same_bits(double a, double b);
double minimum_image(double displacement, double L);
double distance(double xi, double yi, double zi, double xj, double yj, double zj, double L);
double wrap(double position, double L);
void validate(const State& s);

Model make_model(const State& s);
double pair_potential(double r, const PairParameters& pair, const Model& model);
double pair_radial_force(double r, const PairParameters& pair, const Model& model);
Forces calculate_forces(const State& s);
double kinetic_energy(const State& s);
double total_energy(const State& s);
double thomas_fermi_lambda(double density, double proton_fraction);

State make_initial_state(std::size_t count, double density, double proton_fraction,
                         double temperature, double dt, double cutoff, double lambda,
                         std::uint64_t seed, bool lattice = false);
std::array<double, 3> momentum(const State& s);
Observables observe_cpu(const State& s, const Forces& forces);
double measured_temperature(std::size_t count, double kinetic);
double target_temperature(const State& s);
bool rescale_due(const State& s);
void cpu_step(State& s, Forces& forces);

void write_checkpoint(const State& s, std::ostream& out);
void save_checkpoint(const State& s, const std::string& path);
State load_checkpoint(const std::string& path, std::size_t limit);

using Options = std::map<std::string, std::string>;

Options parse_options(int argc, char** argv, int start);
void check_options(const Options& options, const std::vector<std::string>& allowed);
std::string option_text(const Options& options, const std::string& key,
                        const std::string& fallback);
double parse_number(const std::string& value);
std::uint64_t parse_integer(const std::string& value);
State initial_state_from_options(const Options& options, std::size_t limit);

struct RunOptions {
    std::uint64_t steps, log_every, checkpoint_every;
    std::string checkpoint_path, csv_path;

    bool should_checkpoint(std::uint64_t step) const;
};

RunOptions run_options(const Options& options, const State& s, bool resume);
void check_run_options(const Options& options, bool resume,
                       const std::vector<std::string>& extra);

class RunLog {
public:
    explicit RunLog(const RunOptions& options);
    void record(const State& s, const Observables& values);
    void finish(const State& s, const Observables& values, const RunOptions& options);

private:
    std::ofstream csv_;
    std::chrono::steady_clock::time_point start_;
};

} // namespace pasta
