#include "pasta_core.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <iomanip>
#include <iostream>
#include <limits>
#include <locale>
#include <numeric>
#include <stdexcept>
#include <utility>

#include <unistd.h>

namespace pasta {

void require(bool condition, const char* message) {
    if (!condition) throw std::runtime_error(message);
}

bool same_bits(double a, double b) {
    return std::memcmp(&a, &b, sizeof(double)) == 0;
}

double State::box_length() const {
    if (checkpoint_box_length > 0.0) return checkpoint_box_length;
    return std::cbrt(static_cast<double>(size()) / density);
}

double minimum_image(double displacement, double L) {
    // Handles displacements spanning multiple boxes. At a half-box tie either
    // endpoint is possible; nearbyint keeps opposite displacements antisymmetric.
    return displacement - L * std::nearbyint(displacement / L);
}

double distance(double xi, double yi, double zi,
                double xj, double yj, double zj, double L) {
    const double dx = minimum_image(xi - xj, L);
    const double dy = minimum_image(yi - yj, L);
    const double dz = minimum_image(zi - zj, L);
    return std::sqrt(dx * dx + dy * dy + dz * dz);
}

double wrap(double position, double L) {
    const double wrapped = position - L * std::floor(position / L);
    return (wrapped == 0.0 || wrapped >= L) ? 0.0 : wrapped;
}

void validate(const State& s) {
    require(s.size() > 0 && s.size() <= gpu_particle_limit, "Particle count outside supported range");
    require(std::isfinite(s.density) && s.density > 0.0, "Invalid density");
    require(std::isfinite(s.proton_fraction) && s.proton_fraction >= 0.0 &&
                s.proton_fraction <= 1.0, "Invalid proton fraction");
    const double L = s.box_length();
    require(std::isfinite(L) && L > 0.0, "Invalid box length");
    require(std::isfinite(s.cutoff) && s.cutoff > 0.0 && s.cutoff <= L / 2.0,
            "Cutoff must satisfy 0 < r_c <= L/2");
    require(std::isfinite(s.dt) && s.dt > 0.0 &&
                std::isfinite(s.time) && s.time >= 0.0, "Invalid time or dt");
    const auto& p = s.model;
    for (double value : {p.a, p.b, p.c, p.width, p.charge, p.lambda, p.mass})
        require(std::isfinite(value), "Nonfinite model parameter");
    require(p.width > 0.0 && p.charge >= 0.0 && p.lambda > 0.0 && p.mass > 0.0,
            "Invalid model parameter");
    require(std::isfinite(s.initial_temperature) && s.initial_temperature >= 0.0,
            "Invalid initial temperature");
    require(s.thermostat == "nve" || s.thermostat == "rescale", "Unknown thermostat");
    if (s.thermostat == "rescale") {
        const auto& schedule = s.schedule;
        require(s.size() >= 2 && s.initial_temperature > 0.0 &&
                    std::isfinite(schedule.final_temperature) && schedule.final_temperature > 0.0 &&
                    schedule.interval > 0 &&
                    schedule.cool_steps <= std::numeric_limits<std::uint64_t>::max() -
                                               schedule.hold_steps,
                "Invalid rescaling schedule");
    }
    for (const auto* array : {&s.x, &s.y, &s.z, &s.vx, &s.vy, &s.vz}) {
        require(array->size() == s.size(), "State array length mismatch");
        for (double value : *array)
            require(std::isfinite(value), "Nonfinite state value");
    }
    for (const auto* array : {&s.x, &s.y, &s.z})
        for (double value : *array)
            require(value >= 0.0 && value < L, "Positions must be in [0,L)");
    require(s.species.size() == s.size(), "Species array length mismatch");
    for (int species : s.species)
        require(species == 0 || species == 1, "Unknown species label");
    require(static_cast<std::size_t>(std::count(s.species.begin(), s.species.end(), 1)) ==
                static_cast<std::size_t>(std::floor(s.proton_fraction * s.size())),
            "Proton count disagrees with proton fraction");
}

static double raw_potential(double r, const PairParameters& pair, const Model& model) {
    const double r2 = r * r;
    const double width = model.parameters.width;
    const double nuclear = pair.a * std::exp(-r2 / width) +
                           pair.b * std::exp(-r2 / (2.0 * width));
    if (pair.k == 0.0) return nuclear;
    require(r > 0.0, "Coincident protons have divergent Coulomb energy");
    return nuclear + pair.k * std::exp(-r / model.parameters.lambda) / r;
}

static double raw_radial_force(double r, const PairParameters& pair, const Model& model) {
    const double r2 = r * r;
    const double width = model.parameters.width;
    const double nuclear = (2.0 * pair.a * r / width) * std::exp(-r2 / width) +
                           (pair.b * r / width) * std::exp(-r2 / (2.0 * width));
    if (pair.k == 0.0) return nuclear;
    require(r > 0.0, "Coincident protons have divergent Coulomb force");
    return nuclear + pair.k * std::exp(-r / model.parameters.lambda) *
                     (1.0 / (model.parameters.lambda * r) + 1.0 / r2);
}

Model make_model(const State& s) {
    Model model{s.model, s.cutoff, {}};
    for (int i = 0; i < 2; ++i) {
        for (int j = 0; j < 2; ++j) {
            const double tau_product = (i == j) ? 1.0 : -1.0;
            PairParameters pair{s.model.a, s.model.b + s.model.c * tau_product,
                                (i == 1 && j == 1) ? s.model.charge : 0.0, 0.0, 0.0};
            pair.cutoff_potential = raw_potential(s.cutoff, pair, model);
            pair.cutoff_force = raw_radial_force(s.cutoff, pair, model);
            model.pairs[2 * i + j] = pair;
        }
    }
    return model;
}

double pair_potential(double r, const PairParameters& pair, const Model& model) {
    if (r >= model.cutoff) return 0.0;
    // V_sf(r) = V(r) - V(rc) + (r - rc) F(rc), with F = -dV/dr.
    return raw_potential(r, pair, model) - pair.cutoff_potential +
           (r - model.cutoff) * pair.cutoff_force;
}

double pair_radial_force(double r, const PairParameters& pair, const Model& model) {
    if (r >= model.cutoff) return 0.0;
    return raw_radial_force(r, pair, model) - pair.cutoff_force;
}

Forces calculate_forces(const State& s) {
    const Model model = make_model(s);
    Forces result{std::vector<double>(s.size(), 0.0), std::vector<double>(s.size(), 0.0),
                  std::vector<double>(s.size(), 0.0), 0.0};
    const double L = s.box_length();
    const double cutoff2 = s.cutoff * s.cutoff;
    for (std::size_t i = 0; i < s.size(); ++i) {
        for (std::size_t j = i + 1; j < s.size(); ++j) {
            const double dx = minimum_image(s.x[i] - s.x[j], L);
            const double dy = minimum_image(s.y[i] - s.y[j], L);
            const double dz = minimum_image(s.z[i] - s.z[j], L);
            const double r2 = dx * dx + dy * dy + dz * dz;
            if (r2 >= cutoff2) continue;
            const PairParameters& pair = model.pairs[2 * s.species[i] + s.species[j]];
            const double r = std::sqrt(r2);
            result.potential += pair_potential(r, pair, model);
            if (r2 == 0.0) continue; // Finite nuclear overlap has no direction.
            const double factor = pair_radial_force(r, pair, model) / r;
            const double fx = factor * dx, fy = factor * dy, fz = factor * dz;
            result.x[i] += fx; result.x[j] -= fx;
            result.y[i] += fy; result.y[j] -= fy;
            result.z[i] += fz; result.z[j] -= fz;
        }
    }
    return result;
}

double kinetic_energy(const State& s) {
    double energy = 0.0;
    for (std::size_t i = 0; i < s.size(); ++i)
        energy += 0.5 * s.model.mass *
                  (s.vx[i] * s.vx[i] + s.vy[i] * s.vy[i] + s.vz[i] * s.vz[i]);
    return energy;
}

double total_energy(const State& s) {
    validate(s);
    return kinetic_energy(s) + calculate_forces(s).potential;
}

double thomas_fermi_lambda(double density, double proton_fraction) {
    require(std::isfinite(density) && density > 0.0 &&
                std::isfinite(proton_fraction) && proton_fraction > 0.0 &&
                proton_fraction <= 1.0, "Thomas-Fermi screening needs positive n and Yp");
    constexpr double hbar_c = 197.327;
    constexpr double fine_structure = 1.0 / 137.036;
    constexpr double electron_mass = 0.511;
    const double kf = hbar_c * std::cbrt(3.0 * pi *
                                        pi * density * proton_fraction);
    return hbar_c * std::sqrt(pi) /
           (std::sqrt(4.0 * fine_structure * kf) *
            std::pow(kf * kf + electron_mass * electron_mass, 0.25));
}

State make_initial_state(std::size_t count, double density, double proton_fraction,
                         double temperature, double dt, double cutoff, double lambda,
                         std::uint64_t seed, bool lattice) {
    require(count >= 2 && count <= gpu_particle_limit, "Invalid initial particle count");
    require(std::isfinite(temperature) && temperature > 0.0,
            "Initial temperature must be positive");
    require(std::isfinite(proton_fraction) && proton_fraction >= 0.0 &&
                proton_fraction <= 1.0, "Invalid initial proton fraction");
    State s;
    s.density = density;
    s.proton_fraction = proton_fraction;
    s.initial_temperature = temperature;
    s.dt = dt;
    s.cutoff = cutoff;
    s.model.lambda = lambda;
    s.seed = seed;
    for (auto* array : {&s.x, &s.y, &s.z, &s.vx, &s.vy, &s.vz})
        array->resize(count);
    s.species.assign(count, 0);
    s.rng.seed(seed);
    const double L = s.box_length();
    require(std::isfinite(L) && L > 0.0, "Invalid initial box length");
    auto uniform = [&]() {
        return static_cast<double>(s.rng() >> 11) * 0x1.0p-53 * L;
    };
    const auto protons = static_cast<std::size_t>(std::floor(proton_fraction * count));
    require(protons <= count, "Invalid initial proton count");
    std::fill_n(s.species.begin(), protons, 1);
    std::shuffle(s.species.begin(), s.species.end(), s.rng);
    std::normal_distribution<double> gaussian(0.0,
                                               std::sqrt(temperature / s.model.mass));
    std::size_t side = 1;
    std::vector<std::size_t> sites;
    if (lattice) {
        while (side * side * side < count) ++side;
        sites.resize(side * side * side);
        std::iota(sites.begin(), sites.end(), 0);
        std::shuffle(sites.begin(), sites.end(), s.rng);
    }
    for (std::size_t i = 0; i < count; ++i) {
        if (lattice) {
            const double spacing = L / static_cast<double>(side);
            const auto site = sites[i];
            s.x[i] = (site % side + 0.5) * spacing;
            s.y[i] = ((site / side) % side + 0.5) * spacing;
            s.z[i] = (site / (side * side) + 0.5) * spacing;
        } else {
            s.x[i] = uniform(); s.y[i] = uniform(); s.z[i] = uniform();
        }
        s.vx[i] = gaussian(s.rng);
        s.vy[i] = gaussian(s.rng);
        s.vz[i] = gaussian(s.rng);
    }
    for (auto* component : {&s.vx, &s.vy, &s.vz}) {
        double mean = 0.0;
        for (double value : *component) mean += value;
        mean /= static_cast<double>(count);
        for (double& value : *component) value -= mean;
    }
    const double target_kinetic = 0.5 * (3.0 * count - 3.0) * temperature;
    const double scale = std::sqrt(target_kinetic / kinetic_energy(s));
    for (auto* component : {&s.vx, &s.vy, &s.vz})
        for (double& value : *component) value *= scale;
    validate(s);
    return s;
}

std::array<double, 3> momentum(const State& s) {
    std::array<double, 3> result{};
    for (std::size_t i = 0; i < s.size(); ++i) {
        result[0] += s.model.mass * s.vx[i];
        result[1] += s.model.mass * s.vy[i];
        result[2] += s.model.mass * s.vz[i];
    }
    return result;
}

void cpu_step(State& s, Forces& forces) {
    const double half_kick = s.dt / (2.0 * s.model.mass);
    const double L = s.box_length();
    for (std::size_t i = 0; i < s.size(); ++i) {
        s.vx[i] += half_kick * forces.x[i];
        s.vy[i] += half_kick * forces.y[i];
        s.vz[i] += half_kick * forces.z[i];
        s.x[i] = wrap(s.x[i] + s.dt * s.vx[i], L);
        s.y[i] = wrap(s.y[i] + s.dt * s.vy[i], L);
        s.z[i] = wrap(s.z[i] + s.dt * s.vz[i], L);
    }
    Forces next = calculate_forces(s); // One new force evaluation per step.
    for (std::size_t i = 0; i < s.size(); ++i) {
        s.vx[i] += half_kick * next.x[i];
        s.vy[i] += half_kick * next.y[i];
        s.vz[i] += half_kick * next.z[i];
    }
    forces = std::move(next);
    ++s.step;
    s.time += s.dt;
    if (rescale_due(s)) {
        const double temperature = measured_temperature(s.size(), kinetic_energy(s));
        require(std::isfinite(temperature) && temperature > 0.0,
                "Velocity rescaling needs positive kinetic energy");
        const double scale = std::sqrt(target_temperature(s) / temperature);
        for (auto* component : {&s.vx, &s.vy, &s.vz})
            for (double& value : *component) value *= scale;
    }
    validate(s);
}

void write_checkpoint(const State& s, std::ostream& out) {
    validate(s);
    out.imbue(std::locale::classic());
    out << std::setprecision(std::numeric_limits<double>::max_digits10);
    const bool rescaling = s.thermostat == "rescale";
    out << (rescaling ? "PASTA_TEXT_V3\n" : "PASTA_TEXT_V2\n") << s.size() << ' '
        << std::count(s.species.begin(), s.species.end(), 1) << '\n'
        << s.density << ' ' << s.box_length() << ' ' << s.proton_fraction << '\n'
        << s.cutoff << ' ' << s.dt << ' ' << s.time << ' '
        << s.step << ' ' << s.seed << '\n'
        << s.model.a << ' ' << s.model.b << ' ' << s.model.c << ' '
        << s.model.width << ' ' << s.model.charge << ' ' << s.model.lambda << ' '
        << s.model.mass << ' ' << s.initial_temperature << '\n'
        << std::quoted(s.thermostat) << ' ' << std::quoted(s.code_version)
        << '\n';
    if (rescaling)
        out << s.schedule.final_temperature << ' ' << s.schedule.interval << ' '
            << s.schedule.hold_steps << ' ' << s.schedule.cool_steps << '\n';
    out << s.rng << '\n';
    for (const auto* array : {&s.x, &s.y, &s.z, &s.vx, &s.vy, &s.vz}) {
        for (double value : *array) out << value << ' ';
        out << '\n';
    }
    for (int species : s.species) out << species << ' ';
    out << '\n';
    require(static_cast<bool>(out), "Checkpoint write failed");
}

void save_checkpoint(const State& s, const std::string& path) {
    // Keep the previous complete checkpoint usable if a job stops during this write.
    std::string temporary = path + ".tmp.XXXXXX";
    const int descriptor = mkstemp(temporary.data());
    require(descriptor >= 0, "Cannot create temporary checkpoint");
    try {
        require(close(descriptor) == 0, "Cannot close temporary checkpoint descriptor");
        std::ofstream out(temporary);
        require(static_cast<bool>(out), "Cannot open temporary checkpoint for writing");
        write_checkpoint(s, out);
        out.close();
        require(static_cast<bool>(out), "Checkpoint close failed");
        std::filesystem::rename(temporary, path);
    } catch (...) {
        std::remove(temporary.c_str());
        throw;
    }
}

State load_checkpoint(const std::string& path, std::size_t limit) {
    std::ifstream in(path);
    require(static_cast<bool>(in), "Cannot open checkpoint for reading");
    in.imbue(std::locale::classic());
    State s;
    std::string header;
    std::size_t N = 0, proton_count = 0;
    double saved_L = 0.0;
    in >> header >> N >> proton_count;
    const bool has_schedule = header == "PASTA_TEXT_V3";
    require(in && (header == "M1_TEXT_V1" || header == "PASTA_TEXT_V2" || has_schedule),
            "Invalid checkpoint header or version");
    require(N > 0 && N <= limit && proton_count <= N, "Invalid checkpoint counts");
    in >> s.density >> saved_L >> s.proton_fraction
       >> s.cutoff >> s.dt >> s.time >> s.step >> s.seed;
    if (header == "PASTA_TEXT_V2" || has_schedule) {
        in >> s.model.a >> s.model.b >> s.model.c >> s.model.width
           >> s.model.charge >> s.model.lambda >> s.model.mass
           >> s.initial_temperature >> std::quoted(s.thermostat);
    }
    in >> std::quoted(s.code_version);
    if (has_schedule)
        in >> s.schedule.final_temperature >> s.schedule.interval
           >> s.schedule.hold_steps >> s.schedule.cool_steps;
    in >> s.rng;
    require(static_cast<bool>(in), "Truncated checkpoint metadata");
    for (auto* array : {&s.x, &s.y, &s.z, &s.vx, &s.vy, &s.vz}) {
        array->resize(N);
        for (double& value : *array) in >> value;
    }
    s.species.resize(N);
    for (int& species : s.species) in >> species;
    require(static_cast<bool>(in), "Truncated or malformed checkpoint");
    std::string extra;
    require(!(in >> extra), "Unexpected trailing checkpoint data");
    require(std::isfinite(saved_L) && saved_L > 0.0 &&
                std::abs(saved_L - s.box_length()) <= 1e-14 * saved_L,
            "Saved L disagrees with N/density");
    s.checkpoint_box_length = saved_L;
    validate(s);
    require(static_cast<std::size_t>(std::count(s.species.begin(), s.species.end(), 1))
                == proton_count, "Proton count disagrees with species");
    return s;
}

Options parse_options(int argc, char** argv, int start) {
    require((argc - start) % 2 == 0, "Every option needs a value");
    Options options;
    for (int i = start; i < argc; i += 2) {
        const std::string key = argv[i];
        require(key.rfind("--", 0) == 0, "Expected --option value pairs");
        require(options.emplace(key, argv[i + 1]).second, "Duplicate option");
    }
    return options;
}

void check_options(const Options& options,
                   const std::vector<std::string>& allowed) {
    for (const auto& entry : options)
        if (std::find(allowed.begin(), allowed.end(), entry.first) == allowed.end())
            throw std::runtime_error("Unknown option: " + entry.first);
}

std::string option_text(const Options& options,
                        const std::string& key, const std::string& fallback) {
    const auto found = options.find(key);
    return found == options.end() ? fallback : found->second;
}

double parse_number(const std::string& value) {
    std::size_t used = 0;
    const double result = std::stod(value, &used);
    require(used == value.size() && std::isfinite(result), "Invalid real-number option");
    return result;
}

std::uint64_t parse_integer(const std::string& value) {
    require(!value.empty() && value.find_first_not_of("0123456789") == std::string::npos,
            "Invalid nonnegative integer option");
    return std::stoull(value);
}

Observables observe_cpu(const State& s, const Forces& forces) {
    const auto p = momentum(s);
    return {kinetic_energy(s), forces.potential, p[0], p[1], p[2]};
}

double measured_temperature(std::size_t count, double kinetic) {
    return count < 2 ? 0.0 : 2.0 * kinetic / (3.0 * count - 3.0);
}

double target_temperature(const State& s) {
    const auto& schedule = s.schedule;
    if (schedule.hold_steps > 0 && s.step <= schedule.hold_steps)
        return s.initial_temperature;
    const std::uint64_t elapsed = s.step - schedule.hold_steps;
    if (elapsed >= schedule.cool_steps) return schedule.final_temperature;
    const double fraction = static_cast<double>(elapsed) / schedule.cool_steps;
    return s.initial_temperature + fraction * (schedule.final_temperature - s.initial_temperature);
}

bool rescale_due(const State& s) {
    return s.thermostat == "rescale" && s.step % s.schedule.interval == 0;
}

State initial_state_from_options(const Options& options, std::size_t limit) {
    const auto count = parse_integer(option_text(options, "--n", "200"));
    require(count >= 2 && count <= limit, "Initial particle count outside solver limit");
    const double density = parse_number(option_text(options, "--density", "0.05"));
    const double yp = parse_number(option_text(options, "--yp", "0.3"));
    const double temperature = parse_number(option_text(options, "--temperature", "1"));
    const double dt = parse_number(option_text(options, "--dt", "0.5"));
    const double cutoff = parse_number(option_text(options, "--cutoff", "7"));
    const std::string screening = option_text(options, "--lambda", "10");
    const double lambda = screening == "tf" ? thomas_fermi_lambda(density, yp) :
                                               parse_number(screening);
    const auto seed = parse_integer(option_text(options, "--seed", "20261117"));
    const std::string start = option_text(options, "--start", "random");
    require(start == "random" || start == "lattice", "Use --start random or lattice");
    State s = make_initial_state(count, density, yp, temperature, dt, cutoff, lambda, seed,
                                 start == "lattice");
    s.thermostat = option_text(options, "--thermostat", "nve");
    if (s.thermostat == "rescale") {
        s.code_version = "M4-v1";
        s.schedule.final_temperature = options.count("--target-temperature")
            ? parse_number(options.at("--target-temperature")) : temperature;
        s.schedule.interval = parse_integer(option_text(options, "--rescale-every", "10"));
        s.schedule.hold_steps = parse_integer(option_text(options, "--hold-steps", "0"));
        s.schedule.cool_steps = parse_integer(option_text(options, "--cool-steps", "0"));
    } else {
        for (const auto* key : {"--target-temperature", "--rescale-every", "--hold-steps",
                                "--cool-steps"})
            require(options.count(key) == 0, "Cooling options require --thermostat rescale");
    }
    validate(s);
    return s;
}

void check_run_options(const Options& options, bool resume,
                       const std::vector<std::string>& extra) {
    std::vector<std::string> allowed{"--steps", "--checkpoint", "--csv", "--log-every",
                                     "--checkpoint-every"};
    if (resume) {
        require(options.count("--input") != 0 && !options.at("--input").empty(),
                "resume requires --input checkpoint_path");
        allowed.push_back("--input");
    } else {
        for (const auto* key : {"--n", "--density", "--yp", "--temperature", "--dt",
                                "--cutoff", "--lambda", "--seed", "--start", "--thermostat",
                                "--target-temperature", "--rescale-every", "--hold-steps",
                                "--cool-steps"})
            allowed.push_back(key);
    }
    allowed.insert(allowed.end(), extra.begin(), extra.end());
    check_options(options, allowed);
}

bool RunOptions::should_checkpoint(std::uint64_t step) const {
    return checkpoint_every != 0 && step % checkpoint_every == 0;
}

RunOptions run_options(const Options& options, const State& s, bool resume) {
    RunOptions run{parse_integer(option_text(options, "--steps", "100")),
                   parse_integer(option_text(options, "--log-every", "1")),
                   parse_integer(option_text(options, "--checkpoint-every", "0")),
                   option_text(options, "--checkpoint", resume ? "checkpoints/resumed.txt" :
                                                                  "checkpoints/run.txt"),
                   option_text(options, "--csv", resume ? "checkpoints/resumed_energy.csv" :
                                                           "checkpoints/energy.csv")};
    require(run.steps > 0 && run.log_every > 0, "Steps and log interval must be positive");
    require(run.steps <= std::numeric_limits<std::uint64_t>::max() - s.step,
            "Step counter would overflow");
    require(std::isfinite(s.time + s.dt * run.steps), "Final time would overflow");
    require(!run.checkpoint_path.empty() && !run.csv_path.empty(), "Output paths are required");
    const auto csv_path = std::filesystem::weakly_canonical(run.csv_path);
    require(csv_path != std::filesystem::weakly_canonical(run.checkpoint_path),
            "CSV and checkpoint need different paths");
    if (resume)
        require(csv_path != std::filesystem::weakly_canonical(options.at("--input")),
                "CSV must not overwrite the input checkpoint");
    return run;
}

RunLog::RunLog(const RunOptions& options)
    : csv_(options.csv_path), start_(std::chrono::steady_clock::now()) {
    require(static_cast<bool>(csv_), "Cannot open energy CSV");
    csv_.imbue(std::locale::classic());
    csv_ << std::setprecision(std::numeric_limits<double>::max_digits10);
    csv_ << "step,time,N,density,proton_fraction,protons,dt,initial_temperature,"
            "seed,cutoff,a,b,c,width,charge,lambda,mass,thermostat,code_version,kinetic,"
            "potential,total,px,py,pz,temperature,target_temperature,rescale_every,"
            "hold_steps,cool_steps,final_temperature\n";
}

void RunLog::record(const State& s, const Observables& values) {
    const double total = values.kinetic + values.potential;
    require(std::isfinite(total) && std::isfinite(values.px) && std::isfinite(values.py) &&
                std::isfinite(values.pz), "Nonfinite energy or momentum");
    csv_ << s.step << ',' << s.time << ',' << s.size() << ',' << s.density << ','
         << s.proton_fraction << ','
         << static_cast<std::size_t>(std::floor(s.proton_fraction * s.size())) << ','
         << s.dt << ',' << s.initial_temperature << ',' << s.seed << ','
         << s.cutoff << ',' << s.model.a << ',' << s.model.b << ',' << s.model.c
         << ',' << s.model.width << ',' << s.model.charge << ',' << s.model.lambda
         << ',' << s.model.mass << ',' << s.thermostat << ',' << s.code_version
         << ',' << values.kinetic << ',' << values.potential << ',' << total
         << ',' << values.px << ',' << values.py << ',' << values.pz
         << ',' << measured_temperature(s.size(), values.kinetic);
    if (s.thermostat == "rescale")
        csv_ << ',' << target_temperature(s) << ',' << s.schedule.interval << ','
             << s.schedule.hold_steps << ',' << s.schedule.cool_steps << ','
             << s.schedule.final_temperature;
    else
        csv_ << ",,,,,";
    csv_ << '\n';
    require(static_cast<bool>(csv_), "Energy CSV write failed");
}

void RunLog::finish(const State& s, const Observables& values, const RunOptions& options) {
    const double wall_seconds = std::chrono::duration<double>(
        std::chrono::steady_clock::now() - start_).count();
    csv_.close();
    require(static_cast<bool>(csv_), "Energy CSV close failed");
    std::cout << std::setprecision(17)
              << "N=" << s.size() << " step=" << s.step << " time=" << s.time
              << " dt=" << s.dt << " lambda=" << s.model.lambda << '\n'
              << "Final energy=" << values.kinetic + values.potential << " MeV\n"
              << "Wall time=" << wall_seconds << " s; time/step="
              << wall_seconds / options.steps << " s; particle-steps/s="
              << static_cast<double>(s.size()) * options.steps / wall_seconds << '\n'
              << "Checkpoint: " << options.checkpoint_path << '\n'
              << "Energy CSV: " << options.csv_path << '\n';
}

} // namespace pasta
