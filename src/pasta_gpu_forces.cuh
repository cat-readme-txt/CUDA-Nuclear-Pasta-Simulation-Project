#pragma once

#include <cmath>

#ifdef __CUDACC__
#define PASTA_HD __host__ __device__
#else
#define PASTA_HD
#endif

namespace pasta_gpu {

struct Pair {
    double B, K, cutoff_force;
    double cutoff_potential = 0.0;
};

struct Model {
    double width = 1.25, lambda = 10.0, cutoff;
    double a = 110.0;
    Pair pairs[4];
};

struct Particle {
    double x, y, z;
    int species;
};

struct PairTerms {
    double short_gaussian, long_gaussian, screened_charge;
};

struct ForceSum {
    double x, y, z, potential;
};

PASTA_HD inline double minimum_image(double d, double L) {
    return d - L * nearbyint(d / L);
}

PASTA_HD inline PairTerms pair_terms(double r2, double r, const Pair& p, const Model& m) {
    return {exp(-r2 / m.width), exp(-r2 / (2.0 * m.width)), p.K * exp(-r / m.lambda)};
}

// Return -V'(r)/r so F_ij = factor * (r_i - r_j).
PASTA_HD inline double raw_factor(double r2, double r, const Pair& p, const Model& m,
                                 const PairTerms& terms) {
    return (2.0 * m.a / m.width) * terms.short_gaussian
         + (p.B / m.width) * terms.long_gaussian
         + terms.screened_charge * (1.0 / (m.lambda * r2) + 1.0 / (r2 * r));
}

PASTA_HD inline double radial_force_at_cutoff(const Pair& p, const Model& m) {
    const double r2 = m.cutoff * m.cutoff;
    const double r = sqrt(r2);
    return m.cutoff * raw_factor(r2, r, p, m, pair_terms(r2, r, p, m));
}

PASTA_HD inline Particle read_particle(int i, int n, const double* xyz, const int* species) {
    return {xyz[i], xyz[n + i], xyz[2 * n + i], species[i]};
}

template <bool WithEnergy>
PASTA_HD void accumulate_pair(const Particle& i, const Particle& j, double L, const Model& m,
                             ForceSum& sum) {
    const double dx = minimum_image(i.x - j.x, L);
    const double dy = minimum_image(i.y - j.y, L);
    const double dz = minimum_image(i.z - j.z, L);
    const double r2 = dx * dx + dy * dy + dz * dz;
    if (r2 >= m.cutoff * m.cutoff) return;
    const Pair& p = m.pairs[2 * i.species + j.species];
    if (r2 == 0.0) {
        if (!WithEnergy || p.K != 0.0)
            sum = {NAN, NAN, NAN, NAN};
        else
            sum.potential += m.a + p.B - p.cutoff_potential - m.cutoff * p.cutoff_force;
        return;
    }

    const double r = sqrt(r2);
    const PairTerms terms = pair_terms(r2, r, p, m);
    const double factor = raw_factor(r2, r, p, m, terms) - p.cutoff_force / r;
    sum.x += factor * dx;
    sum.y += factor * dy;
    sum.z += factor * dz;
    if constexpr (WithEnergy) {
        sum.potential += m.a * terms.short_gaussian + p.B * terms.long_gaussian
                       + terms.screened_charge / r - p.cutoff_potential
                       + (r - m.cutoff) * p.cutoff_force;
    }
}

template <bool WithEnergy>
PASTA_HD void store_force(int i, int n, const ForceSum& sum, double* force, double* potential) {
    force[i] = sum.x;
    force[n + i] = sum.y;
    force[2 * n + i] = sum.z;
    if constexpr (WithEnergy) potential[i] = 0.5 * sum.potential;
}

template <bool WithEnergy>
PASTA_HD void force_particle(int i, int n, double L, const double* xyz, const int* species,
                            double* force, double* potential, const Model& m) {
    const Particle owned = read_particle(i, n, xyz, species);
    ForceSum sum{};
    for (int j = 0; j < n; ++j)
        if (i != j) accumulate_pair<WithEnergy>(owned, read_particle(j, n, xyz, species), L, m, sum);
    store_force<WithEnergy>(i, n, sum, force, potential);
}

} // namespace pasta_gpu

#undef PASTA_HD
