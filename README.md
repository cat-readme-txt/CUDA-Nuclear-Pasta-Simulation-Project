# Nuclear Pasta Simulation

This repository contains my classical nuclear-pasta simulation, developed under the guidance of **Dr. Soham Pal at the University of Illinois Urbana-Champaign**.

The C++ reference covers M1–M4. The standalone G1 force kernel has run on ICRN. The CUDA simulation and G2 tiled kernel have device-side test and benchmark commands below.

## CPU reference

From the repository root, use a C++20 compiler and Make.

~~~sh
make tests
make tests-slow
make tests-m4
make plot-m3
~~~

- **M1** checks periodic box geometry, the cutoff invariant, and lossless checkpointing.
- **M2** checks the shifted force against 60 finite differences across neutron–neutron, neutron–proton, and proton–proton pairs.
- **M3** uses velocity Verlet for constant-energy runs. The fixed-duration sweep at $N=200$ fits $1/1024 \le \Delta t \le 1$ fm/$c$, leaving the coarse $\Delta t=2$ point in the CSV and plot. It also checks momentum, reversal, and restart.
- **M4** adds periodic velocity rescaling, linear cooling, and the radial distribution $g(r)$. The equilibrium check compares potential energy and $g(r)$ across two random seeds and a lattice start at 4 MeV.

The slow targets use an optimized CPU build. Plot generation requires LaTeX with pgfplots. The CPU supports up to 1,000 particles for correctness and equilibration checks. Lengths are in fm, energy and temperature in MeV, time in fm/$c$, and velocity in units of $c$. The cutoff must satisfy $0 < r_c \le L/2$ with $L=(N/n)^{1/3}$.

### Run and resume

~~~sh
./bin/exec simulate --n 200 --density 0.05 --yp 0.3 \
  --temperature 1 --dt 0.5 --cutoff 7 --lambda tf \
  --seed 20261117 --steps 1000 --log-every 10 \
  --checkpoint checkpoints/run.txt --csv checkpoints/energy.csv

./bin/exec resume --input checkpoints/run.txt --steps 1000 \
  --checkpoint checkpoints/resumed.txt --csv checkpoints/resumed_energy.csv
~~~

The default is constant-energy mode. To hold at 4 MeV for 200 steps, cool to 1 MeV over 600 steps, and then hold at 1 MeV, add these options to a simulation of more than 800 steps.

~~~sh
--temperature 4 --thermostat rescale --rescale-every 20 \
--target-temperature 1 --hold-steps 200 --cool-steps 600
~~~

`--start lattice` selects a cubic lattice for comparison with the default random start. `--gr checkpoints/radial.csv --gr-start 800 --gr-every 10` samples the radial distribution from absolute step 800. `--checkpoint-every 200` periodically replaces the named checkpoint with the latest complete state. Every run saves a final checkpoint.

`PASTA_TEXT_V2` stores the complete constant-energy state. `PASTA_TEXT_V3` adds the final target, rescale interval, hold length, and cooling length. Both simulators also read `M1_TEXT_V1`. The saved step keeps the temperature schedule aligned after a restart. Use a separate energy CSV for each invocation.

## CUDA simulation

Build on an NVIDIA GPU host using `nvcc` and a C++17 host compiler. Set `CUDA_ARCH` to match the device if needed.

~~~sh
make cuda
make tests-gpu
./bin/pasta_cuda bench --n 4096 --cutoff 20 --repeats 25
make plot-g2
~~~

`tests-gpu` checks G1 against the independent CPU reference, compares all five G2 block sizes, and exercises short trajectories, annealing and checkpoint restart. The benchmark writes measured kernel timings to `checkpoints/g2_tiles.csv`. Run `make plot-g2` where LaTeX is available after collecting the CSV.

`bin/pasta_cuda simulate` and `resume` use the same run and cooling options as the CPU, with `--kernel g1|g2` and `--block 32|64|128|256|512`. The defaults are `g2` and `256`. Repeat the same kernel and block size when testing bit-identical resume.

## Repository organization

| Path | Purpose |
| --- | --- |
| `src/pasta_core.hpp`, `src/pasta_core.cpp` | Shared state, CPU reference physics, input validation, checkpoints and logs |
| `src/pasta_cpu.cpp` | CPU command line, radial distribution, and M1–M4 checks |
| `src/pasta_g1.cu` | Standalone G1 force comparison for V1 and V2 checkpoints |
| `src/pasta_cuda.cu` | G1/G2 GPU simulation, validation and benchmarks |
| `src/pasta_gpu_forces.cuh` | Pair arithmetic shared by the CUDA force kernels |
| `plots/` | Timestep and tile-size plot sources |
| `bin/`, `checkpoints/` | Generated executables and run outputs |

## License

Licensed under the [MIT License](LICENSE).
