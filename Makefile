CXX ?= c++
CXXFLAGS ?= -std=c++20 -g -fsanitize=address -Wall -Wextra -Werror -pedantic -O0
OPTFLAGS ?= -std=c++17 -O2 -ffp-contract=off -Wall -Wextra -Werror -pedantic
NVCC ?= nvcc
NVCCFLAGS ?= -std=c++17 -O2 -lineinfo --fmad=false -Xcompiler=-ffp-contract=off
CUDA_ARCH ?=
CUDA_ARCH_FLAG = $(if $(CUDA_ARCH),-arch=$(CUDA_ARCH))

CPU_SOURCES = src/pasta_cpu.cpp src/pasta_core.cpp
CUDA_SOURCES = src/pasta_cuda.cu src/pasta_core.cpp
CUDA_HEADERS = src/pasta_core.hpp src/pasta_gpu_forces.cuh

.PHONY: all exec tests tests-slow tests-m4 plot-m3 cuda tests-gpu plot-g2

all: exec

exec: bin/exec

tests: exec
	./bin/exec checkpoints/m1_checkpoint.txt

tests-slow: bin/exec-opt
	./bin/exec-opt test-slow checkpoints/m3_energy_scaling.csv

tests-m4: bin/exec-opt
	./bin/exec-opt test-m4 checkpoints/m4_equilibration.csv

plot-m3: tests-slow
	pdflatex -halt-on-error -interaction=nonstopmode -output-directory=checkpoints \
		-jobname=m3_energy_scaling plots/m3_energy_scaling.tex

cuda: bin/pasta_cuda

tests-gpu: cuda
	./bin/pasta_cuda test

plot-g2: checkpoints/g2_tiles.csv
	pdflatex -halt-on-error -interaction=nonstopmode -output-directory=checkpoints \
		-jobname=g2_tile_timing plots/g2_tile_timing.tex

bin/exec: $(CPU_SOURCES) src/pasta_core.hpp | bin checkpoints
	$(CXX) $(CXXFLAGS) $(CPU_SOURCES) -o $@

bin/exec-opt: $(CPU_SOURCES) src/pasta_core.hpp | bin checkpoints
	$(CXX) $(OPTFLAGS) $(CPU_SOURCES) -o $@

bin/pasta_cuda: $(CUDA_SOURCES) $(CUDA_HEADERS) | bin checkpoints
	$(NVCC) $(NVCCFLAGS) $(CUDA_ARCH_FLAG) $(CUDA_SOURCES) -o $@

bin checkpoints:
	mkdir -p $@
