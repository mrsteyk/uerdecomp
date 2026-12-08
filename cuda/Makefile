NVCC ?= nvcc
ARCH ?= native
NVCCFLAGS ?= -O3 -std=c++17 -arch=$(ARCH) --use_fast_math -Xcompiler -Wall

all: evil_crack

evil_crack: evil_crack.cu
	$(NVCC) $(NVCCFLAGS) -o $@ $<

test: evil_crack
	./evil_crack --self-test

clean:
	rm -f evil_crack *.ckpt *.ckpt.tmp

.PHONY: all test clean
