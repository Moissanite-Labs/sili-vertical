# SPDX-License-Identifier: Apache-2.0
CC ?= gcc
NVCC ?= $(shell command -v nvcc 2>/dev/null)
CUDA_ARCH ?= sm_86

CFLAGS_BASE := -std=c11 -Wall -Wextra -Werror -fPIC
CFLAGS_OPT  := $(CFLAGS_BASE) -O3 -march=native -fopenmp
CFLAGS_SAN  := $(CFLAGS_BASE) -O1 -g -fsanitize=address,undefined -fno-sanitize-recover=all

LDFLAGS_BASE := -lm -lpthread
LDFLAGS_OPT  := -shared -fopenmp $(LDFLAGS_BASE)

BUILD_DIR := build
LIB_SO    := $(BUILD_DIR)/libsili_vertical.so
SAN_BIN   := $(BUILD_DIR)/test_sili_vertical_san

C_SRCS := csrc/slqw_mmap.c csrc/quant_kernels.c
CU_SRC := csrc/quant_kernels.cu

.PHONY: all lib test-cpu sass-audit clean

all: lib

$(BUILD_DIR):
	mkdir -p $(BUILD_DIR)

ifeq ($(strip $(NVCC)),)
lib: $(BUILD_DIR)
	$(CC) $(CFLAGS_OPT) $(C_SRCS) -o $(LIB_SO) $(LDFLAGS_OPT)
else
lib: $(BUILD_DIR)
	$(CC) $(CFLAGS_OPT) -DSV_ENABLE_CUDA -c csrc/slqw_mmap.c -o $(BUILD_DIR)/slqw_mmap.o
	$(CC) $(CFLAGS_OPT) -DSV_ENABLE_CUDA -c csrc/quant_kernels.c -o $(BUILD_DIR)/quant_kernels.o
	$(NVCC) -O3 -arch=$(CUDA_ARCH) -maxrregcount=48 -Xcompiler "-fPIC -Wall" -Xptxas -v -c $(CU_SRC) -o $(BUILD_DIR)/quant_kernels_cu.o
	$(NVCC) -shared -arch=$(CUDA_ARCH) -Xcompiler "-fPIC -fopenmp" \
		$(BUILD_DIR)/slqw_mmap.o $(BUILD_DIR)/quant_kernels.o $(BUILD_DIR)/quant_kernels_cu.o \
		-o $(LIB_SO) -lm -lpthread -lgomp
endif

test-cpu: $(BUILD_DIR)
	$(CC) $(CFLAGS_SAN) $(C_SRCS) csrc/test_sili_vertical.c -o $(SAN_BIN) $(LDFLAGS_BASE)
	UBSAN_OPTIONS=halt_on_error=1:print_stacktrace=1 \
	ASAN_OPTIONS=detect_leaks=1:halt_on_error=1:abort_on_error=1 \
	./$(SAN_BIN)

sass-audit: lib
ifeq ($(strip $(NVCC)),)
	@echo "ERROR: nvcc not found; cannot run $(CUDA_ARCH) SASS audit" >&2
	@exit 1
else
	@command -v cuobjdump >/dev/null 2>&1 || { echo "ERROR: cuobjdump not found" >&2; exit 1; }
	@cuobjdump --dump-sass $(BUILD_DIR)/quant_kernels_cu.o > $(BUILD_DIR)/sass_audit.txt || { rm -f $(BUILD_DIR)/sass_audit.txt; exit 1; }
	@if grep -qE '^[[:space:]]*/\*.*\*/[[:space:]]+(@!?U?P([0-9]+|T)[[:space:]]+)?(LDL|STL)([^[:alnum:]_]|$$)' $(BUILD_DIR)/sass_audit.txt; then \
		echo "FAIL: LDL/STL local-memory spill detected in SASS" >&2; \
		grep -E '^[[:space:]]*/\*.*\*/[[:space:]]+(@!?U?P([0-9]+|T)[[:space:]]+)?(LDL|STL)([^[:alnum:]_]|$$)' $(BUILD_DIR)/sass_audit.txt >&2; \
		rm -f $(BUILD_DIR)/sass_audit.txt; \
		exit 1; \
	fi
	@rm -f $(BUILD_DIR)/sass_audit.txt
	@echo "PASS: sass-audit verified LDL=0 / STL=0 on $(CUDA_ARCH)"
endif

clean:
	rm -f ./build/libsili_vertical.so ./build/test_sili_vertical_san ./build/slqw_mmap.o ./build/quant_kernels.o ./build/quant_kernels_cu.o ./build/sass_audit.txt ./build/san_err.txt ./build/san_stderr.txt
	rmdir ./build 2>/dev/null || true
