CXX      := g++
CXXFLAGS := -std=c++26 -O3 -march=znver5 -mtune=znver5 -Wall -Wextra -pthread
ASFLAGS  :=

BUILD_DIR := build
TARGET    := $(BUILD_DIR)/nn_zen5

OBJS := $(BUILD_DIR)/Neural_Network.o \
        $(BUILD_DIR)/main.o \
        $(BUILD_DIR)/kernels_x86_64_avx512.o \
        $(BUILD_DIR)/kernels_x86_64_avx2.o

.PHONY: all clean verify test test-mt bmp bench

all: $(TARGET)

$(BUILD_DIR):
	mkdir -p $(BUILD_DIR)

$(BUILD_DIR)/Neural_Network.o: src/Neural_Network.cpp src/Neural_Network.hpp src/asm_kernels_avx512.h ../src/asm_kernels.h | $(BUILD_DIR)
	$(CXX) $(CXXFLAGS) -c $< -o $@

$(BUILD_DIR)/main.o: src/main.cpp src/Neural_Network.hpp src/asm_kernels_avx512.h ../src/asm_kernels.h | $(BUILD_DIR)
	$(CXX) $(CXXFLAGS) -c $< -o $@

$(BUILD_DIR)/kernels_x86_64_avx512.o: src/kernels_x86_64_avx512.S | $(BUILD_DIR)
	$(CXX) $(ASFLAGS) -c $< -o $@

$(BUILD_DIR)/kernels_x86_64_avx2.o: ../src/kernels_x86_64.S | $(BUILD_DIR)
	$(CXX) $(ASFLAGS) -c $< -o $@

$(TARGET): $(OBJS)
	$(CXX) -pthread $(OBJS) -o $@

verify: $(TARGET)
	./$(TARGET) verify

test: $(TARGET)
	./$(TARGET) test

test-mt: $(TARGET)
	./$(TARGET) test --mt

bmp: $(TARGET)
	./$(TARGET) bmp

bench: $(TARGET)
	./$(TARGET) bench

clean:
	rm -rf $(BUILD_DIR)
