CXX      := g++
CXXFLAGS := -std=c++17 -O2 -Wall -Wextra
ASFLAGS  :=

BUILD_DIR := build
TARGET    := $(BUILD_DIR)/nn_hybrid

CPP_SRCS := src/Neural_Network.cpp src/main.cpp
ASM_SRCS := src/kernels_x86_64.S

OBJS := $(BUILD_DIR)/Neural_Network.o $(BUILD_DIR)/main.o $(BUILD_DIR)/kernels_x86_64.o

.PHONY: all clean verify test bmp bench

all: $(TARGET)

$(BUILD_DIR):
	mkdir -p $(BUILD_DIR)

$(BUILD_DIR)/Neural_Network.o: src/Neural_Network.cpp src/Neural_Network.h src/asm_kernels.h | $(BUILD_DIR)
	$(CXX) $(CXXFLAGS) -c $< -o $@

$(BUILD_DIR)/main.o: src/main.cpp src/Neural_Network.h src/asm_kernels.h | $(BUILD_DIR)
	$(CXX) $(CXXFLAGS) -c $< -o $@

$(BUILD_DIR)/kernels_x86_64.o: src/kernels_x86_64.S | $(BUILD_DIR)
	$(CXX) $(ASFLAGS) -c $< -o $@

$(TARGET): $(OBJS)
	$(CXX) $(OBJS) -o $@

verify: $(TARGET)
	./$(TARGET) verify

test: $(TARGET)
	./$(TARGET) test

bmp: $(TARGET)
	./$(TARGET) bmp

bench: $(TARGET)
	./$(TARGET) bench

clean:
	rm -rf $(BUILD_DIR)
