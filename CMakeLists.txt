cmake_minimum_required(VERSION 3.16)
project(NeuralNetwork_x86_ASM LANGUAGES CXX ASM)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

if(NOT CMAKE_BUILD_TYPE)
    set(CMAKE_BUILD_TYPE Release CACHE STRING "Build type" FORCE)
endif()

set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

add_executable(nn_hybrid
    src/Neural_Network.h
    src/asm_kernels.h
    src/Neural_Network.cpp
    src/main.cpp
    src/kernels_x86_64.S
)

target_compile_options(nn_hybrid PRIVATE
    $<$<COMPILE_LANGUAGE:CXX>:-Wall -Wextra -O2>
)
