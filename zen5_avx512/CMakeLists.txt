cmake_minimum_required(VERSION 3.25)
project(NeuralNetwork_Zen5_AVX512 LANGUAGES CXX ASM)

set(CMAKE_CXX_STANDARD 26)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

if(NOT CMAKE_BUILD_TYPE)
    set(CMAKE_BUILD_TYPE Release CACHE STRING "Build type" FORCE)
endif()

set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

find_package(Threads REQUIRED)

add_executable(nn_zen5
    src/Neural_Network.hpp
    src/asm_kernels_avx512.h
    src/Neural_Network.cpp
    src/main.cpp
    src/kernels_x86_64_avx512.S
    ../src/kernels_x86_64.S
)

target_compile_options(nn_zen5 PRIVATE
    $<$<COMPILE_LANGUAGE:CXX>:-Wall -Wextra -O3 -march=znver5 -mtune=znver5>
)

target_link_libraries(nn_zen5 PRIVATE Threads::Threads)
