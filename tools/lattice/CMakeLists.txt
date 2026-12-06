cmake_minimum_required(VERSION 3.16)
project(bkz_engine LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

add_executable(bkz_engine main.cpp)
target_compile_options(bkz_engine PRIVATE -O3 -march=native -fopenmp -Wall -Wextra)
target_link_options(bkz_engine PRIVATE -fopenmp -static)
target_link_libraries(bkz_engine PRIVATE quadmath)
