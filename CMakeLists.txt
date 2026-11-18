cmake_minimum_required(VERSION 3.16)
project(ising_adaptive LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release)
endif()
set(CMAKE_CXX_FLAGS_RELEASE "-O3 -march=native")

add_executable(ising src/ising_main.cpp)
target_include_directories(ising PRIVATE include)

# OpenMP is wired up now but not yet used by the serial core (Step 4 adds it).
# Found-but-unused is harmless and means the MPI/OpenMP step needs no CMake edit.
find_package(OpenMP QUIET)
if(OpenMP_CXX_FOUND)
  target_link_libraries(ising PRIVATE OpenMP::OpenMP_CXX)
  message(STATUS "OpenMP found (ready for Step 4)")
else()
  message(STATUS "OpenMP not found (fine for the serial core)")
endif()
