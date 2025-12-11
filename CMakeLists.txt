cmake_minimum_required(VERSION 3.10)
project(impact_cpp)
set(CMAKE_C_STANDARD 99)
set(CMAKE_CXX_STANDARD 17)

# BUILDING THE IMPAC++T LIBRARY

option(ENABLE_RT "Enable realtime mode" OFF)

add_library(impact-cpp
    src/simulator.cpp
    src/controller.cpp
    src/impact_mpc.cpp
    src/lti_statefeedback.cpp
    src/open_loop_controller.cpp
    src/realtime_loop.cpp
    src/shared_vector.cpp
    src/utils.cpp
    src/logging_utils.cpp
    src/mpc_logger.cpp
    src/ctrl_logger.cpp
)

SET(CMAKE_PREFIX_PATH "/casadi/cmake" ${CMAKE_PREFIX_PATH})

# find_package(casadi REQUIRED)
set(CASADI_INCLUDE_DIR /usr/local/include)
set(CASADI_LIBRARY /usr/local/lib/libcasadi.so)

# Include headers
target_include_directories(impact-cpp PRIVATE
    ${CASADI_INCLUDE_DIR}
    ${CMAKE_SOURCE_DIR}/include
)

if(ENABLE_RT)
    message(STATUS "Realtime mode enabled for impact-cpp")
    target_compile_definitions(impact-cpp PRIVATE ENABLE_RT=1)
endif()


# Link the generated MPC shared library
target_link_libraries(impact-cpp
    ${CASADI_LIBRARY}                     # CasADi
)

# BUILDING TEST FILES
option(BUILD_TESTS "Enable building tests" OFF)

if(BUILD_TESTS)
    add_subdirectory(test)
endif()


# BUILDING THE EXAMPLES
option(BUILD_EXAMPLES "Enable building examples" OFF)

if(BUILD_EXAMPLES)
    add_subdirectory(examples)
endif() 
