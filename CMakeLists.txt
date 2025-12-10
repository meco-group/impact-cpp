cmake_minimum_required(VERSION 3.10)

option(ENABLE_RT "Enable realtime mode" OFF)

add_library(simple_mpc_cl_sim
    src/simulator.cpp
    src/impact_mpc.cpp
    src/realtime_loop.cpp
    src/shared_vector.cpp
    src/utils.cpp
    src/logging_utils.cpp
    src/mpc_logger.cpp
)

SET(CMAKE_PREFIX_PATH "/casadi/cmake" ${CMAKE_PREFIX_PATH})

# find_package(casadi REQUIRED)
set(CASADI_INCLUDE_DIR /usr/local/include)
set(CASADI_LIBRARY /usr/local/lib/libcasadi.so)

# Include headers
target_include_directories(simple_mpc_cl_sim PRIVATE
    ${CASADI_INCLUDE_DIR}
    ${CMAKE_SOURCE_DIR}/simple_mpc_cl_sim/include
    ${CMAKE_SOURCE_DIR}/simple_mpc_impact/double_integrator_build_dir
)

if(ENABLE_RT)
    message(STATUS "Realtime mode enabled for simple_mpc_cl_sim")
    target_compile_definitions(simple_mpc_cl_sim PRIVATE ENABLE_RT=1)
endif()


# Link the generated MPC shared library
target_link_libraries(simple_mpc_cl_sim
    ${CASADI_LIBRARY}                     # CasADi
)

set_target_properties(simple_mpc_cl_sim PROPERTIES
    BUILD_RPATH ${CMAKE_SOURCE_DIR}/simple_mpc_impact/simple_mpc_build_dir
)


# TEST FILES
add_executable(loading_impact_test
    test/loading_impact_test.cpp
)

target_include_directories(loading_impact_test PRIVATE
    ${CMAKE_SOURCE_DIR}/simple_mpc_cl_sim/include
)

# target_link_libraries(loading_impact_test
#     double_integrator
# )

# set_target_properties(loading_impact_test PROPERTIES
#     BUILD_RPATH ${CMAKE_SOURCE_DIR}/simple_mpc_impact/double_integrator_build_dir
# )