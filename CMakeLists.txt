cmake_minimum_required(VERSION 3.10)
project(impact_cpp VERSION 1.0 LANGUAGES C CXX)

set(CMAKE_C_STANDARD 99)
set(CMAKE_CXX_STANDARD 17)

option(BUILD_WITH_TORCH "Enable building with Torch" ON)


# --------------------------------
# BUILDING THE IMPACT_CPP LIBRARY
# --------------------------------

add_library(impact_cpp
    src/controller.cpp
    src/statefeedback_controller.cpp
    src/impact_mpc.cpp
    src/lti_statefeedback.cpp
    src/open_loop_controller.cpp
    src/output_feedback_controller.cpp
    src/output_feedback_controller_filter.cpp
    src/state_estimator.cpp
    src/simulator.cpp
    src/io_base.cpp
    src/realtime_loop.cpp
    src/shared_vector.cpp
    src/utils.cpp
    src/logging_utils.cpp
    src/mpc_logger.cpp
    src/ctrl_logger.cpp
    src/io_logger.cpp
    src/disturbance_observer_base.cpp
    src/q_filter_dob.cpp
    src/luenberger_dob.cpp
)

# -----------------------------
# EIGEN
# -----------------------------
find_package(Eigen3 REQUIRED)


# -----------------------------
# CASADI
# -----------------------------
set(CASADI_INCLUDE_DIR /usr/local/include)
set(CASADI_LIBRARY /usr/local/lib/libcasadi.so)  # Specific path to CasADi library
# find_package(CasADi REQUIRED)
# target_link_libraries(impact_cpp PUBLIC CasADi::casadi)

target_include_directories(impact_cpp
    PUBLIC
        $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include/impact_cpp>   # in-tree build
        $<INSTALL_INTERFACE:include>                             # after install
    PRIVATE
        ${EIGEN3_INCLUDE_DIRS}
        ${CASADI_INCLUDE_DIR}
)

target_link_libraries(impact_cpp
    PUBLIC
        Eigen3::Eigen
        ${CASADI_LIBRARY}
)

# -----------------------------
# LIBTORCH (OPTIONAL)
# -----------------------------
if(BUILD_WITH_TORCH)
    find_package(Torch REQUIRED)
    target_sources(impact_cpp PRIVATE
        src/torch_nn_controller.cpp
        src/torch_utils.cpp
        src/torch_simulator_base.cpp
        src/torch_statespace_simulator_base.cpp
        src/torch_feedforward_simulator.cpp
        src/torch_nllfr_simulator.cpp
        )
    target_link_libraries(impact_cpp PRIVATE ${TORCH_LIBRARIES})
    
    # Enable C++17 requirement override if LibTorch forces dynamic standard settings
    set_property(TARGET impact_cpp PROPERTY CXX_STANDARD 17)
endif()

# -----------------------------------
# INSTALL LIBRARY + HEADERS + EXPORT
# -----------------------------------
include(GNUInstallDirs)

install(TARGETS impact_cpp
    EXPORT impact_cpp-targets
    LIBRARY DESTINATION ${CMAKE_INSTALL_LIBDIR}
    ARCHIVE DESTINATION ${CMAKE_INSTALL_LIBDIR}
)

install(DIRECTORY include/
    DESTINATION ${CMAKE_INSTALL_INCLUDEDIR}
)

install(EXPORT impact_cpp-targets
    FILE impact_cpp-targets.cmake
    NAMESPACE ImpactCpp::     # namespace for imported target
    DESTINATION ${CMAKE_INSTALL_LIBDIR}/cmake/impact_cpp
)

# -----------------------------
# PACKAGE CONFIGURATION
# -----------------------------
include(CMakePackageConfigHelpers)

configure_package_config_file(
    ${CMAKE_SOURCE_DIR}/cmake/impact-cpp-config.cmake.in
    ${CMAKE_BINARY_DIR}/impact_cpp-config.cmake
    INSTALL_DESTINATION ${CMAKE_INSTALL_LIBDIR}/cmake/impact_cpp
)

install(FILES
    ${CMAKE_BINARY_DIR}/impact_cpp-config.cmake
    DESTINATION ${CMAKE_INSTALL_LIBDIR}/cmake/impact_cpp
)

# -----------------------------
# BUILD TESTS
# -----------------------------
option(BUILD_TESTS "Enable building tests" OFF)

if(BUILD_TESTS)
    include(FetchContent)
    FetchContent_Declare(
        googletest
        GIT_REPOSITORY https://github.com/google/googletest.git
        GIT_TAG         v1.14.0
    )
    set(gtest_force_shared_crt ON CACHE BOOL "" FORCE)
    FetchContent_MakeAvailable(googletest)

    enable_testing()
    add_subdirectory(test)
endif()

# -----------------------------
# BUILD EXAMPLES
# -----------------------------
option(BUILD_EXAMPLES "Enable building examples" OFF)

if(BUILD_EXAMPLES)
    add_subdirectory(examples)
endif()


#-----------------------------
# BUILD PROFILING EXECUTABLE
#-----------------------------
option(BUILD_PROFILING "Enable building profiling targets" OFF)
if(BUILD_PROFILING)
    add_custom_target(profile_stack
        COMMAND ${CMAKE_SOURCE_DIR}/scripts/profile_stacks.sh $<TARGET_FILE:double_integrator_example>
        WORKING_DIRECTORY ${CMAKE_BINARY_DIR}
        DEPENDS double_integrator_example
        COMMENT "Running Valgrind Massif stack profiling and parsing output..."
    )
endif()

# -----------------------------
# UNINSTALL TARGET
# -----------------------------
configure_file(
    "${CMAKE_SOURCE_DIR}/cmake/cmake_uninstall.cmake.in"
    "${CMAKE_BINARY_DIR}/cmake_uninstall.cmake"
    IMMEDIATE @ONLY
)

add_custom_target(uninstall
    COMMAND ${CMAKE_COMMAND} -P ${CMAKE_BINARY_DIR}/cmake_uninstall.cmake
    COMMENT "Uninstalling impact_cpp"
)