cmake_minimum_required(VERSION 3.14)

# -------------------------------------------------------
# Existing manual test executables (kept as-is)
# -------------------------------------------------------
add_executable(loading_impact_test
    ${CMAKE_SOURCE_DIR}/test/loading_impact_test.cpp
)
target_include_directories(loading_impact_test PRIVATE
    ${CMAKE_SOURCE_DIR}/include/impact_cpp
)

add_executable(open_loop_sequence_test
    ${CMAKE_SOURCE_DIR}/test/open_loop_sequence_test.cpp
)
target_include_directories(open_loop_sequence_test PRIVATE
    ${CMAKE_SOURCE_DIR}/include/impact_cpp
)

add_executable(rt_loop_profile
    ${CMAKE_SOURCE_DIR}/test/rt_loop_profile.cpp
)
target_include_directories(rt_loop_profile PRIVATE
    ${CMAKE_SOURCE_DIR}/include/impact_cpp
)
target_link_libraries(rt_loop_profile PRIVATE impact_cpp)

# -------------------------------------------------------
# GTest unit tests
# -------------------------------------------------------
add_executable(unit_tests
    ${CMAKE_SOURCE_DIR}/test/test_shared_vector.cpp
    ${CMAKE_SOURCE_DIR}/test/test_open_loop_sequence.cpp
    ${CMAKE_SOURCE_DIR}/test/test_estimators.cpp
    ${CMAKE_SOURCE_DIR}/test/test_utils.cpp
    ${CMAKE_SOURCE_DIR}/test/test_ctrl_logger.cpp
    ${CMAKE_SOURCE_DIR}/test/test_mpc_logger.cpp
    ${CMAKE_SOURCE_DIR}/test/test_logging_utils.cpp
    ${CMAKE_SOURCE_DIR}/test/test_realtime_loop.cpp
    ${CMAKE_SOURCE_DIR}/test/test_simulator.cpp
    ${CMAKE_SOURCE_DIR}/test/test_state_estimator.cpp
    ${CMAKE_SOURCE_DIR}/test/test_statefeedback_controller.cpp
    ${CMAKE_SOURCE_DIR}/test/test_lti_statefeedback.cpp
    ${CMAKE_SOURCE_DIR}/test/test_output_feedback_controller.cpp
    ${CMAKE_SOURCE_DIR}/test/test_output_feedback_controller_filter.cpp
    ${CMAKE_SOURCE_DIR}/test/test_luenberger_dob.cpp
    ${CMAKE_SOURCE_DIR}/test/test_q_filter_dob.cpp
)

target_include_directories(unit_tests PRIVATE
    ${CMAKE_SOURCE_DIR}/include/impact_cpp
    ${CMAKE_SOURCE_DIR}/test
    ${CASADI_INCLUDE_DIR}
)

target_link_libraries(unit_tests PRIVATE
    impact_cpp
    GTest::gtest_main
)

include(GoogleTest)
gtest_discover_tests(unit_tests)
