cmake_minimum_required(VERSION 3.14)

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

if(BUILD_WITH_TORCH)
    find_package(Python3 COMPONENTS Interpreter REQUIRED)

    set(FEEDFORWARD_TEST_MODEL_F64 ${CMAKE_CURRENT_BINARY_DIR}/feedforward_test_model_f64.pt)
    set(FEEDFORWARD_TEST_MODEL_F32 ${CMAKE_CURRENT_BINARY_DIR}/feedforward_test_model_f32.pt)

    add_custom_command(
        OUTPUT ${FEEDFORWARD_TEST_MODEL_F64}
        COMMAND ${Python3_EXECUTABLE} ${CMAKE_SOURCE_DIR}/test/make_test_feedforward_model.py
                --nu 1 --ny 1 --dt 0.1 --dtype float64
                --out ${FEEDFORWARD_TEST_MODEL_F64}
        DEPENDS ${CMAKE_SOURCE_DIR}/test/make_test_feedforward_model.py
        COMMENT "Generating TorchScript feedforward test fixture (float64, nu=ny=1)"
        VERBATIM
    )
    add_custom_command(
        OUTPUT ${FEEDFORWARD_TEST_MODEL_F32}
        COMMAND ${Python3_EXECUTABLE} ${CMAKE_SOURCE_DIR}/test/make_test_feedforward_model.py
                --nu 2 --ny 2 --dt 0.5 --dtype float32
                --out ${FEEDFORWARD_TEST_MODEL_F32}
        DEPENDS ${CMAKE_SOURCE_DIR}/test/make_test_feedforward_model.py
        COMMENT "Generating TorchScript feedforward test fixture (float32, nu=ny=2)"
        VERBATIM
    )
    add_custom_target(feedforward_test_models
        DEPENDS ${FEEDFORWARD_TEST_MODEL_F64} ${FEEDFORWARD_TEST_MODEL_F32}
    )

    set(NN_CONTROLLER_TEST_MODEL ${CMAKE_CURRENT_BINARY_DIR}/nn_controller_test_model.pt)
    add_custom_command(
        OUTPUT ${NN_CONTROLLER_TEST_MODEL}
        COMMAND ${Python3_EXECUTABLE} ${CMAKE_SOURCE_DIR}/test/make_test_nn_controller_model.py
                --kp 1.0 --ki 1.0
                --out ${NN_CONTROLLER_TEST_MODEL}
        DEPENDS ${CMAKE_SOURCE_DIR}/test/make_test_nn_controller_model.py
        COMMENT "Generating TorchScript NN controller test fixture (kp=ki=1)"
        VERBATIM
    )
    add_custom_target(nn_controller_test_models
        DEPENDS ${NN_CONTROLLER_TEST_MODEL}
    )

    set(NLLFR_TEST_MODEL ${CMAKE_CURRENT_BINARY_DIR}/nllfr_test_model.pt)
    set(NLLFR_DISTURBANCE_TEST_MODEL ${CMAKE_CURRENT_BINARY_DIR}/nllfr_disturbance_test_model.pt)
    add_custom_command(
        OUTPUT ${NLLFR_TEST_MODEL}
        COMMAND ${Python3_EXECUTABLE} ${CMAKE_SOURCE_DIR}/test/make_test_nllfr_model.py
                --dt 0.01
                --out ${NLLFR_TEST_MODEL}
        DEPENDS ${CMAKE_SOURCE_DIR}/test/make_test_nllfr_model.py
        COMMENT "Generating TorchScript NL-LFR test fixture (no disturbance, dt=0.01)"
        VERBATIM
    )
    add_custom_command(
        OUTPUT ${NLLFR_DISTURBANCE_TEST_MODEL}
        COMMAND ${Python3_EXECUTABLE} ${CMAKE_SOURCE_DIR}/test/make_test_nllfr_model.py
                --dt 0.01 --disturbance
                --out ${NLLFR_DISTURBANCE_TEST_MODEL}
        DEPENDS ${CMAKE_SOURCE_DIR}/test/make_test_nllfr_model.py
        COMMENT "Generating TorchScript NL-LFR test fixture (with disturbance, dt=0.01)"
        VERBATIM
    )
    add_custom_target(nllfr_test_models
        DEPENDS ${NLLFR_TEST_MODEL} ${NLLFR_DISTURBANCE_TEST_MODEL}
    )
endif()

if(BUILD_WITH_ONNX)
    find_package(Python3 COMPONENTS Interpreter REQUIRED)

    set(FEEDFORWARD_TEST_MODEL_ONNX_F64 ${CMAKE_CURRENT_BINARY_DIR}/feedforward_test_model_f64.onnx)
    set(FEEDFORWARD_TEST_MODEL_ONNX_F32 ${CMAKE_CURRENT_BINARY_DIR}/feedforward_test_model_f32.onnx)

    add_custom_command(
        OUTPUT ${FEEDFORWARD_TEST_MODEL_ONNX_F64}
        COMMAND ${Python3_EXECUTABLE} ${CMAKE_SOURCE_DIR}/test/make_test_feedforward_model_onnx.py
                --nu 1 --ny 1 --dt 0.1 --dtype float64
                --out ${FEEDFORWARD_TEST_MODEL_ONNX_F64}
        DEPENDS ${CMAKE_SOURCE_DIR}/test/make_test_feedforward_model_onnx.py
        COMMENT "Generating ONNX feedforward test fixture (float64, nu=ny=1)"
        VERBATIM
    )
    add_custom_command(
        OUTPUT ${FEEDFORWARD_TEST_MODEL_ONNX_F32}
        COMMAND ${Python3_EXECUTABLE} ${CMAKE_SOURCE_DIR}/test/make_test_feedforward_model_onnx.py
                --nu 2 --ny 2 --dt 0.5 --dtype float32
                --out ${FEEDFORWARD_TEST_MODEL_ONNX_F32}
        DEPENDS ${CMAKE_SOURCE_DIR}/test/make_test_feedforward_model_onnx.py
        COMMENT "Generating ONNX feedforward test fixture (float32, nu=ny=2)"
        VERBATIM
    )
    add_custom_target(feedforward_test_models_onnx
        DEPENDS ${FEEDFORWARD_TEST_MODEL_ONNX_F64} ${FEEDFORWARD_TEST_MODEL_ONNX_F32}
    )

    set(NN_CONTROLLER_TEST_MODEL_ONNX ${CMAKE_CURRENT_BINARY_DIR}/nn_controller_test_model.onnx)
    add_custom_command(
        OUTPUT ${NN_CONTROLLER_TEST_MODEL_ONNX}
        COMMAND ${Python3_EXECUTABLE} ${CMAKE_SOURCE_DIR}/test/make_test_nn_controller_model_onnx.py
                --kp 1.0 --ki 1.0
                --out ${NN_CONTROLLER_TEST_MODEL_ONNX}
        DEPENDS ${CMAKE_SOURCE_DIR}/test/make_test_nn_controller_model_onnx.py
        COMMENT "Generating ONNX NN controller test fixture (kp=ki=1)"
        VERBATIM
    )
    add_custom_target(nn_controller_test_models_onnx
        DEPENDS ${NN_CONTROLLER_TEST_MODEL_ONNX}
    )

    set(NLLFR_TEST_MODEL_ONNX ${CMAKE_CURRENT_BINARY_DIR}/nllfr_test_model.onnx)
    set(NLLFR_DISTURBANCE_TEST_MODEL_ONNX ${CMAKE_CURRENT_BINARY_DIR}/nllfr_disturbance_test_model.onnx)
    add_custom_command(
        OUTPUT ${NLLFR_TEST_MODEL_ONNX}
        COMMAND ${Python3_EXECUTABLE} ${CMAKE_SOURCE_DIR}/test/make_test_nllfr_model_onnx.py
                --dt 0.01
                --out ${NLLFR_TEST_MODEL_ONNX}
        DEPENDS ${CMAKE_SOURCE_DIR}/test/make_test_nllfr_model_onnx.py
        COMMENT "Generating ONNX NL-LFR test fixture (no disturbance, dt=0.01)"
        VERBATIM
    )
    add_custom_command(
        OUTPUT ${NLLFR_DISTURBANCE_TEST_MODEL_ONNX}
        COMMAND ${Python3_EXECUTABLE} ${CMAKE_SOURCE_DIR}/test/make_test_nllfr_model_onnx.py
                --dt 0.01 --disturbance
                --out ${NLLFR_DISTURBANCE_TEST_MODEL_ONNX}
        DEPENDS ${CMAKE_SOURCE_DIR}/test/make_test_nllfr_model_onnx.py
        COMMENT "Generating ONNX NL-LFR test fixture (with disturbance, dt=0.01)"
        VERBATIM
    )
    add_custom_target(nllfr_test_models_onnx
        DEPENDS ${NLLFR_TEST_MODEL_ONNX} ${NLLFR_DISTURBANCE_TEST_MODEL_ONNX}
    )
endif()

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
    ${CMAKE_SOURCE_DIR}/test/test_sync_loop.cpp
    ${CMAKE_SOURCE_DIR}/test/test_controller_phases.cpp
    ${CMAKE_SOURCE_DIR}/test/test_simulator.cpp
    ${CMAKE_SOURCE_DIR}/test/test_state_estimator.cpp
    ${CMAKE_SOURCE_DIR}/test/test_statefeedback_controller.cpp
    ${CMAKE_SOURCE_DIR}/test/test_lti_statefeedback.cpp
    ${CMAKE_SOURCE_DIR}/test/test_output_feedback_controller.cpp
    ${CMAKE_SOURCE_DIR}/test/test_io_logger.cpp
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

if(BUILD_WITH_TORCH)
    target_sources(unit_tests PRIVATE
        ${CMAKE_SOURCE_DIR}/test/test_torch_feedforward_simulator.cpp
        ${CMAKE_SOURCE_DIR}/test/test_torch_nn_controller.cpp
        ${CMAKE_SOURCE_DIR}/test/test_torch_nllfr_simulator.cpp
    )
    add_dependencies(unit_tests feedforward_test_models nn_controller_test_models nllfr_test_models)
    target_compile_definitions(unit_tests PRIVATE
        FEEDFORWARD_TEST_MODEL_F64_PATH="${FEEDFORWARD_TEST_MODEL_F64}"
        FEEDFORWARD_TEST_MODEL_F32_PATH="${FEEDFORWARD_TEST_MODEL_F32}"
        NN_CONTROLLER_TEST_MODEL_PATH="${NN_CONTROLLER_TEST_MODEL}"
        NLLFR_TEST_MODEL_PATH="${NLLFR_TEST_MODEL}"
        NLLFR_DISTURBANCE_TEST_MODEL_PATH="${NLLFR_DISTURBANCE_TEST_MODEL}"
    )

    target_include_directories(unit_tests PRIVATE ${TORCH_INCLUDE_DIRS})
    target_link_libraries(unit_tests PRIVATE ${TORCH_LIBRARIES})
endif()

if(BUILD_WITH_ONNX)
    target_sources(unit_tests PRIVATE
        ${CMAKE_SOURCE_DIR}/test/test_onnx_feedforward_simulator.cpp
        ${CMAKE_SOURCE_DIR}/test/test_onnx_nn_controller.cpp
        ${CMAKE_SOURCE_DIR}/test/test_onnx_nllfr_simulator.cpp
    )
    add_dependencies(unit_tests feedforward_test_models_onnx nn_controller_test_models_onnx nllfr_test_models_onnx)
    target_compile_definitions(unit_tests PRIVATE
        FEEDFORWARD_TEST_MODEL_ONNX_F64_PATH="${FEEDFORWARD_TEST_MODEL_ONNX_F64}"
        FEEDFORWARD_TEST_MODEL_ONNX_F32_PATH="${FEEDFORWARD_TEST_MODEL_ONNX_F32}"
        NN_CONTROLLER_TEST_MODEL_ONNX_PATH="${NN_CONTROLLER_TEST_MODEL_ONNX}"
        NLLFR_TEST_MODEL_ONNX_PATH="${NLLFR_TEST_MODEL_ONNX}"
        NLLFR_DISTURBANCE_TEST_MODEL_ONNX_PATH="${NLLFR_DISTURBANCE_TEST_MODEL_ONNX}"
    )

    target_include_directories(unit_tests PRIVATE ${ONNXRUNTIME_ROOT}/include)
    target_link_libraries(unit_tests PRIVATE onnxruntime)
endif()

include(GoogleTest)
gtest_discover_tests(unit_tests)