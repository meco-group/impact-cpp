cmake_minimum_required(VERSION 3.10)

############################################################
# Double integrator example
# -------------------------
add_executable(double_integrator_example
    double_integrator/double_integrator_impact.cpp
)

target_link_libraries(double_integrator_example
    impact_cpp
)

target_include_directories(double_integrator_example PRIVATE
    ${CMAKE_SOURCE_DIR}/include
)
############################################################

############################################################
# Double integrator LTI state feedback benchmark example
# ------------------------------------------------------
add_executable(double_integrator_lti_example
    double_integrator/double_integrator_lti.cpp
)

target_link_libraries(double_integrator_lti_example
    impact_cpp
)

target_include_directories(double_integrator_lti_example PRIVATE
    ${CMAKE_SOURCE_DIR}/include
)
############################################################

############################################################
# Double integrator open loop example
# ------------------------------------------------------
add_executable(double_integrator_open_loop_example
    double_integrator/double_integrator_open_loop.cpp
)

target_link_libraries(double_integrator_open_loop_example
    impact_cpp
)

target_include_directories(double_integrator_open_loop_example PRIVATE
    ${CMAKE_SOURCE_DIR}/include
)
############################################################

############################################################
# Double integrator state estimator example
# ------------------------------------------------------
add_executable(double_integrator_state_estimation_example
    double_integrator/double_integrator_state_estimation.cpp
)

target_link_libraries(double_integrator_state_estimation_example
    impact_cpp
)

target_include_directories(double_integrator_state_estimation_example PRIVATE
    ${CMAKE_SOURCE_DIR}/include
)
############################################################


############################################################
# Double integrator output feedback example
# ------------------------------------------------------
add_executable(double_integrator_output_feedback_example
    double_integrator/double_integrator_output_feedback.cpp
)

target_link_libraries(double_integrator_output_feedback_example
    impact_cpp
)

target_include_directories(double_integrator_output_feedback_example PRIVATE
    ${CMAKE_SOURCE_DIR}/include
)
############################################################


############################################################
# Bicycle example
# ---------------
add_executable(bicycle_example
    bicycle/bicycle_impact.cpp
)

target_link_libraries(bicycle_example
    impact_cpp
)

target_include_directories(bicycle_example PRIVATE
    ${CMAKE_SOURCE_DIR}/include
)
############################################################