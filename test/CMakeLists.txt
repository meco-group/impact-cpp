cmake_minimum_required(VERSION 3.10)


add_executable(loading_impact_test
    ${CMAKE_SOURCE_DIR}/test/loading_impact_test.cpp
)
target_include_directories(loading_impact_test PRIVATE
    ${CMAKE_SOURCE_DIR}/include/impact_cpp
)

# --------------------------------------------------------
add_executable(open_loop_sequence_test
    ${CMAKE_SOURCE_DIR}/test/open_loop_sequence_test.cpp
)
target_include_directories(open_loop_sequence_test PRIVATE
    ${CMAKE_SOURCE_DIR}/include/impact_cpp
)
