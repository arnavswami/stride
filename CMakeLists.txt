cmake_minimum_required(VERSION 3.20)
project(stride LANGUAGES CXX)

set(CMAKE_CXX_EXTENSIONS OFF)
add_library(stride_features native/features.cpp native/model.cpp)
target_compile_features(stride_features PUBLIC cxx_std_20)
target_include_directories(stride_features PUBLIC native)

add_library(stride_packets native/packet.cpp native/reassembly.cpp)
target_compile_features(stride_packets PUBLIC cxx_std_20)
target_include_directories(stride_packets PUBLIC native)

add_executable(udp_demo native/udp_demo.cpp)
target_link_libraries(udp_demo PRIVATE stride_packets)

add_library(stride_simulation native/simulation.cpp)
target_link_libraries(stride_simulation PUBLIC stride_packets)

add_executable(simulate_loss native/simulate_loss.cpp)
target_link_libraries(simulate_loss PRIVATE stride_simulation)

add_executable(stride_benchmark native/benchmark.cpp)
target_link_libraries(stride_benchmark PRIVATE stride_features stride_simulation)

include(CTest)
if(BUILD_TESTING)
    add_executable(features_test tests/features_test.cpp)
    target_link_libraries(features_test PRIVATE stride_features)
    add_test(NAME features COMMAND features_test)

    add_executable(model_test tests/model_test.cpp)
    target_link_libraries(model_test PRIVATE stride_features)
    add_test(NAME model COMMAND model_test)

    add_executable(feature_probe tests/feature_probe.cpp)
    target_link_libraries(feature_probe PRIVATE stride_features)

    add_executable(replay_probe tests/replay_probe.cpp)
    target_link_libraries(replay_probe PRIVATE stride_features stride_simulation)

    add_executable(packet_test tests/packet_test.cpp)
    target_link_libraries(packet_test PRIVATE stride_packets)
    add_test(NAME packets COMMAND packet_test)

    add_executable(reassembly_test tests/reassembly_test.cpp)
    target_link_libraries(reassembly_test PRIVATE stride_packets)
    add_test(NAME reassembly COMMAND reassembly_test)

    add_executable(simulation_test tests/simulation_test.cpp)
    target_link_libraries(simulation_test PRIVATE stride_simulation)
    add_test(NAME simulation COMMAND simulation_test)
    add_test(NAME invalid_loss COMMAND simulate_loss --loss nan)
    add_test(NAME invalid_deadline COMMAND simulate_loss --deadline-ms 0)
    set_tests_properties(invalid_loss invalid_deadline PROPERTIES WILL_FAIL TRUE)

    find_package(Python3 3.15 COMPONENTS Interpreter)
    if(Python3_Interpreter_FOUND)
        add_test(NAME udp_loopback COMMAND Python3::Interpreter -B
            "${CMAKE_CURRENT_SOURCE_DIR}/tests/udp_loopback.py" $<TARGET_FILE:udp_demo>)
        set_tests_properties(udp_loopback PROPERTIES TIMEOUT 25)
    endif()
endif()
