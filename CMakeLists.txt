cmake_minimum_required(VERSION 3.20)
project(stride LANGUAGES CXX)

set(CMAKE_CXX_EXTENSIONS OFF)
add_library(stride_features native/features.cpp native/model.cpp)
target_compile_features(stride_features PUBLIC cxx_std_20)
target_include_directories(stride_features PUBLIC native)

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
endif()
