cmake_minimum_required(VERSION 3.10)
project(mini_adas_cpp)

set(CMAKE_CXX_STANDARD 17)

find_package(OpenCV REQUIRED)

add_executable(smoke smoke.cpp)
target_link_libraries(smoke ${OpenCV_LIBS})

add_executable(detect detect.cpp)
target_link_libraries(detect ${OpenCV_LIBS})