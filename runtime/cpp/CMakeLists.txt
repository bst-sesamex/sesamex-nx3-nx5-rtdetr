cmake_minimum_required(VERSION 3.15)
project(rtdetr_deploy VERSION 0.0.1)

include("${CMAKE_CURRENT_SOURCE_DIR}/tools/cmake/common_setup.cmake")

add_executable(rtdetr-infer ${sources})
target_link_libraries(rtdetr-infer ${OpenCV_LIBS} ${BSNN_LIB} ${BSRPC_LIB} pthread dl)
target_link_opencv_sysroot_math(rtdetr-infer)
target_link_options(rtdetr-infer PRIVATE $<$<CONFIG:Release>:-s>)

install(TARGETS rtdetr-infer DESTINATION ${CMAKE_CURRENT_SOURCE_DIR}/prebuild/app)
