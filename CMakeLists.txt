cmake_minimum_required(VERSION 3.15)

project(rknn_locate_anything_demo C CXX)

set(CMAKE_CXX_STANDARD 11)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

# The demo runs on the RK3588 host and sends the RK1828-exported models to
# the attached RKNN3 device. Select a device explicitly with RKNN3_DEVICE_ID.
if(NOT TARGET_SOC)
    set(TARGET_SOC rk3588 CACHE STRING "RKNN3 host SoC")
endif()
if(NOT CMAKE_BUILD_TYPE)
    set(CMAKE_BUILD_TYPE Release CACHE STRING "Build type")
endif()

if(ENABLE_ASAN)
    message(STATUS "BUILD WITH ADDRESS SANITIZER")
    set(CMAKE_C_FLAGS_DEBUG "${CMAKE_C_FLAGS_DEBUG} -fno-omit-frame-pointer -fsanitize=address")
    set(CMAKE_CXX_FLAGS_DEBUG "${CMAKE_CXX_FLAGS_DEBUG} -fno-omit-frame-pointer -fsanitize=address")
    set(CMAKE_LINKER_FLAGS_DEBUG "${CMAKE_LINKER_FLAGS_DEBUG} -fno-omit-frame-pointer -fsanitize=address")
endif()

include_directories(${CMAKE_CURRENT_SOURCE_DIR}/include)

# Keep the same build order and output directories as the YOLO11 reference.
add_subdirectory(${CMAKE_CURRENT_SOURCE_DIR}/3rdparty/ 3rdparty.out)
add_subdirectory(${CMAKE_CURRENT_SOURCE_DIR}/utils/ utils.out)

set(RKNN3_LIB_PATH ${CMAKE_CURRENT_SOURCE_DIR}/rknn_lib)
link_directories(${RKNN3_LIB_PATH})

add_executable(${PROJECT_NAME}
    src/main.cc
    src/locate_anything.cc
    src/rknn_locate_anything_llm.cc
    src/rknn_locate_anything_vision.cc
)

target_link_libraries(${PROJECT_NAME}
    timeutils
    imageutils
    imagedrawing
    fileutils
    ${LIBRKNNAPI}
    ${LIBTOKENIZER}
    dl
)

if(CMAKE_SYSTEM_NAME STREQUAL "Android")
    target_link_libraries(${PROJECT_NAME} log)
endif()

if(CMAKE_SYSTEM_NAME STREQUAL "Linux")
    set(THREADS_PREFER_PTHREAD_FLAG ON)
    find_package(Threads REQUIRED)
    target_link_libraries(${PROJECT_NAME} Threads::Threads)
endif()

target_include_directories(${PROJECT_NAME} PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}
    ${LIBRKNNAPI_INCLUDES}
    ${LIBTOKENIZER_INCLUDES}
)

# build/rknn_locate_anything_demo finds rknn_lib beside the build directory.
# Installed binaries instead find the libraries installed in ./lib.
set_target_properties(${PROJECT_NAME} PROPERTIES
    BUILD_RPATH "\$ORIGIN/../rknn_lib"
    INSTALL_RPATH "\$ORIGIN/lib"
)

message(STATUS "TARGET_SOC (host) = ${TARGET_SOC}")
message(STATUS "LIBRKNNAPI = ${LIBRKNNAPI}")
message(STATUS "LIBTOKENIZER = ${LIBTOKENIZER}")
message(STATUS "TARGET_LIB_ARCH = ${TARGET_LIB_ARCH}")

install(TARGETS ${PROJECT_NAME} DESTINATION .)
option(INSTALL_MODELS "Install the runtime model files" OFF)
if(INSTALL_MODELS)
    install(DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR}/model/ DESTINATION model)
endif()
