cmake_minimum_required(VERSION 3.20)
project(opencast VERSION 0.1.0 LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

set(OPENCAST_VARIANT "thin" CACHE STRING "Build variant: thin or cuda")
set_property(CACHE OPENCAST_VARIANT PROPERTY STRINGS thin cuda)

option(OPENCAST_BUILD_GUI "Build the X11/GLX Dear ImGui GUI executable" ON)
option(OPENCAST_BUILD_TESTS "Build CTest unit and integration tests" ON)

find_package(Threads REQUIRED)
find_package(OpenSSL REQUIRED COMPONENTS Crypto)

set(THIRD_PARTY_DIR "${CMAKE_SOURCE_DIR}/third_party")
set(IMGUI_DIR "${THIRD_PARTY_DIR}/imgui")
set(ORT_INC_DIR "${THIRD_PARTY_DIR}/onnxruntime/include")

add_library(opencast_core STATIC
    src/core/logger.cpp
    src/core/config.cpp
    src/core/gpu_probe.cpp
    src/core/model_registry.cpp
    src/core/ort_loader.cpp
    src/core/maxine_plugin.cpp
    src/audio/audio_devices.cpp
    src/audio/virtual_audio.cpp
    src/audio/pulse_io.cpp
    src/audio/deepfilter_engine.cpp
    src/audio/voice_fx.cpp
    src/audio/audio_pipeline.cpp
    src/video/v4l2_device.cpp
    src/video/image_ops.cpp
    src/video/matting_engine.cpp
    src/video/face_tracker.cpp
    src/video/video_pipeline.cpp
)

target_include_directories(opencast_core PUBLIC
    "${CMAKE_SOURCE_DIR}/src"
    "${THIRD_PARTY_DIR}"
    "${THIRD_PARTY_DIR}/stb"
    "${ORT_INC_DIR}"
)

target_compile_definitions(opencast_core PUBLIC
    OPENCAST_VERSION="${PROJECT_VERSION}"
    OPENCAST_VARIANT="${OPENCAST_VARIANT}"
)

target_compile_options(opencast_core PRIVATE -Wall -Wextra -Wpedantic)
target_link_libraries(opencast_core PUBLIC
    OpenSSL::Crypto
    Threads::Threads
    ${CMAKE_DL_LIBS}
)

if(OPENCAST_BUILD_GUI)
    find_package(X11 REQUIRED)

    add_library(imgui_lib STATIC
        "${IMGUI_DIR}/imgui.cpp"
        "${IMGUI_DIR}/imgui_draw.cpp"
        "${IMGUI_DIR}/imgui_tables.cpp"
        "${IMGUI_DIR}/imgui_widgets.cpp"
        "${IMGUI_DIR}/backends/imgui_impl_opengl3.cpp"
    )
    target_include_directories(imgui_lib PUBLIC
        "${IMGUI_DIR}"
        "${IMGUI_DIR}/backends"
    )
    target_link_libraries(imgui_lib PUBLIC ${CMAKE_DL_LIBS})

    add_executable(opencast
        src/main.cpp
        src/ui/x11_gl_window.cpp
        src/ui/app_ui.cpp
    )
    target_compile_options(opencast PRIVATE -Wall -Wextra)
    target_link_libraries(opencast PRIVATE
        opencast_core
        imgui_lib
        ${X11_LIBRARIES}
        ${CMAKE_DL_LIBS}
        Threads::Threads
    )
    target_include_directories(opencast PRIVATE ${X11_INCLUDE_DIR})

    install(TARGETS opencast RUNTIME DESTINATION bin)
endif()

if(OPENCAST_BUILD_TESTS)
    enable_testing()

    add_executable(test_core tests/test_core.cpp)
    target_link_libraries(test_core PRIVATE opencast_core)
    add_test(NAME test_core COMMAND test_core)

    add_executable(test_audio_pipeline tests/test_audio_pipeline.cpp)
    target_link_libraries(test_audio_pipeline PRIVATE opencast_core)
    add_test(NAME test_audio_pipeline COMMAND test_audio_pipeline)

    add_executable(test_video_pipeline tests/test_video_pipeline.cpp)
    target_link_libraries(test_video_pipeline PRIVATE opencast_core)
    add_test(NAME test_video_pipeline COMMAND test_video_pipeline)
endif()
