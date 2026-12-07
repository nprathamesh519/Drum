cmake_minimum_required(VERSION 3.22)

project(GestureDrumAudioEngine VERSION 0.4.0 LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

option(GESTUREDRUM_ENABLE_ASIO "Enable Steinberg ASIO support if ASIO_SDK_DIR is provided" OFF)
set(JUCE_DIR "" CACHE PATH "Optional path to a local JUCE checkout")
set(ASIO_SDK_DIR "" CACHE PATH "Optional path to Steinberg ASIO SDK")

if(JUCE_DIR AND EXISTS "${JUCE_DIR}/CMakeLists.txt")
    message(STATUS "Using local JUCE from: ${JUCE_DIR}")
    add_subdirectory("${JUCE_DIR}" "${CMAKE_BINARY_DIR}/juce_build")
else()
    include(FetchContent)
    message(STATUS "Fetching JUCE 8.0.4 via CMake FetchContent...")
    FetchContent_Declare(
        JUCE
        GIT_REPOSITORY https://github.com/juce-framework/JUCE.git
        GIT_TAG 8.0.4
        GIT_SHALLOW TRUE
    )
    FetchContent_MakeAvailable(JUCE)
endif()

set(GESTUREDRUM_ENGINE_SOURCES
    Source/AudioEngine.h
    Source/AudioEngine.cpp
    Source/DrumSampler.h
    Source/DrumSampler.cpp
    Source/GestureEvent.h
    Source/GestureReceiver.h
    Source/GestureReceiver.cpp
    Source/LockFreeQueue.h
    Source/SampleManager.h
    Source/SampleManager.cpp
)

# Standalone JUCE Desktop Application
juce_add_gui_app(GestureDrumAudioEngine
    PRODUCT_NAME "GestureDrum Vision"
    COMPANY_NAME "GestureDrum Vision"
    VERSION 0.4.0
)

target_sources(GestureDrumAudioEngine PRIVATE
    ${GESTUREDRUM_ENGINE_SOURCES}
    Source/Main.cpp
    Source/MainComponent.h
    Source/MainComponent.cpp
)

target_include_directories(GestureDrumAudioEngine PRIVATE Source)

target_compile_definitions(GestureDrumAudioEngine PRIVATE
    JUCE_WEB_BROWSER=0
    JUCE_USE_CURL=0
    JUCE_APPLICATION_NAME_STRING="$<TARGET_PROPERTY:GestureDrumAudioEngine,JUCE_PRODUCT_NAME>"
    JUCE_APPLICATION_VERSION_STRING="$<TARGET_PROPERTY:GestureDrumAudioEngine,JUCE_VERSION>"
    GESTUREDRUM_DEFAULT_SAMPLES_DIR="${CMAKE_CURRENT_SOURCE_DIR}/Resources/Samples"
)

if(GESTUREDRUM_ENABLE_ASIO AND ASIO_SDK_DIR AND EXISTS "${ASIO_SDK_DIR}")
    message(STATUS "Enabling ASIO support using SDK: ${ASIO_SDK_DIR}")
    target_compile_definitions(GestureDrumAudioEngine PRIVATE JUCE_ASIO=1)
    target_include_directories(GestureDrumAudioEngine PRIVATE "${ASIO_SDK_DIR}/common")
endif()

target_link_libraries(GestureDrumAudioEngine
    PRIVATE
        juce::juce_audio_basics
        juce::juce_audio_devices
        juce::juce_audio_formats
        juce::juce_audio_utils
        juce::juce_core
        juce::juce_data_structures
        juce::juce_events
        juce::juce_graphics
        juce::juce_gui_basics
        juce::juce_gui_extra
        juce::juce_osc
    PUBLIC
        juce::juce_recommended_config_flags
        juce::juce_recommended_lto_flags
        juce::juce_recommended_warning_flags
)

# Automated C++ Console Test Runner (runs without audio hardware)
enable_testing()

juce_add_console_app(GestureDrumAudioTests
    PRODUCT_NAME "GestureDrumAudioTests"
)

target_sources(GestureDrumAudioTests PRIVATE
    ${GESTUREDRUM_ENGINE_SOURCES}
    Tests/AudioEngineTests.cpp
)

target_include_directories(GestureDrumAudioTests PRIVATE Source)

target_compile_definitions(GestureDrumAudioTests PRIVATE
    JUCE_WEB_BROWSER=0
    JUCE_USE_CURL=0
    GESTUREDRUM_DEFAULT_SAMPLES_DIR="${CMAKE_CURRENT_SOURCE_DIR}/Resources/Samples"
)

target_link_libraries(GestureDrumAudioTests
    PRIVATE
        juce::juce_audio_basics
        juce::juce_audio_devices
        juce::juce_audio_formats
        juce::juce_audio_utils
        juce::juce_core
        juce::juce_data_structures
        juce::juce_events
        juce::juce_osc
    PUBLIC
        juce::juce_recommended_config_flags
        juce::juce_recommended_warning_flags
)

add_test(NAME GestureDrumAudioTests COMMAND GestureDrumAudioTests)
