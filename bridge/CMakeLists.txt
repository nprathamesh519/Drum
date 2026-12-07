cmake_minimum_required(VERSION 3.22)

project(GestureDrumBridge VERSION 0.5.0 LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

if(NOT TARGET juce::juce_core)
    set(JUCE_DIR "" CACHE PATH "Optional path to a local JUCE checkout")
    if(JUCE_DIR AND EXISTS "${JUCE_DIR}/CMakeLists.txt")
        add_subdirectory("${JUCE_DIR}" "${CMAKE_BINARY_DIR}/juce_build")
    else()
        include(FetchContent)
        FetchContent_Declare(
            JUCE
            GIT_REPOSITORY https://github.com/juce-framework/JUCE.git
            GIT_TAG 8.0.4
            GIT_SHALLOW TRUE
        )
        FetchContent_MakeAvailable(JUCE)
    endif()
endif()

juce_add_console_app(GestureDrumBridge
    PRODUCT_NAME "GestureDrumBridge"
)

target_sources(GestureDrumBridge PRIVATE
    Source/BridgeService.h
    Source/BridgeService.cpp
    Source/Main.cpp
    "${CMAKE_CURRENT_SOURCE_DIR}/../audio_engine/Source/GestureEvent.h"
)

target_include_directories(GestureDrumBridge PRIVATE
    Source
    "${CMAKE_CURRENT_SOURCE_DIR}/../audio_engine/Source"
)

target_compile_definitions(GestureDrumBridge PRIVATE
    JUCE_WEB_BROWSER=0
    JUCE_USE_CURL=0
)

target_link_libraries(GestureDrumBridge
    PRIVATE
        juce::juce_audio_basics
        juce::juce_audio_devices
        juce::juce_core
        juce::juce_data_structures
        juce::juce_events
        juce::juce_osc
    PUBLIC
        juce::juce_recommended_config_flags
        juce::juce_recommended_warning_flags
)
