cmake_minimum_required(VERSION 3.22)

project(GestureDrumVST3 VERSION 0.5.0 LANGUAGES CXX)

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

set(AUDIO_ENGINE_DIR "${CMAKE_CURRENT_SOURCE_DIR}/../audio_engine")
set(SHARED_DIR "${CMAKE_CURRENT_SOURCE_DIR}/../shared")

set(GESTUREDRUM_SHARED_AUDIO_SOURCES
    "${AUDIO_ENGINE_DIR}/Source/DrumSampler.h"
    "${AUDIO_ENGINE_DIR}/Source/DrumSampler.cpp"
    "${AUDIO_ENGINE_DIR}/Source/GestureEvent.h"
    "${AUDIO_ENGINE_DIR}/Source/LockFreeQueue.h"
    "${AUDIO_ENGINE_DIR}/Source/SampleManager.h"
    "${AUDIO_ENGINE_DIR}/Source/SampleManager.cpp"
)

set(GESTUREDRUM_PLUGIN_SOURCES
    ${GESTUREDRUM_SHARED_AUDIO_SOURCES}
    Source/GestureDrumAudioProcessor.h
    Source/GestureDrumAudioProcessor.cpp
    Source/GestureDrumAudioProcessorEditor.h
    Source/GestureDrumAudioProcessorEditor.cpp
    Source/GestureEventProcessor.h
    Source/GestureEventProcessor.cpp
    Source/MidiEventHandler.h
    Source/MidiEventHandler.cpp
    Source/PluginParameters.h
    Source/PluginParameters.cpp
    Source/PresetManager.h
    Source/PresetManager.cpp
)

juce_add_plugin(GestureDrumVST3
    COMPANY_NAME "GestureDrum Vision"
    PRODUCT_NAME "GestureDrum Vision"
    PLUGIN_MANUFACTURER_CODE GdvP
    PLUGIN_CODE GdV5
    FORMATS VST3 Standalone
    IS_SYNTH TRUE
    NEEDS_MIDI_INPUT TRUE
    NEEDS_MIDI_OUTPUT TRUE
    IS_MIDI_EFFECT FALSE
    EDITOR_WANTS_KEYBOARD_FOCUS FALSE
    COPY_PLUGIN_AFTER_BUILD TRUE
    VST3_CATEGORIES "Instrument|Drum"
)

target_sources(GestureDrumVST3 PRIVATE ${GESTUREDRUM_PLUGIN_SOURCES})

target_include_directories(GestureDrumVST3 PRIVATE
    Source
    "${AUDIO_ENGINE_DIR}/Source"
)

target_compile_definitions(GestureDrumVST3 PUBLIC
    JUCE_WEB_BROWSER=0
    JUCE_USE_CURL=0
    JUCE_VST3_CAN_REPLACE_VST2=0
    GESTUREDRUM_DEFAULT_SAMPLES_DIR="${AUDIO_ENGINE_DIR}/Resources/Samples"
    GESTUREDRUM_SHARED_DIR="${SHARED_DIR}"
)

target_link_libraries(GestureDrumVST3
    PRIVATE
        juce::juce_audio_basics
        juce::juce_audio_devices
        juce::juce_audio_formats
        juce::juce_audio_plugin_client
        juce::juce_audio_processors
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

# Automated VST3 Processor/MIDI/Preset C++ Tests (runs headless without a DAW)
enable_testing()

juce_add_console_app(GestureDrumVST3Tests
    PRODUCT_NAME "GestureDrumVST3Tests"
)

target_sources(GestureDrumVST3Tests PRIVATE
    ${GESTUREDRUM_PLUGIN_SOURCES}
    Tests/Vst3PluginTests.cpp
)

target_include_directories(GestureDrumVST3Tests PRIVATE
    Source
    "${AUDIO_ENGINE_DIR}/Source"
)

target_compile_definitions(GestureDrumVST3Tests PRIVATE
    JUCE_WEB_BROWSER=0
    JUCE_USE_CURL=0
    JucePlugin_Build_VST3=0
    JucePlugin_Build_Standalone=0
    JucePlugin_Name="GestureDrum Vision"
    JucePlugin_ProducesMidiOutput=1
    JucePlugin_WantsMidiInput=1
    JucePlugin_IsSynth=1
    JucePlugin_IsMidiEffect=0
    GESTUREDRUM_DEFAULT_SAMPLES_DIR="${AUDIO_ENGINE_DIR}/Resources/Samples"
    GESTUREDRUM_SHARED_DIR="${SHARED_DIR}"
)

target_link_libraries(GestureDrumVST3Tests
    PRIVATE
        juce::juce_audio_basics
        juce::juce_audio_devices
        juce::juce_audio_formats
        juce::juce_audio_processors
        juce::juce_audio_utils
        juce::juce_core
        juce::juce_data_structures
        juce::juce_events
        juce::juce_graphics
        juce::juce_gui_basics
        juce::juce_osc
    PUBLIC
        juce::juce_recommended_config_flags
        juce::juce_recommended_warning_flags
)

add_test(NAME GestureDrumVST3Tests COMMAND GestureDrumVST3Tests)
