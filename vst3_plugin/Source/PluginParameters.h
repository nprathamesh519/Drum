#pragma once

#include <juce_audio_processors/juce_audio_processors.h>
#include <array>

namespace gesturedrum
{

namespace ParamIds
{
inline constexpr const char* masterVolume       = "masterVolume";
inline constexpr const char* kickVolume         = "kickVolume";
inline constexpr const char* snareVolume        = "snareVolume";
inline constexpr const char* hihatVolume        = "hihatVolume";
inline constexpr const char* tomVolume          = "tomVolume";
inline constexpr const char* crashVolume        = "crashVolume";
inline constexpr const char* rideVolume         = "rideVolume";
inline constexpr const char* velocitySensitivity = "velocitySensitivity";
inline constexpr const char* midiInputEnabled   = "midiInputEnabled";
inline constexpr const char* gestureInputEnabled = "gestureInputEnabled";
inline constexpr const char* audioOutputEnabled = "audioOutputEnabled";
} // namespace ParamIds

struct ParameterPointers
{
    std::atomic<float>* masterVolume { nullptr };
    std::atomic<float>* kickVolume { nullptr };
    std::atomic<float>* snareVolume { nullptr };
    std::atomic<float>* hihatVolume { nullptr };
    std::atomic<float>* tomVolume { nullptr };
    std::atomic<float>* crashVolume { nullptr };
    std::atomic<float>* rideVolume { nullptr };
    std::atomic<float>* velocitySensitivity { nullptr };
    std::atomic<float>* midiInputEnabled { nullptr };
    std::atomic<float>* gestureInputEnabled { nullptr };
    std::atomic<float>* audioOutputEnabled { nullptr };
};

class PluginParameters
{
public:
    static juce::AudioProcessorValueTreeState::ParameterLayout createLayout();
    static ParameterPointers bindPointers(juce::AudioProcessorValueTreeState& apvts);
    static void resetToDefaults(juce::AudioProcessorValueTreeState& apvts);

    static float getInstrumentGainForMidiNote(const ParameterPointers& ptrs,
                                              int canonicalMidiNote) noexcept;
};

} // namespace gesturedrum
