#include "PluginParameters.h"

namespace gesturedrum
{

juce::AudioProcessorValueTreeState::ParameterLayout PluginParameters::createLayout()
{
    std::vector<std::unique_ptr<juce::RangedAudioParameter>> params;

    auto makeGainParam = [](const char* id, const char* name, float defVal)
    {
        return std::make_unique<juce::AudioParameterFloat>(
            juce::ParameterID { id, 1 },
            name,
            juce::NormalisableRange<float>(0.0f, 1.5f, 0.01f),
            defVal);
    };

    params.push_back(makeGainParam(ParamIds::masterVolume, "Master Volume", 0.85f));
    params.push_back(makeGainParam(ParamIds::kickVolume,   "Kick Volume",   1.00f));
    params.push_back(makeGainParam(ParamIds::snareVolume,  "Snare Volume",  1.00f));
    params.push_back(makeGainParam(ParamIds::hihatVolume,  "Hi-Hat Volume", 0.95f));
    params.push_back(makeGainParam(ParamIds::tomVolume,    "Tom Volume",    1.00f));
    params.push_back(makeGainParam(ParamIds::crashVolume,  "Crash Volume",  0.90f));
    params.push_back(makeGainParam(ParamIds::rideVolume,   "Ride Volume",   0.90f));

    params.push_back(std::make_unique<juce::AudioParameterFloat>(
        juce::ParameterID { ParamIds::velocitySensitivity, 1 },
        "Velocity Sensitivity",
        juce::NormalisableRange<float>(0.10f, 2.00f, 0.01f),
        1.00f));

    params.push_back(std::make_unique<juce::AudioParameterBool>(
        juce::ParameterID { ParamIds::midiInputEnabled, 1 },
        "MIDI Input Enable",
        true));

    params.push_back(std::make_unique<juce::AudioParameterBool>(
        juce::ParameterID { ParamIds::gestureInputEnabled, 1 },
        "Gesture Input Enable",
        true));

    params.push_back(std::make_unique<juce::AudioParameterBool>(
        juce::ParameterID { ParamIds::audioOutputEnabled, 1 },
        "Audio Output Enable",
        true));

    return { params.begin(), params.end() };
}

ParameterPointers PluginParameters::bindPointers(juce::AudioProcessorValueTreeState& apvts)
{
    ParameterPointers ptrs;
    ptrs.masterVolume       = apvts.getRawParameterValue(ParamIds::masterVolume);
    ptrs.kickVolume         = apvts.getRawParameterValue(ParamIds::kickVolume);
    ptrs.snareVolume        = apvts.getRawParameterValue(ParamIds::snareVolume);
    ptrs.hihatVolume        = apvts.getRawParameterValue(ParamIds::hihatVolume);
    ptrs.tomVolume          = apvts.getRawParameterValue(ParamIds::tomVolume);
    ptrs.crashVolume        = apvts.getRawParameterValue(ParamIds::crashVolume);
    ptrs.rideVolume         = apvts.getRawParameterValue(ParamIds::rideVolume);
    ptrs.velocitySensitivity = apvts.getRawParameterValue(ParamIds::velocitySensitivity);
    ptrs.midiInputEnabled   = apvts.getRawParameterValue(ParamIds::midiInputEnabled);
    ptrs.gestureInputEnabled = apvts.getRawParameterValue(ParamIds::gestureInputEnabled);
    ptrs.audioOutputEnabled = apvts.getRawParameterValue(ParamIds::audioOutputEnabled);
    return ptrs;
}

void PluginParameters::resetToDefaults(juce::AudioProcessorValueTreeState& apvts)
{
    for (auto* param : apvts.processor.getParameters())
    {
        if (auto* ranged = dynamic_cast<juce::RangedAudioParameter*>(param))
            ranged->setValueNotifyingHost(ranged->getDefaultValue());
    }
}

float PluginParameters::getInstrumentGainForMidiNote(const ParameterPointers& ptrs,
                                                     int canonicalMidiNote) noexcept
{
    auto read = [](std::atomic<float>* p, float fallback) noexcept
    {
        return p != nullptr ? p->load(std::memory_order_relaxed) : fallback;
    };

    switch (canonicalMidiNote)
    {
        case 36: return read(ptrs.kickVolume, 1.0f);
        case 38: return read(ptrs.snareVolume, 1.0f);
        case 42: return read(ptrs.hihatVolume, 1.0f);
        case 49: return read(ptrs.crashVolume, 1.0f);
        case 50:
        case 43: return read(ptrs.tomVolume, 1.0f);
        case 51: return read(ptrs.rideVolume, 1.0f);
        default: return 1.0f;
    }
}

} // namespace gesturedrum
