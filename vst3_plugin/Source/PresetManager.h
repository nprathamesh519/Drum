#pragma once

#include "MidiEventHandler.h"
#include <juce_audio_processors/juce_audio_processors.h>
#include <juce_core/juce_core.h>
#include <vector>

namespace gesturedrum
{

struct DrumPreset
{
    juce::String name;
    bool isBuiltin { false };
    juce::File sourceFile;
    std::map<juce::String, float> parameters;
    MidiMappingTable midiMapping;
};

/**
 * Manages built-in drum kit presets and user-saved preset JSON files
 * without overwriting built-in presets.
 */
class PresetManager
{
public:
    PresetManager(juce::AudioProcessorValueTreeState& apvts,
                  MidiEventHandler& midiHandler);

    void scanPresets(const juce::File& builtinPresetsDir,
                     const juce::File& userPresetsDir);

    const std::vector<DrumPreset>& getPresets() const noexcept { return presets_; }
    juce::StringArray getPresetNames() const;
    int getCurrentPresetIndex() const noexcept { return currentIndex_; }

    bool loadPresetByIndex(int index);
    bool loadPresetByName(const juce::String& name);
    bool saveUserPreset(const juce::String& name, const juce::File& userPresetsDir);

private:
    void addEmbeddedBuiltinsIfMissing();
    static bool parsePresetJson(const juce::File& file, bool isBuiltin, DrumPreset& outPreset);

    juce::AudioProcessorValueTreeState& apvts_;
    MidiEventHandler& midiHandler_;
    std::vector<DrumPreset> presets_;
    int currentIndex_ { 0 };
};

} // namespace gesturedrum
