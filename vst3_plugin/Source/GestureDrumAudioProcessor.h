#pragma once

#include "DrumSampler.h"
#include "GestureEventProcessor.h"
#include "MidiEventHandler.h"
#include "PluginParameters.h"
#include "PresetManager.h"
#include "SampleManager.h"
#include <juce_audio_processors/juce_audio_processors.h>
#include <atomic>

namespace gesturedrum
{

struct PluginTelemetrySnapshot
{
    juce::String currentInstrument { "-" };
    int currentMidiNote { 0 };
    int currentVelocity { 0 };
    uint64_t totalEvents { 0 };
    bool midiInputActive { false };
    bool gestureListening { false };
    bool gestureConnected { false };
    int loadedSampleCount { 0 };
    juce::String gestureError;
};

/**
 * VST3 / Standalone AudioProcessor for GestureDrum Vision.
 * Combines DAW MIDI input, optional non-audio OSC bridge gesture input,
 * lock-free SPSC event transfer, SampleManager, DrumSampler, and APVTS.
 */
class GestureDrumAudioProcessor : public juce::AudioProcessor
{
public:
    GestureDrumAudioProcessor();
    ~GestureDrumAudioProcessor() override;

    void prepareToPlay(double sampleRate, int samplesPerBlock) override;
    void releaseResources() override;
    bool isBusesLayoutSupported(const BusesLayout& layouts) const override;
    void processBlock(juce::AudioBuffer<float>& buffer,
                      juce::MidiBuffer& midiMessages) override;

    juce::AudioProcessorEditor* createEditor() override;
    bool hasEditor() const override { return true; }

    const juce::String getName() const override { return "GestureDrum Vision"; }
    bool acceptsMidi() const override { return true; }
    bool producesMidi() const override { return true; }
    bool isMidiEffect() const override { return false; }
    double getTailLengthSeconds() const override { return 2.0; }

    int getNumPrograms() override { return 1; }
    int getCurrentProgram() override { return 0; }
    void setCurrentProgram(int) override {}
    const juce::String getProgramName(int) override { return {}; }
    void changeProgramName(int, const juce::String&) override {}

    void getStateInformation(juce::MemoryBlock& destData) override;
    void setStateInformation(const void* data, int sizeInBytes) override;

    juce::AudioProcessorValueTreeState& getAPVTS() noexcept { return apvts_; }
    const SampleManager& getSampleManager() const noexcept { return sampleManager_; }
    MidiEventHandler& getMidiHandler() noexcept { return midiHandler_; }
    GestureEventProcessor& getGestureProcessor() noexcept { return gestureProcessor_; }
    PresetManager& getPresetManager() noexcept { return presetManager_; }

    int reloadSamples(const juce::File& customDir = {});
    bool triggerTestDrum(int midiNote, int velocity = 105) noexcept;
    void resetAllSettings();
    PluginTelemetrySnapshot getTelemetry() const;

private:
    static juce::File resolveDefaultSamplesDir();
    static juce::File resolveSharedPresetsDir();
    static juce::File resolveUserPresetsDir();
    void updateAtomicTelemetry(int midiNote, int velocity, bool fromMidi) noexcept;

    juce::AudioProcessorValueTreeState apvts_;
    ParameterPointers paramPtrs_;

    SampleManager sampleManager_;
    DrumSampler drumSampler_;
    MidiEventHandler midiHandler_;
    GestureEventProcessor gestureProcessor_;
    PresetManager presetManager_;

    std::atomic<int> lastMidiNote_ { 0 };
    std::atomic<int> lastVelocity_ { 0 };
    std::atomic<uint64_t> totalEvents_ { 0 };
    std::atomic<juce::int64> lastMidiActivityMs_ { 0 };

    JUCE_DECLARE_NON_COPYABLE_WITH_LEAK_DETECTOR(GestureDrumAudioProcessor)
};

} // namespace gesturedrum
