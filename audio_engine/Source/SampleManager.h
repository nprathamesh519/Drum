#pragma once

#include <juce_audio_formats/juce_audio_formats.h>
#include <juce_core/juce_core.h>
#include <array>
#include <memory>
#include <vector>

namespace gesturedrum
{

struct DrumInstrumentSpec
{
    int midiNote;
    const char* name;
    const char* filename;
};

struct DrumSample
{
    int midiNote { 0 };
    juce::String instrumentName;
    juce::String filename;
    juce::AudioBuffer<float> buffer;
    double sampleRate { 44100.0 };
    bool loaded { false };
    juce::String statusMessage;
};

/**
 * Preloads WAV drum samples into memory before real-time playback starts.
 * All file I/O occurs on non-audio threads.
 */
class SampleManager
{
public:
    static constexpr size_t kInstrumentCount = 7;

    SampleManager();

    static const std::array<DrumInstrumentSpec, kInstrumentCount>& getInstrumentSpecs() noexcept;

    /** Load all configured WAV files from samplesDir into memory. */
    int loadSamples(const juce::File& samplesDir);

    /** Lookup preloaded sample by MIDI note (audio-thread safe after loading). */
    const DrumSample* getSampleForMidiNote(int midiNote) const noexcept;

    /** Normalize Phase 2/3 tom aliases (48 -> 50 High Tom, 45 -> 43 Floor Tom). */
    static int canonicalMidiNote(int midiNote) noexcept;

    const std::array<DrumSample, kInstrumentCount>& getAllSamples() const noexcept { return samples_; }
    juce::String getSummaryText() const;
    int getLoadedCount() const noexcept { return loadedCount_; }
    juce::File getSamplesDirectory() const { return samplesDirectory_; }

private:
    juce::AudioFormatManager formatManager_;
    std::array<DrumSample, kInstrumentCount> samples_;
    juce::File samplesDirectory_;
    int loadedCount_ { 0 };
};

} // namespace gesturedrum
