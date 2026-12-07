#include "SampleManager.h"

namespace gesturedrum
{

namespace
{
const std::array<DrumInstrumentSpec, SampleManager::kInstrumentCount> kSpecs {{
    { 36, "Kick",          "kick.wav" },
    { 38, "Snare",         "snare.wav" },
    { 42, "Closed Hi-Hat", "hihat.wav" },
    { 49, "Crash",         "crash.wav" },
    { 50, "High Tom",      "high_tom.wav" },
    { 51, "Ride",          "ride.wav" },
    { 43, "Floor Tom",     "floor_tom.wav" }
}};
} // namespace

SampleManager::SampleManager()
{
    formatManager_.registerBasicFormats();
    for (size_t i = 0; i < kInstrumentCount; ++i)
    {
        samples_[i].midiNote = kSpecs[i].midiNote;
        samples_[i].instrumentName = kSpecs[i].name;
        samples_[i].filename = kSpecs[i].filename;
        samples_[i].statusMessage = "Not loaded";
    }
}

const std::array<DrumInstrumentSpec, SampleManager::kInstrumentCount>& SampleManager::getInstrumentSpecs() noexcept
{
    return kSpecs;
}

int SampleManager::canonicalMidiNote(int midiNote) noexcept
{
    if (midiNote == 48)
        return 50; // Phase 2/3 High Tom alias
    if (midiNote == 45)
        return 43; // Phase 2/3 Low/Floor Tom alias
    return midiNote;
}

int SampleManager::loadSamples(const juce::File& samplesDir)
{
    samplesDirectory_ = samplesDir;
    loadedCount_ = 0;

    for (size_t i = 0; i < kInstrumentCount; ++i)
    {
        auto& slot = samples_[i];
        slot.midiNote = kSpecs[i].midiNote;
        slot.instrumentName = kSpecs[i].name;
        slot.filename = kSpecs[i].filename;
        slot.loaded = false;
        slot.buffer.setSize(0, 0);
        slot.sampleRate = 44100.0;

        const juce::File wavFile = samplesDir.getChildFile(kSpecs[i].filename);
        if (!wavFile.existsAsFile())
        {
            slot.statusMessage = "Missing: " + juce::String(kSpecs[i].filename);
            continue;
        }

        std::unique_ptr<juce::AudioFormatReader> reader(
            formatManager_.createReaderFor(wavFile));
        if (reader == nullptr)
        {
            slot.statusMessage = "Invalid/unreadable WAV: " + juce::String(kSpecs[i].filename);
            continue;
        }

        if (reader->lengthInSamples <= 0 || reader->numChannels <= 0 || reader->sampleRate <= 0.0)
        {
            slot.statusMessage = "Empty or corrupt WAV: " + juce::String(kSpecs[i].filename);
            continue;
        }

        const int numSamples = static_cast<int>(juce::jmin<juce::int64>(reader->lengthInSamples, 4800000));
        const int numChannels = static_cast<int>(juce::jmin<unsigned int>(reader->numChannels, 2));

        juce::AudioBuffer<float> tempBuffer(numChannels, numSamples);
        if (!reader->read(&tempBuffer, 0, numSamples, 0, true, numChannels > 1))
        {
            slot.statusMessage = "Failed decoding WAV: " + juce::String(kSpecs[i].filename);
            continue;
        }

        slot.buffer = std::move(tempBuffer);
        slot.sampleRate = reader->sampleRate;
        slot.loaded = true;
        slot.statusMessage = "Loaded (" + juce::String(slot.sampleRate, 0) + " Hz)";
        ++loadedCount_;
    }

    return loadedCount_;
}

const DrumSample* SampleManager::getSampleForMidiNote(int midiNote) const noexcept
{
    const int canonical = canonicalMidiNote(midiNote);
    for (const auto& sample : samples_)
    {
        if (sample.midiNote == canonical)
            return sample.loaded ? &sample : nullptr;
    }
    return nullptr;
}

juce::String SampleManager::getSummaryText() const
{
    return juce::String(loadedCount_) + "/" + juce::String(static_cast<int>(kInstrumentCount))
        + " WAV samples loaded";
}

} // namespace gesturedrum
