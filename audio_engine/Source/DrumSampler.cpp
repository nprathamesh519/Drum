#include "DrumSampler.h"
#include <algorithm>
#include <cmath>

namespace gesturedrum
{

void DrumSampler::prepare(double outputSampleRate, const SampleManager* sampleManager) noexcept
{
    outputSampleRate_ = outputSampleRate > 0.0 ? outputSampleRate : 44100.0;
    sampleManager_ = sampleManager;
    resetAllVoices();
}

void DrumSampler::resetAllVoices() noexcept
{
    for (auto& voice : voices_)
    {
        voice.active = false;
        voice.sample = nullptr;
        voice.position = 0.0;
        voice.increment = 1.0;
        voice.gain = 0.0f;
        voice.age = 0;
    }
}

void DrumSampler::setVelocityCurve(const VelocityCurveConfig& config) noexcept
{
    velocityCurve_.minGain = std::clamp(config.minGain, 0.0f, 1.0f);
    velocityCurve_.maxGain = std::clamp(config.maxGain, velocityCurve_.minGain, 1.0f);
    velocityCurve_.curveExponent = std::max(0.1f, config.curveExponent);
}

float DrumSampler::computeVelocityGain(int velocity, float velocitySensitivity) const noexcept
{
    const int clampedVel = std::clamp(velocity, 1, 127);
    const float norm = static_cast<float>(clampedVel - 1) / 126.0f;
    const float effectiveExp = velocityCurve_.curveExponent / std::clamp(velocitySensitivity, 0.1f, 2.5f);
    const float shaped = std::pow(norm, effectiveExp);
    return velocityCurve_.minGain + shaped * (velocityCurve_.maxGain - velocityCurve_.minGain);
}

bool DrumSampler::triggerNote(int midiNote,
                              int velocity,
                              float instrumentGain,
                              float velocitySensitivity) noexcept
{
    if (sampleManager_ == nullptr)
        return false;

    const DrumSample* sample = sampleManager_->getSampleForMidiNote(midiNote);
    if (sample == nullptr || !sample->loaded || sample->buffer.getNumSamples() <= 0)
        return false;

    Voice* chosen = nullptr;
    uint64_t oldestAge = UINT64_MAX;
    Voice* oldestVoice = &voices_[0];

    for (auto& voice : voices_)
    {
        if (!voice.active)
        {
            chosen = &voice;
            break;
        }
        if (voice.age < oldestAge)
        {
            oldestAge = voice.age;
            oldestVoice = &voice;
        }
    }

    if (chosen == nullptr)
        chosen = oldestVoice;

    chosen->active = true;
    chosen->sample = sample;
    chosen->position = 0.0;
    chosen->increment = sample->sampleRate / outputSampleRate_;
    chosen->gain = computeVelocityGain(velocity, velocitySensitivity) * std::clamp(instrumentGain, 0.0f, 2.0f);
    chosen->age = ++triggerCounter_;
    return true;
}

void DrumSampler::renderNextBlock(float* const* outputChannelData,
                                  int numChannels,
                                  int numSamples,
                                  float masterVolume) noexcept
{
    if (outputChannelData == nullptr || numChannels <= 0 || numSamples <= 0)
        return;

    const float clampedMaster = std::clamp(masterVolume, 0.0f, 1.5f);

    for (int ch = 0; ch < numChannels; ++ch)
    {
        if (outputChannelData[ch] != nullptr)
            std::fill_n(outputChannelData[ch], numSamples, 0.0f);
    }

    for (auto& voice : voices_)
    {
        if (!voice.active || voice.sample == nullptr)
            continue;

        const auto& src = voice.sample->buffer;
        const int srcSamples = src.getNumSamples();
        const int srcChannels = src.getNumChannels();
        const float voiceGain = voice.gain * clampedMaster;

        for (int i = 0; i < numSamples; ++i)
        {
            const int idx0 = static_cast<int>(voice.position);
            if (idx0 >= srcSamples)
            {
                voice.active = false;
                break;
            }

            const int idx1 = std::min(idx0 + 1, srcSamples - 1);
            const float frac = static_cast<float>(voice.position - static_cast<double>(idx0));

            for (int ch = 0; ch < numChannels; ++ch)
            {
                if (outputChannelData[ch] == nullptr)
                    continue;
                const int srcCh = std::min(ch, srcChannels - 1);
                const float* chData = src.getReadPointer(srcCh);
                const float s0 = chData[idx0];
                const float s1 = chData[idx1];
                const float interp = s0 + frac * (s1 - s0);
                outputChannelData[ch][i] += interp * voiceGain;
            }

            voice.position += voice.increment;
            if (voice.position >= static_cast<double>(srcSamples))
            {
                voice.active = false;
                break;
            }
        }
    }

    // Soft clipping prevents harsh digital distortion during rapid polyphonic hits.
    for (int ch = 0; ch < numChannels; ++ch)
    {
        float* out = outputChannelData[ch];
        if (out == nullptr)
            continue;
        for (int i = 0; i < numSamples; ++i)
            out[i] = std::tanh(out[i]);
    }
}

int DrumSampler::getActiveVoiceCount() const noexcept
{
    int count = 0;
    for (const auto& voice : voices_)
    {
        if (voice.active)
            ++count;
    }
    return count;
}

} // namespace gesturedrum
