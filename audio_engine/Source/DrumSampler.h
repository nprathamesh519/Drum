#pragma once

#include "SampleManager.h"
#include <array>
#include <atomic>
#include <cstdint>

namespace gesturedrum
{

struct VelocityCurveConfig
{
    float minGain { 0.12f };
    float maxGain { 1.00f };
    float curveExponent { 1.35f };
};

/**
 * Polyphonic, allocation-free drum sampler designed for real-time audio callbacks.
 */
class DrumSampler
{
public:
    static constexpr size_t kMaxVoices = 32;

    DrumSampler() = default;

    void prepare(double outputSampleRate, const SampleManager* sampleManager) noexcept;
    void resetAllVoices() noexcept;

    /** Trigger a drum sample with velocity [1..127]. Audio-thread safe. */
    bool triggerNote(int midiNote,
                     int velocity,
                     float instrumentGain = 1.0f,
                     float velocitySensitivity = 1.0f) noexcept;

    /** Render active voices into output buffer with gain scaling and soft clipping. */
    void renderNextBlock(float* const* outputChannelData,
                         int numChannels,
                         int numSamples,
                         float masterVolume) noexcept;

    void setVelocityCurve(const VelocityCurveConfig& config) noexcept;
    VelocityCurveConfig getVelocityCurve() const noexcept { return velocityCurve_; }

    float computeVelocityGain(int velocity, float velocitySensitivity = 1.0f) const noexcept;
    int getActiveVoiceCount() const noexcept;

private:
    struct Voice
    {
        bool active { false };
        const DrumSample* sample { nullptr };
        double position { 0.0 };
        double increment { 1.0 };
        float gain { 1.0f };
        uint64_t age { 0 };
    };

    std::array<Voice, kMaxVoices> voices_ {};
    const SampleManager* sampleManager_ { nullptr };
    double outputSampleRate_ { 44100.0 };
    uint64_t triggerCounter_ { 0 };
    VelocityCurveConfig velocityCurve_ {};
};

} // namespace gesturedrum
