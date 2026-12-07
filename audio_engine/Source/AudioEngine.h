#pragma once

#include "DrumSampler.h"
#include "GestureEvent.h"
#include "LockFreeQueue.h"
#include "SampleManager.h"
#include <juce_audio_devices/juce_audio_devices.h>
#include <atomic>

namespace gesturedrum
{

/**
 * Coordinates JUCE audio device initialization, sample preloading,
 * dual wait-free SPSC queues (OSC thread + UI thread), and real-time playback.
 */
class AudioEngine : public juce::AudioIODeviceCallback
{
public:
    static constexpr size_t kQueueCapacity = 256;

    AudioEngine();
    ~AudioEngine() override;

    /** Load WAV drum samples from samplesDir before audio starts. */
    int loadSamples(const juce::File& samplesDir);

    /** Initialize and start the selected or default audio output device. */
    bool startAudio(const juce::String& preferredDeviceName = {},
                    double preferredSampleRate = 0.0,
                    int preferredBufferSize = 0);

    /** Stop audio playback and reset voices safely. */
    void stopAudio();

    bool isAudioRunning() const noexcept { return audioRunning_.load(std::memory_order_acquire); }

    /** Producer (OSC network thread): enqueue a validated gesture event. */
    bool pushNetworkEvent(const GestureEvent& event) noexcept;

    /** Producer (UI thread): trigger a drum test hit safely without locks. */
    bool triggerTestDrum(int midiNote, int velocity = 105) noexcept;

    void setMasterVolume(float volume) noexcept;
    float getMasterVolume() const noexcept { return masterVolume_.load(std::memory_order_relaxed); }

    juce::AudioDeviceManager& getDeviceManager() noexcept { return deviceManager_; }
    const SampleManager& getSampleManager() const noexcept { return sampleManager_; }
    DrumSampler& getDrumSampler() noexcept { return drumSampler_; }

    juce::String getCurrentDeviceName() const;
    double getCurrentSampleRate() const noexcept { return currentSampleRate_.load(std::memory_order_relaxed); }
    int getCurrentBufferSize() const noexcept { return currentBufferSize_.load(std::memory_order_relaxed); }
    juce::String getLastError() const { return lastError_; }

    uint64_t getPlayedEventCount() const noexcept { return playedEvents_.load(std::memory_order_relaxed); }
    uint64_t getQueueOverflowCount() const noexcept
    {
        return oscQueue_.getOverflowCount() + uiQueue_.getOverflowCount();
    }

    // juce::AudioIODeviceCallback
    void audioDeviceIOCallbackWithContext(const float* const* inputChannelData,
                                          int numInputChannels,
                                          float* const* outputChannelData,
                                          int numOutputChannels,
                                          int numSamples,
                                          const juce::AudioIODeviceCallbackContext& context) override;
    void audioDeviceAboutToStart(juce::AudioIODevice* device) override;
    void audioDeviceStopped() override;

private:
    juce::AudioDeviceManager deviceManager_;
    SampleManager sampleManager_;
    DrumSampler drumSampler_;

    LockFreeQueue<GestureEvent, kQueueCapacity> oscQueue_;
    LockFreeQueue<GestureEvent, kQueueCapacity> uiQueue_;

    std::atomic<float> masterVolume_ { 0.85f };
    std::atomic<bool> audioRunning_ { false };
    std::atomic<double> currentSampleRate_ { 44100.0 };
    std::atomic<int> currentBufferSize_ { 512 };
    std::atomic<uint64_t> playedEvents_ { 0 };
    std::atomic<uint64_t> uiTriggerSeq_ { 0 };

    juce::String lastError_;
};

} // namespace gesturedrum
