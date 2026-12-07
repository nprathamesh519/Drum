#include "AudioEngine.h"

namespace gesturedrum
{

AudioEngine::AudioEngine() = default;

AudioEngine::~AudioEngine()
{
    stopAudio();
}

int AudioEngine::loadSamples(const juce::File& samplesDir)
{
    const bool wasRunning = isAudioRunning();
    if (wasRunning)
        stopAudio();

    const int count = sampleManager_.loadSamples(samplesDir);

    if (wasRunning)
        startAudio();

    return count;
}

bool AudioEngine::startAudio(const juce::String& preferredDeviceName,
                             double preferredSampleRate,
                             int preferredBufferSize)
{
    stopAudio();
    lastError_.clear();

    const juce::String err = deviceManager_.initialiseWithDefaultDevices(0, 2);
    if (err.isNotEmpty())
    {
        lastError_ = "Audio device initialization failed: " + err;
        return false;
    }

    if (preferredDeviceName.isNotEmpty() || preferredSampleRate > 0.0 || preferredBufferSize > 0)
    {
        auto setup = deviceManager_.getAudioDeviceSetup();
        if (preferredDeviceName.isNotEmpty())
            setup.outputDeviceName = preferredDeviceName;
        if (preferredSampleRate > 0.0)
            setup.sampleRate = preferredSampleRate;
        if (preferredBufferSize > 0)
            setup.bufferSize = preferredBufferSize;

        const juce::String setupErr = deviceManager_.setAudioDeviceSetup(setup, true);
        if (setupErr.isNotEmpty())
        {
            lastError_ = "Audio configuration failed: " + setupErr;
            deviceManager_.closeAudioDevice();
            return false;
        }
    }

    if (deviceManager_.getCurrentAudioDevice() == nullptr)
    {
        lastError_ = "No audio output device is available on this system.";
        return false;
    }

    oscQueue_.reset();
    uiQueue_.reset();
    deviceManager_.addAudioCallback(this);
    audioRunning_.store(true, std::memory_order_release);
    return true;
}

void AudioEngine::stopAudio()
{
    if (audioRunning_.exchange(false, std::memory_order_acq_rel))
        deviceManager_.removeAudioCallback(this);
    deviceManager_.closeAudioDevice();
    drumSampler_.resetAllVoices();
}

bool AudioEngine::pushNetworkEvent(const GestureEvent& event) noexcept
{
    if (!event.isValid())
        return false;
    return oscQueue_.push(event);
}

bool AudioEngine::triggerTestDrum(int midiNote, int velocity) noexcept
{
    GestureEvent ev {};
    const uint64_t seq = uiTriggerSeq_.fetch_add(1, std::memory_order_relaxed) + 1;
    const juce::String idStr = "ui_test_" + juce::String(seq);
    GestureEvent::copyTruncated(ev.eventId, sizeof(ev.eventId), idStr.toRawUTF8());
    GestureEvent::copyTruncated(ev.hand, sizeof(ev.hand), "Test");
    GestureEvent::copyTruncated(ev.gestureType, sizeof(ev.gestureType), "ui_test");
    ev.midiNote = juce::jlimit(0, 127, midiNote);
    ev.velocity = juce::jlimit(1, 127, velocity);
    ev.confidence = 1.0f;
    ev.isTestTrigger = true;
    return uiQueue_.push(ev);
}

void AudioEngine::setMasterVolume(float volume) noexcept
{
    masterVolume_.store(juce::jlimit(0.0f, 1.5f, volume), std::memory_order_relaxed);
}

juce::String AudioEngine::getCurrentDeviceName() const
{
    if (auto* device = deviceManager_.getCurrentAudioDevice())
        return device->getName() + " (" + device->getTypeName() + ")";
    return "None";
}

void AudioEngine::audioDeviceAboutToStart(juce::AudioIODevice* device)
{
    const double sr = device != nullptr ? device->getCurrentSampleRate() : 44100.0;
    const int bs = device != nullptr ? device->getCurrentBufferSizeSamples() : 512;
    currentSampleRate_.store(sr, std::memory_order_relaxed);
    currentBufferSize_.store(bs, std::memory_order_relaxed);
    drumSampler_.prepare(sr, &sampleManager_);
}

void AudioEngine::audioDeviceStopped()
{
    drumSampler_.resetAllVoices();
    audioRunning_.store(false, std::memory_order_release);
}

void AudioEngine::audioDeviceIOCallbackWithContext(const float* const* /*inputChannelData*/,
                                                   int /*numInputChannels*/,
                                                   float* const* outputChannelData,
                                                   int numOutputChannels,
                                                   int numSamples,
                                                   const juce::AudioIODeviceCallbackContext& /*context*/)
{
    // Real-time audio thread: NO locks, NO allocations, NO I/O, NO logging.
    GestureEvent ev;
    while (oscQueue_.pop(ev))
    {
        if (drumSampler_.triggerNote(ev.midiNote, ev.velocity))
            playedEvents_.fetch_add(1, std::memory_order_relaxed);
    }
    while (uiQueue_.pop(ev))
    {
        if (drumSampler_.triggerNote(ev.midiNote, ev.velocity))
            playedEvents_.fetch_add(1, std::memory_order_relaxed);
    }

    const float volume = masterVolume_.load(std::memory_order_relaxed);
    drumSampler_.renderNextBlock(outputChannelData, numOutputChannels, numSamples, volume);
}

} // namespace gesturedrum
