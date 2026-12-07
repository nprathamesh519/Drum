#pragma once

#include "AudioEngine.h"
#include "GestureEvent.h"
#include <juce_osc/juce_osc.h>
#include <array>
#include <atomic>
#include <mutex>

namespace gesturedrum
{

struct ReceiverTelemetry
{
    bool listening { false };
    bool pythonConnected { false };
    int port { 9005 };
    uint64_t receivedEvents { 0 };
    uint64_t invalidMessages { 0 };
    uint64_t duplicateEvents { 0 };
    juce::String lastInstrument { "-" };
    int lastMidiNote { 0 };
    int lastVelocity { 0 };
    juce::String lastError;
};

/**
 * Dedicated non-audio OSC/UDP receiver that parses and validates Python
 * GestureEvents and transfers them into AudioEngine's lock-free SPSC queue.
 */
class GestureReceiver : private juce::OSCReceiver::Listener<juce::OSCReceiver::RealtimeCallback>
{
public:
    explicit GestureReceiver(AudioEngine& audioEngine);
    ~GestureReceiver() override;

    bool startListening(int port = 9005);
    void stopListening();

    /** Parse and validate an incoming OSC message (exposed for unit tests). */
    bool handleOscMessage(const juce::OSCMessage& message);

    ReceiverTelemetry getTelemetry() const;

private:
    void oscMessageReceived(const juce::OSCMessage& message) override;
    bool parseStrikeMessage(const juce::OSCMessage& message, GestureEvent& outEvent);
    bool parseJsonMessage(const juce::OSCMessage& message, GestureEvent& outEvent);
    bool isDuplicateEventId(const char* eventId);

    static bool extractFloat(const juce::OSCArgument& arg, double& outValue) noexcept;
    static bool extractInt(const juce::OSCArgument& arg, int32_t& outValue) noexcept;

    AudioEngine& audioEngine_;
    juce::OSCReceiver oscReceiver_;

    static constexpr size_t kRecentIdRingSize = 512;
    std::array<std::array<char, 32>, kRecentIdRingSize> recentIds_ {};
    size_t recentIdWriteIndex_ { 0 };

    mutable std::mutex telemetryMutex_;
    bool listening_ { false };
    int port_ { 9005 };
    juce::int64 lastPacketTimeMs_ { 0 };
    uint64_t receivedEvents_ { 0 };
    uint64_t invalidMessages_ { 0 };
    uint64_t duplicateEvents_ { 0 };
    juce::String lastInstrument_ { "-" };
    int lastMidiNote_ { 0 };
    int lastVelocity_ { 0 };
    juce::String lastError_;
};

} // namespace gesturedrum
