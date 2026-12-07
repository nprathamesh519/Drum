#pragma once

#include "GestureEvent.h"
#include "LockFreeQueue.h"
#include <juce_osc/juce_osc.h>
#include <array>
#include <atomic>
#include <mutex>

namespace gesturedrum
{

/**
 * Non-audio OSC receiver + wait-free SPSC queue bridge for the VST3 plugin.
 * Handles invalid messages, duplicates, and port contention safely without
 * ever executing network calls inside processBlock().
 */
class GestureEventProcessor : private juce::OSCReceiver::Listener<juce::OSCReceiver::RealtimeCallback>
{
public:
    static constexpr size_t kQueueCapacity = 256;

    GestureEventProcessor();
    ~GestureEventProcessor() override;

    bool startListening(int port = 9002);
    void stopListening();

    bool handleOscMessage(const juce::OSCMessage& message);
    bool pushTestEvent(int midiNote, int velocity) noexcept;

    /** Audio-thread safe pop from OSC SPSC queue. */
    bool popNetworkEvent(GestureEvent& outEvent) noexcept { return oscQueue_.pop(outEvent); }

    /** Audio-thread safe pop from UI test SPSC queue. */
    bool popUiEvent(GestureEvent& outEvent) noexcept { return uiQueue_.pop(outEvent); }

    bool isListening() const noexcept { return listening_.load(std::memory_order_relaxed); }
    bool isConnected() const noexcept;
    int getPort() const noexcept { return port_.load(std::memory_order_relaxed); }
    uint64_t getOverflowCount() const noexcept
    {
        return oscQueue_.getOverflowCount() + uiQueue_.getOverflowCount();
    }
    juce::String getLastError() const;

private:
    void oscMessageReceived(const juce::OSCMessage& message) override;
    bool parseStrike(const juce::OSCMessage& message, GestureEvent& outEvent);
    bool isDuplicateEventId(const char* eventId);

    juce::OSCReceiver oscReceiver_;
    LockFreeQueue<GestureEvent, kQueueCapacity> oscQueue_;
    LockFreeQueue<GestureEvent, kQueueCapacity> uiQueue_;

    std::atomic<bool> listening_ { false };
    std::atomic<int> port_ { 9002 };
    std::atomic<juce::int64> lastPacketMs_ { 0 };
    std::atomic<uint64_t> uiSeq_ { 0 };

    static constexpr size_t kRecentRing = 512;
    std::array<std::array<char, 32>, kRecentRing> recentIds_ {};
    size_t recentWriteIdx_ { 0 };

    mutable std::mutex statusMutex_;
    juce::String lastError_;
};

} // namespace gesturedrum
