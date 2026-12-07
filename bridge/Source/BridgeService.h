#pragma once

#include "GestureEvent.h"
#include <juce_audio_devices/juce_audio_devices.h>
#include <juce_core/juce_core.h>
#include <juce_events/juce_events.h>
#include <juce_osc/juce_osc.h>
#include <array>
#include <atomic>
#include <mutex>
#include <vector>

namespace gesturedrum
{

struct BridgeConfig
{
    int listenPort { 9005 };
    juce::String forwardHost { "127.0.0.1" };
    int forwardOscPort { 9002 };
    juce::String midiOutNameFilter { "loopMIDI" };
    int midiChannel { 10 }; // Standard General MIDI drum channel (10)
    int noteOffDelayMs { 80 };
};

struct BridgeStats
{
    uint64_t receivedEvents { 0 };
    uint64_t forwardedOscEvents { 0 };
    uint64_t sentMidiNotes { 0 };
    uint64_t invalidMessages { 0 };
    uint64_t duplicateEvents { 0 };
    bool pythonConnected { false };
    bool midiOutConnected { false };
    juce::String midiOutDeviceName;
};

/**
 * Standalone local bridge between Python Vision (OSC/UDP) and DAW/VST3.
 * - Forwards validated events to an optional virtual MIDI port (NoteOn + NoteOff)
 *   so any DAW (FL Studio, Ableton Live, REAPER) can receive drum MIDI safely.
 * - Also forwards validated OSC packets to the VST3 plugin OSC port if enabled.
 */
class BridgeService : private juce::OSCReceiver::Listener<juce::OSCReceiver::RealtimeCallback>,
                      private juce::Timer
{
public:
    BridgeService() = default;
    ~BridgeService() override;

    bool start(const BridgeConfig& config);
    void stop();

    static juce::StringArray listMidiOutputDevices();
    bool handleIncomingOsc(const juce::OSCMessage& message);
    BridgeStats getStats() const;

private:
    struct PendingNoteOff
    {
        bool active { false };
        int channel { 10 };
        int midiNote { 0 };
        juce::int64 dueTimeMs { 0 };
    };

    void oscMessageReceived(const juce::OSCMessage& message) override;
    void timerCallback() override;

    bool parseStrike(const juce::OSCMessage& message, GestureEvent& outEvent);
    bool isDuplicateEventId(const char* eventId);
    void openMidiOutput(const juce::String& nameFilter);
    void scheduleNoteOff(int channel, int midiNote);
    void flushAllActiveNotes();

    BridgeConfig config_;
    juce::OSCReceiver receiver_;
    juce::OSCSender forwardSender_;
    bool forwardSenderConnected_ { false };
    std::unique_ptr<juce::MidiOutput> midiOutput_;
    juce::String midiDeviceName_;

    static constexpr size_t kRecentRingSize = 512;
    std::array<std::array<char, 32>, kRecentRingSize> recentIds_ {};
    size_t recentIdWriteIdx_ { 0 };

    static constexpr size_t kPendingOffCapacity = 64;
    std::array<PendingNoteOff, kPendingOffCapacity> pendingNoteOffs_ {};

    mutable std::mutex mutex_;
    juce::int64 lastPacketTimeMs_ { 0 };
    uint64_t receivedEvents_ { 0 };
    uint64_t forwardedOscEvents_ { 0 };
    uint64_t sentMidiNotes_ { 0 };
    uint64_t invalidMessages_ { 0 };
    uint64_t duplicateEvents_ { 0 };
};

} // namespace gesturedrum
