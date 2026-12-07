#pragma once

#include "DrumSampler.h"
#include "PluginParameters.h"
#include <juce_audio_basics/juce_audio_basics.h>
#include <array>
#include <cstdint>

namespace gesturedrum
{

struct MidiMappingTable
{
    int kickNote { 36 };
    int snareNote { 38 };
    int hihatNote { 42 };
    int crashNote { 49 };
    int highTomNote { 50 };
    int rideNote { 51 };
    int floorTomNote { 43 };
};

struct TriggerFeedback
{
    bool triggered { false };
    int midiNote { 0 };
    int velocity { 0 };
};

/**
 * Real-time safe MIDI input/output handler.
 * - Maps configurable MIDI note numbers to canonical DrumSampler notes.
 * - Tracks active notes and schedules sample-accurate NoteOffs for outgoing
 *   gesture-to-MIDI events to prevent stuck MIDI notes.
 */
class MidiEventHandler
{
public:
    static constexpr size_t kMaxPendingNoteOffs = 64;

    void prepare(double sampleRate) noexcept;
    void reset() noexcept;

    void setMapping(const MidiMappingTable& mapping) noexcept { mapping_ = mapping; }
    MidiMappingTable getMapping() const noexcept { return mapping_; }

    /** Resolve incoming/configured note to canonical SampleManager note, or -1. */
    int resolveCanonicalNote(int incomingMidiNote) const noexcept;

    /** Process incoming DAW MIDI events for this audio block. */
    TriggerFeedback processIncomingMidi(juce::MidiBuffer& midiMessages,
                                        DrumSampler& sampler,
                                        const ParameterPointers& params,
                                        bool midiInputEnabled) noexcept;

    /** Emit outgoing MIDI NoteOn for a gesture/test hit and schedule NoteOff. */
    void emitGestureMidiNoteOn(juce::MidiBuffer& outMidi,
                               int midiNote,
                               int velocity,
                               int sampleOffset = 0,
                               int midiChannel = 10) noexcept;

    /** Advance sample clock and write scheduled NoteOff events into outMidi. */
    void processScheduledNoteOffs(juce::MidiBuffer& outMidi, int numSamples) noexcept;

    int getActiveNoteCount() const noexcept;

private:
    struct PendingNoteOff
    {
        bool active { false };
        int channel { 10 };
        int note { 0 };
        int64_t remainingSamples { 0 };
    };

    MidiMappingTable mapping_ {};
    double sampleRate_ { 44100.0 };
    std::array<bool, 128> activeNotes_ {};
    std::array<PendingNoteOff, kMaxPendingNoteOffs> pendingOffs_ {};
};

} // namespace gesturedrum
