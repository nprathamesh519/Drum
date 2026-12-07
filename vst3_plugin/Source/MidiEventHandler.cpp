#include "MidiEventHandler.h"
#include "SampleManager.h"
#include <algorithm>

namespace gesturedrum
{

void MidiEventHandler::prepare(double sampleRate) noexcept
{
    sampleRate_ = sampleRate > 0.0 ? sampleRate : 44100.0;
    reset();
}

void MidiEventHandler::reset() noexcept
{
    activeNotes_.fill(false);
    for (auto& slot : pendingOffs_)
        slot.active = false;
}

int MidiEventHandler::resolveCanonicalNote(int incomingMidiNote) const noexcept
{
    if (incomingMidiNote < 0 || incomingMidiNote > 127)
        return -1;

    if (incomingMidiNote == mapping_.kickNote)     return 36;
    if (incomingMidiNote == mapping_.snareNote)    return 38;
    if (incomingMidiNote == mapping_.hihatNote)    return 42;
    if (incomingMidiNote == mapping_.crashNote)    return 49;
    if (incomingMidiNote == mapping_.highTomNote || incomingMidiNote == 48) return 50;
    if (incomingMidiNote == mapping_.rideNote)     return 51;
    if (incomingMidiNote == mapping_.floorTomNote || incomingMidiNote == 45) return 43;

    return SampleManager::canonicalMidiNote(incomingMidiNote);
}

TriggerFeedback MidiEventHandler::processIncomingMidi(juce::MidiBuffer& midiMessages,
                                                      DrumSampler& sampler,
                                                      const ParameterPointers& params,
                                                      bool midiInputEnabled) noexcept
{
    TriggerFeedback feedback {};
    const float velSens = params.velocitySensitivity != nullptr
        ? params.velocitySensitivity->load(std::memory_order_relaxed)
        : 1.0f;

    for (const auto metadata : midiMessages)
    {
        const auto msg = metadata.getMessage();
        if (msg.isAllNotesOff() || msg.isAllSoundOff())
        {
            activeNotes_.fill(false);
            continue;
        }

        const int note = msg.getNoteNumber();
        if (note < 0 || note > 127)
            continue;

        if (msg.isNoteOn() && msg.getVelocity() > 0)
        {
            activeNotes_[static_cast<size_t>(note)] = true;
            if (!midiInputEnabled)
                continue;

            const int canonical = resolveCanonicalNote(note);
            const int vel = std::clamp(static_cast<int>(msg.getVelocity()), 1, 127);
            const float instGain = PluginParameters::getInstrumentGainForMidiNote(params, canonical);

            if (sampler.triggerNote(canonical, vel, instGain, velSens))
            {
                feedback.triggered = true;
                feedback.midiNote = canonical;
                feedback.velocity = vel;
            }
        }
        else if (msg.isNoteOff() || (msg.isNoteOn() && msg.getVelocity() == 0))
        {
            // Clear active-note state without truncating one-shot drum sample decay.
            activeNotes_[static_cast<size_t>(note)] = false;
        }
    }

    return feedback;
}

void MidiEventHandler::emitGestureMidiNoteOn(juce::MidiBuffer& outMidi,
                                             int midiNote,
                                             int velocity,
                                             int sampleOffset,
                                             int midiChannel) noexcept
{
    const int clampedNote = std::clamp(midiNote, 0, 127);
    const int clampedVel = std::clamp(velocity, 1, 127);
    const int ch = std::clamp(midiChannel, 1, 16);

    // Prevent stuck notes if re-triggering a note that is still marked active.
    if (activeNotes_[static_cast<size_t>(clampedNote)])
        outMidi.addEvent(juce::MidiMessage::noteOff(ch, clampedNote), sampleOffset);

    outMidi.addEvent(
        juce::MidiMessage::noteOn(ch, clampedNote, static_cast<juce::uint8>(clampedVel)),
        sampleOffset);
    activeNotes_[static_cast<size_t>(clampedNote)] = true;

    const int64_t gateSamples = static_cast<int64_t>(0.08 * sampleRate_);
    for (auto& slot : pendingOffs_)
    {
        if (!slot.active || (slot.channel == ch && slot.note == clampedNote))
        {
            slot.active = true;
            slot.channel = ch;
            slot.note = clampedNote;
            slot.remainingSamples = std::max<int64_t>(1, gateSamples);
            return;
        }
    }
}

void MidiEventHandler::processScheduledNoteOffs(juce::MidiBuffer& outMidi,
                                                int numSamples) noexcept
{
    for (auto& slot : pendingOffs_)
    {
        if (!slot.active)
            continue;

        if (slot.remainingSamples < numSamples)
        {
            const int offset = std::clamp(static_cast<int>(slot.remainingSamples), 0, std::max(0, numSamples - 1));
            outMidi.addEvent(juce::MidiMessage::noteOff(slot.channel, slot.note), offset);
            activeNotes_[static_cast<size_t>(slot.note)] = false;
            slot.active = false;
        }
        else
        {
            slot.remainingSamples -= numSamples;
        }
    }
}

int MidiEventHandler::getActiveNoteCount() const noexcept
{
    int count = 0;
    for (bool active : activeNotes_)
    {
        if (active)
            ++count;
    }
    return count;
}

} // namespace gesturedrum
