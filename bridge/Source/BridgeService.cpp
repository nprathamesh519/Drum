#include "BridgeService.h"
#include <cmath>
#include <cstring>

namespace gesturedrum
{

BridgeService::~BridgeService()
{
    stop();
}

juce::StringArray BridgeService::listMidiOutputDevices()
{
    juce::StringArray names;
    for (const auto& dev : juce::MidiOutput::getAvailableDevices())
        names.add(dev.name);
    return names;
}

void BridgeService::openMidiOutput(const juce::String& nameFilter)
{
    midiOutput_.reset();
    midiDeviceName_.clear();

    const auto devices = juce::MidiOutput::getAvailableDevices();
    for (const auto& dev : devices)
    {
        if (nameFilter.isEmpty() || dev.name.containsIgnoreCase(nameFilter))
        {
            midiOutput_ = juce::MidiOutput::openDevice(dev.identifier);
            if (midiOutput_ != nullptr)
            {
                midiDeviceName_ = dev.name;
                break;
            }
        }
    }
}

bool BridgeService::start(const BridgeConfig& config)
{
    stop();
    config_ = config;

    if (!receiver_.connect(config_.listenPort))
        return false;

    receiver_.addListener(this);

    if (config_.forwardOscPort > 0)
        forwardSenderConnected_ = forwardSender_.connect(config_.forwardHost, config_.forwardOscPort);

    openMidiOutput(config_.midiOutNameFilter);
    startTimerHz(100); // Polls scheduled NoteOff events every 10ms
    return true;
}

void BridgeService::stop()
{
    stopTimer();
    flushAllActiveNotes();
    receiver_.removeListener(this);
    receiver_.disconnect();
    if (forwardSenderConnected_)
    {
        forwardSender_.disconnect();
        forwardSenderConnected_ = false;
    }
    midiOutput_.reset();
}

bool BridgeService::isDuplicateEventId(const char* eventId)
{
    if (eventId == nullptr || eventId[0] == '\0')
        return true;

    for (const auto& existing : recentIds_)
    {
        if (existing[0] != '\0' && std::strncmp(existing.data(), eventId, 32) == 0)
            return true;
    }
    GestureEvent::copyTruncated(recentIds_[recentIdWriteIdx_].data(), 32, eventId);
    recentIdWriteIdx_ = (recentIdWriteIdx_ + 1) % kRecentRingSize;
    return false;
}

bool BridgeService::parseStrike(const juce::OSCMessage& message, GestureEvent& outEvent)
{
    if (message.size() < 9)
        return false;
    if (!message[0].isString() || !message[2].isString() || !message[3].isString()
        || !message[4].isString() || !message[5].isString())
        return false;

    double ts = 0.0;
    if (message[1].isFloat32())
        ts = message[1].getFloat32();
    else if (message[1].isString())
        ts = message[1].getString().getDoubleValue();
    else
        return false;

    const int32_t midiNote = message[6].isInt32() ? message[6].getInt32() : -1;
    const int32_t velocity = message[7].isInt32() ? message[7].getInt32() : -1;
    const float conf = message[8].isFloat32() ? message[8].getFloat32() : -1.0f;

    GestureEvent::copyTruncated(outEvent.eventId, sizeof(outEvent.eventId), message[0].getString().toRawUTF8());
    outEvent.timestamp = ts;
    GestureEvent::copyTruncated(outEvent.hand, sizeof(outEvent.hand), message[2].getString().toRawUTF8());
    GestureEvent::copyTruncated(outEvent.gestureType, sizeof(outEvent.gestureType), message[3].getString().toRawUTF8());
    GestureEvent::copyTruncated(outEvent.instrument, sizeof(outEvent.instrument), message[4].getString().toRawUTF8());
    GestureEvent::copyTruncated(outEvent.zoneId, sizeof(outEvent.zoneId), message[5].getString().toRawUTF8());
    outEvent.midiNote = midiNote;
    outEvent.velocity = velocity;
    outEvent.confidence = conf;
    return outEvent.isValid();
}

void BridgeService::scheduleNoteOff(int channel, int midiNote)
{
    const juce::int64 dueMs = juce::Time::currentTimeMillis() + config_.noteOffDelayMs;
    for (auto& slot : pendingNoteOffs_)
    {
        if (!slot.active || (slot.channel == channel && slot.midiNote == midiNote))
        {
            slot.active = true;
            slot.channel = channel;
            slot.midiNote = midiNote;
            slot.dueTimeMs = dueMs;
            return;
        }
    }
}

void BridgeService::flushAllActiveNotes()
{
    std::lock_guard<std::mutex> lock(mutex_);
    if (midiOutput_ == nullptr)
        return;
    for (auto& slot : pendingNoteOffs_)
    {
        if (slot.active)
        {
            midiOutput_->sendMessageNow(juce::MidiMessage::noteOff(slot.channel, slot.midiNote));
            slot.active = false;
        }
    }
}

void BridgeService::timerCallback()
{
    const juce::int64 nowMs = juce::Time::currentTimeMillis();
    std::lock_guard<std::mutex> lock(mutex_);
    if (midiOutput_ == nullptr)
        return;
    for (auto& slot : pendingNoteOffs_)
    {
        if (slot.active && nowMs >= slot.dueTimeMs)
        {
            midiOutput_->sendMessageNow(juce::MidiMessage::noteOff(slot.channel, slot.midiNote));
            slot.active = false;
        }
    }
}

bool BridgeService::handleIncomingOsc(const juce::OSCMessage& message)
{
    const juce::String addr = message.getAddressPattern().toString();
    if (addr == "/gesturedrum/ping")
    {
        std::lock_guard<std::mutex> lock(mutex_);
        lastPacketTimeMs_ = juce::Time::currentTimeMillis();
        if (forwardSenderConnected_)
            forwardSender_.send(message);
        return true;
    }

    if (addr != "/gesturedrum/strike")
        return false;

    GestureEvent ev {};
    if (!parseStrike(message, ev))
    {
        std::lock_guard<std::mutex> lock(mutex_);
        ++invalidMessages_;
        return false;
    }

    std::lock_guard<std::mutex> lock(mutex_);
    lastPacketTimeMs_ = juce::Time::currentTimeMillis();

    if (isDuplicateEventId(ev.eventId))
    {
        ++duplicateEvents_;
        return false;
    }

    ++receivedEvents_;

    if (midiOutput_ != nullptr)
    {
        const auto noteOn = juce::MidiMessage::noteOn(
            config_.midiChannel,
            ev.midiNote,
            static_cast<juce::uint8>(juce::jlimit(1, 127, ev.velocity)));
        midiOutput_->sendMessageNow(noteOn);
        scheduleNoteOff(config_.midiChannel, ev.midiNote);
        ++sentMidiNotes_;
    }

    if (forwardSenderConnected_)
    {
        if (forwardSender_.send(message))
            ++forwardedOscEvents_;
    }

    return true;
}

void BridgeService::oscMessageReceived(const juce::OSCMessage& message)
{
    handleIncomingOsc(message);
}

BridgeStats BridgeService::getStats() const
{
    std::lock_guard<std::mutex> lock(mutex_);
    BridgeStats s;
    s.receivedEvents = receivedEvents_;
    s.forwardedOscEvents = forwardedOscEvents_;
    s.sentMidiNotes = sentMidiNotes_;
    s.invalidMessages = invalidMessages_;
    s.duplicateEvents = duplicateEvents_;
    s.pythonConnected = lastPacketTimeMs_ > 0 && (juce::Time::currentTimeMillis() - lastPacketTimeMs_) < 10000;
    s.midiOutConnected = (midiOutput_ != nullptr);
    s.midiOutDeviceName = midiDeviceName_;
    return s;
}

} // namespace gesturedrum
