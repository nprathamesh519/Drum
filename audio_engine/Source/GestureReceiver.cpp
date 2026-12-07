#include "GestureReceiver.h"
#include <cstring>

namespace gesturedrum
{

GestureReceiver::GestureReceiver(AudioEngine& audioEngine)
    : audioEngine_(audioEngine)
{
    oscReceiver_.addListener(this);
}

GestureReceiver::~GestureReceiver()
{
    stopListening();
    oscReceiver_.removeListener(this);
}

bool GestureReceiver::startListening(int port)
{
    stopListening();
    if (port < 1 || port > 65535)
    {
        std::lock_guard<std::mutex> lock(telemetryMutex_);
        lastError_ = "Invalid OSC UDP port: " + juce::String(port);
        return false;
    }

    if (!oscReceiver_.connect(port))
    {
        std::lock_guard<std::mutex> lock(telemetryMutex_);
        listening_ = false;
        lastError_ = "Failed binding OSC UDP port " + juce::String(port);
        return false;
    }

    std::lock_guard<std::mutex> lock(telemetryMutex_);
    listening_ = true;
    port_ = port;
    lastError_.clear();
    return true;
}

void GestureReceiver::stopListening()
{
    oscReceiver_.disconnect();
    std::lock_guard<std::mutex> lock(telemetryMutex_);
    listening_ = false;
}

bool GestureReceiver::extractFloat(const juce::OSCArgument& arg, double& outValue) noexcept
{
    if (arg.isFloat32())
    {
        outValue = static_cast<double>(arg.getFloat32());
        return true;
    }
    if (arg.isInt32())
    {
        outValue = static_cast<double>(arg.getInt32());
        return true;
    }
    if (arg.isString())
    {
        outValue = arg.getString().getDoubleValue();
        return true;
    }
    return false;
}

bool GestureReceiver::extractInt(const juce::OSCArgument& arg, int32_t& outValue) noexcept
{
    if (arg.isInt32())
    {
        outValue = arg.getInt32();
        return true;
    }
    if (arg.isFloat32())
    {
        outValue = static_cast<int32_t>(std::lround(arg.getFloat32()));
        return true;
    }
    return false;
}

bool GestureReceiver::isDuplicateEventId(const char* eventId)
{
    if (eventId == nullptr || eventId[0] == '\0')
        return true;

    for (const auto& existing : recentIds_)
    {
        if (existing[0] != '\0' && std::strncmp(existing.data(), eventId, 32) == 0)
            return true;
    }

    GestureEvent::copyTruncated(recentIds_[recentIdWriteIndex_].data(), 32, eventId);
    recentIdWriteIndex_ = (recentIdWriteIndex_ + 1) % kRecentIdRingSize;
    return false;
}

bool GestureReceiver::parseStrikeMessage(const juce::OSCMessage& message, GestureEvent& outEvent)
{
    // Expected 9 args: event_id, timestamp, hand, gesture_type, instrument,
    //                  zone_id, midi_note, velocity, confidence
    if (message.size() < 9)
        return false;

    if (!message[0].isString() || !message[2].isString() || !message[3].isString()
        || !message[4].isString() || !message[5].isString())
        return false;

    double ts = 0.0;
    double conf = 0.0;
    int32_t midiNote = -1;
    int32_t velocity = -1;

    if (!extractFloat(message[1], ts))
        return false;
    if (!extractInt(message[6], midiNote))
        return false;
    if (!extractInt(message[7], velocity))
        return false;
    if (!extractFloat(message[8], conf))
        return false;

    GestureEvent::copyTruncated(outEvent.eventId, sizeof(outEvent.eventId), message[0].getString().toRawUTF8());
    outEvent.timestamp = ts;
    GestureEvent::copyTruncated(outEvent.hand, sizeof(outEvent.hand), message[2].getString().toRawUTF8());
    GestureEvent::copyTruncated(outEvent.gestureType, sizeof(outEvent.gestureType), message[3].getString().toRawUTF8());
    GestureEvent::copyTruncated(outEvent.instrument, sizeof(outEvent.instrument), message[4].getString().toRawUTF8());
    GestureEvent::copyTruncated(outEvent.zoneId, sizeof(outEvent.zoneId), message[5].getString().toRawUTF8());
    outEvent.midiNote = midiNote;
    outEvent.velocity = velocity;
    outEvent.confidence = static_cast<float>(conf);
    outEvent.isTestTrigger = false;

    return outEvent.isValid();
}

bool GestureReceiver::parseJsonMessage(const juce::OSCMessage& message, GestureEvent& outEvent)
{
    if (message.size() < 1 || !message[0].isString())
        return false;

    const juce::var parsed = juce::JSON::parse(message[0].getString());
    if (!parsed.isObject())
        return false;

    auto* obj = parsed.getDynamicObject();
    if (obj == nullptr)
        return false;

    if (!obj->hasProperty("event_id") || !obj->hasProperty("midi_note") || !obj->hasProperty("velocity"))
        return false;

    GestureEvent::copyTruncated(outEvent.eventId, sizeof(outEvent.eventId),
                                obj->getProperty("event_id").toString().toRawUTF8());
    outEvent.timestamp = static_cast<double>(obj->getProperty("timestamp"));
    GestureEvent::copyTruncated(outEvent.hand, sizeof(outEvent.hand),
                                obj->getProperty("hand").toString().toRawUTF8());
    GestureEvent::copyTruncated(outEvent.gestureType, sizeof(outEvent.gestureType),
                                obj->getProperty("gesture_type").toString().toRawUTF8());
    GestureEvent::copyTruncated(outEvent.instrument, sizeof(outEvent.instrument),
                                obj->getProperty("instrument").toString().toRawUTF8());
    GestureEvent::copyTruncated(outEvent.zoneId, sizeof(outEvent.zoneId),
                                obj->getProperty("zone_id").toString().toRawUTF8());
    outEvent.midiNote = static_cast<int32_t>(obj->getProperty("midi_note"));
    outEvent.velocity = static_cast<int32_t>(obj->getProperty("velocity"));
    outEvent.confidence = obj->hasProperty("confidence")
        ? static_cast<float>(static_cast<double>(obj->getProperty("confidence")))
        : 1.0f;
    outEvent.isTestTrigger = false;

    return outEvent.isValid();
}

bool GestureReceiver::handleOscMessage(const juce::OSCMessage& message)
{
    const juce::String address = message.getAddressPattern().toString();

    if (address == "/gesturedrum/ping")
    {
        std::lock_guard<std::mutex> lock(telemetryMutex_);
        lastPacketTimeMs_ = juce::Time::currentTimeMillis();
        // A new Python session sends /gesturedrum/ping on startup; reset recent IDs
        // so event_001.. from the restarted session are not dropped as duplicates.
        for (auto& slot : recentIds_)
            slot[0] = '\0';
        recentIdWriteIndex_ = 0;
        lastError_.clear();
        return true;
    }

    GestureEvent event {};
    bool valid = false;
    if (address == "/gesturedrum/strike")
        valid = parseStrikeMessage(message, event);
    else if (address == "/gesturedrum/event")
        valid = parseJsonMessage(message, event);

    if (!valid)
    {
        std::lock_guard<std::mutex> lock(telemetryMutex_);
        ++invalidMessages_;
        lastError_ = "Ignored invalid OSC message on " + address;
        return false;
    }

    {
        std::lock_guard<std::mutex> lock(telemetryMutex_);
        lastPacketTimeMs_ = juce::Time::currentTimeMillis();
        if (isDuplicateEventId(event.eventId))
        {
            ++duplicateEvents_;
            return false;
        }
    }

    const bool pushed = audioEngine_.pushNetworkEvent(event);

    {
        std::lock_guard<std::mutex> lock(telemetryMutex_);
        if (pushed)
        {
            ++receivedEvents_;
            lastInstrument_ = juce::String(event.instrument);
            lastMidiNote_ = event.midiNote;
            lastVelocity_ = event.velocity;
            lastError_.clear();
        }
        else
        {
            lastError_ = "Audio event queue overflowed; dropped " + juce::String(event.eventId);
        }
    }

    return pushed;
}

void GestureReceiver::oscMessageReceived(const juce::OSCMessage& message)
{
    handleOscMessage(message);
}

ReceiverTelemetry GestureReceiver::getTelemetry() const
{
    std::lock_guard<std::mutex> lock(telemetryMutex_);
    ReceiverTelemetry t;
    t.listening = listening_;
    const juce::int64 nowMs = juce::Time::currentTimeMillis();
    t.pythonConnected = listening_ && lastPacketTimeMs_ > 0 && (nowMs - lastPacketTimeMs_) < 10000;
    t.port = port_;
    t.receivedEvents = receivedEvents_;
    t.invalidMessages = invalidMessages_;
    t.duplicateEvents = duplicateEvents_;
    t.lastInstrument = lastInstrument_;
    t.lastMidiNote = lastMidiNote_;
    t.lastVelocity = lastVelocity_;
    t.lastError = lastError_;
    return t;
}

} // namespace gesturedrum
