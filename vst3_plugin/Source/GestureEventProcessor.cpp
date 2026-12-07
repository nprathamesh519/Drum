#include "GestureEventProcessor.h"
#include <cstring>

namespace gesturedrum
{

GestureEventProcessor::GestureEventProcessor()
{
    oscReceiver_.addListener(this);
}

GestureEventProcessor::~GestureEventProcessor()
{
    stopListening();
    oscReceiver_.removeListener(this);
}

bool GestureEventProcessor::startListening(int port)
{
    stopListening();
    if (port < 1 || port > 65535)
    {
        std::lock_guard<std::mutex> lock(statusMutex_);
        lastError_ = "Invalid plugin OSC port";
        return false;
    }

    if (!oscReceiver_.connect(port))
    {
        listening_.store(false, std::memory_order_relaxed);
        std::lock_guard<std::mutex> lock(statusMutex_);
        lastError_ = "Port " + juce::String(port) + " busy; use MIDI bridge mode";
        return false;
    }

    port_.store(port, std::memory_order_relaxed);
    listening_.store(true, std::memory_order_relaxed);
    std::lock_guard<std::mutex> lock(statusMutex_);
    lastError_.clear();
    return true;
}

void GestureEventProcessor::stopListening()
{
    oscReceiver_.disconnect();
    listening_.store(false, std::memory_order_relaxed);
}

bool GestureEventProcessor::isConnected() const noexcept
{
    if (!listening_.load(std::memory_order_relaxed))
        return false;
    const juce::int64 last = lastPacketMs_.load(std::memory_order_relaxed);
    return last > 0 && (juce::Time::currentTimeMillis() - last) < 10000;
}

juce::String GestureEventProcessor::getLastError() const
{
    std::lock_guard<std::mutex> lock(statusMutex_);
    return lastError_;
}

bool GestureEventProcessor::isDuplicateEventId(const char* eventId)
{
    if (eventId == nullptr || eventId[0] == '\0')
        return true;
    for (const auto& existing : recentIds_)
    {
        if (existing[0] != '\0' && std::strncmp(existing.data(), eventId, 32) == 0)
            return true;
    }
    GestureEvent::copyTruncated(recentIds_[recentWriteIdx_].data(), 32, eventId);
    recentWriteIdx_ = (recentWriteIdx_ + 1) % kRecentRing;
    return false;
}

bool GestureEventProcessor::parseStrike(const juce::OSCMessage& message, GestureEvent& outEvent)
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

bool GestureEventProcessor::handleOscMessage(const juce::OSCMessage& message)
{
    const juce::String addr = message.getAddressPattern().toString();
    if (addr == "/gesturedrum/ping")
    {
        lastPacketMs_.store(juce::Time::currentTimeMillis(), std::memory_order_relaxed);
        std::lock_guard<std::mutex> lock(statusMutex_);
        for (auto& slot : recentIds_)
            slot[0] = '\0';
        recentWriteIdx_ = 0;
        return true;
    }

    if (addr != "/gesturedrum/strike")
        return false;

    GestureEvent ev {};
    if (!parseStrike(message, ev))
        return false;

    lastPacketMs_.store(juce::Time::currentTimeMillis(), std::memory_order_relaxed);

    {
        std::lock_guard<std::mutex> lock(statusMutex_);
        if (isDuplicateEventId(ev.eventId))
            return false;
    }

    return oscQueue_.push(ev);
}

void GestureEventProcessor::oscMessageReceived(const juce::OSCMessage& message)
{
    handleOscMessage(message);
}

bool GestureEventProcessor::pushTestEvent(int midiNote, int velocity) noexcept
{
    GestureEvent ev {};
    const uint64_t seq = uiSeq_.fetch_add(1, std::memory_order_relaxed) + 1;
    const juce::String id = "vst_test_" + juce::String(seq);
    GestureEvent::copyTruncated(ev.eventId, sizeof(ev.eventId), id.toRawUTF8());
    GestureEvent::copyTruncated(ev.hand, sizeof(ev.hand), "Test");
    GestureEvent::copyTruncated(ev.gestureType, sizeof(ev.gestureType), "ui_test");
    ev.midiNote = juce::jlimit(0, 127, midiNote);
    ev.velocity = juce::jlimit(1, 127, velocity);
    ev.confidence = 1.0f;
    ev.isTestTrigger = true;
    return uiQueue_.push(ev);
}

} // namespace gesturedrum
