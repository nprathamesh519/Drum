#pragma once

#include <cstdint>
#include <cstring>

namespace gesturedrum
{

/**
 * Fixed-size, trivially copyable GestureEvent for wait-free SPSC transfer
 * between the OSC network thread (or UI test trigger) and the audio thread.
 *
 * Contains no heap-allocated strings or containers so audio-thread code
 * never allocates or frees memory.
 */
struct GestureEvent
{
    char eventId[32] {};
    double timestamp { 0.0 };
    char hand[16] {};
    char gestureType[32] {};
    char instrument[32] {};
    char zoneId[32] {};
    int32_t midiNote { 0 };
    int32_t velocity { 100 };
    float confidence { 1.0f };
    bool isTestTrigger { false };

    static void copyTruncated(char* dest, size_t destSize, const char* src) noexcept
    {
        if (dest == nullptr || destSize == 0)
            return;
        if (src == nullptr)
        {
            dest[0] = '\0';
            return;
        }
        std::strncpy(dest, src, destSize - 1);
        dest[destSize - 1] = '\0';
    }

    bool isValid() const noexcept
    {
        return eventId[0] != '\0'
            && midiNote >= 0 && midiNote <= 127
            && velocity >= 1 && velocity <= 127
            && confidence >= 0.0f && confidence <= 1.0f;
    }
};

} // namespace gesturedrum
