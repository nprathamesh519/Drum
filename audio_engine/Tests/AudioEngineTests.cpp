#include "AudioEngine.h"
#include "DrumSampler.h"
#include "GestureEvent.h"
#include "GestureReceiver.h"
#include "LockFreeQueue.h"
#include "SampleManager.h"

#include <juce_audio_formats/juce_audio_formats.h>
#include <juce_core/juce_core.h>
#include <juce_osc/juce_osc.h>
#include <cmath>

using namespace gesturedrum;

namespace
{

bool writeTestSineWav(const juce::File& target, double sampleRate, int numSamples, float freqHz)
{
    juce::WavAudioFormat wav;
    if (target.existsAsFile())
        target.deleteFile();

    std::unique_ptr<juce::FileOutputStream> stream(target.createOutputStream());
    if (stream == nullptr)
        return false;

    std::unique_ptr<juce::AudioFormatWriter> writer(
        wav.createWriterFor(stream.get(), sampleRate, 1, 16, {}, 0));
    if (writer == nullptr)
        return false;
    stream.release(); // owned by writer

    juce::AudioBuffer<float> buf(1, numSamples);
    for (int i = 0; i < numSamples; ++i)
    {
        const float env = 1.0f - static_cast<float>(i) / static_cast<float>(numSamples);
        buf.setSample(0, i, env * std::sin(2.0f * juce::MathConstants<float>::pi * freqHz * i / static_cast<float>(sampleRate)));
    }
    return writer->writeFromAudioSampleBuffer(buf, 0, numSamples);
}

class GestureDrumAudioTestSuite : public juce::UnitTest
{
public:
    GestureDrumAudioTestSuite() : juce::UnitTest("GestureDrumAudioEngine") {}

    void runTest() override
    {
        beginTest("WAV sample loading, missing sample, invalid WAV, and instrument mapping");
        {
            const juce::File tempDir = juce::File::getSpecialLocation(juce::File::tempDirectory)
                                           .getChildFile("gesturedrum_test_samples");
            tempDir.createDirectory();

            expect(writeTestSineWav(tempDir.getChildFile("kick.wav"), 44100.0, 2048, 80.0f));
            expect(writeTestSineWav(tempDir.getChildFile("snare.wav"), 44100.0, 2048, 220.0f));
            // Create corrupt invalid WAV
            tempDir.getChildFile("crash.wav").replaceWithText("NOT_A_VALID_WAV_HEADER");

            SampleManager sm;
            const int loaded = sm.loadSamples(tempDir);
            expectEquals(loaded, 2);
            expect(sm.getSampleForMidiNote(36) != nullptr);
            expect(sm.getSampleForMidiNote(38) != nullptr);
            expect(sm.getSampleForMidiNote(49) == nullptr); // invalid crash.wav
            expect(sm.getSampleForMidiNote(42) == nullptr); // missing hihat.wav
            expectEquals(SampleManager::canonicalMidiNote(48), 50);
            expectEquals(SampleManager::canonicalMidiNote(45), 43);

            tempDir.deleteRecursively();
        }

        beginTest("LockFreeQueue transfer and safe overflow handling");
        {
            LockFreeQueue<GestureEvent, 4> q; // maxUsableCapacity = 3
            GestureEvent ev {};
            GestureEvent::copyTruncated(ev.eventId, sizeof(ev.eventId), "event_001");
            ev.midiNote = 38;
            ev.velocity = 100;

            expect(q.push(ev));
            expect(q.push(ev));
            expect(q.push(ev));
            expect(!q.push(ev)); // overflow safely returns false
            expectEquals(static_cast<int>(q.getOverflowCount()), 1);

            GestureEvent popped {};
            expect(q.pop(popped));
            expectEquals(popped.midiNote, 38);
        }

        beginTest("OSC message parsing, validation, and duplicate event suppression");
        {
            AudioEngine engine;
            GestureReceiver receiver(engine);

            juce::OSCMessage validMsg("/gesturedrum/strike");
            validMsg.addString("event_001");
            validMsg.addString("123.456");
            validMsg.addString("Right");
            validMsg.addString("downward_strike");
            validMsg.addString("Snare");
            validMsg.addString("snare");
            validMsg.addInt32(38);
            validMsg.addInt32(92);
            validMsg.addFloat32(0.95f);

            expect(receiver.handleOscMessage(validMsg));
            expect(!receiver.handleOscMessage(validMsg)); // duplicate event_id blocked

            juce::OSCMessage badVelocity("/gesturedrum/strike");
            badVelocity.addString("event_002");
            badVelocity.addString("123.5");
            badVelocity.addString("Right");
            badVelocity.addString("downward_strike");
            badVelocity.addString("Snare");
            badVelocity.addString("snare");
            badVelocity.addInt32(38);
            badVelocity.addInt32(0); // invalid velocity (must be 1..127)
            badVelocity.addFloat32(0.9f);
            expect(!receiver.handleOscMessage(badVelocity));

            const auto tel = receiver.getTelemetry();
            expectEquals(static_cast<int>(tel.receivedEvents), 1);
            expectEquals(static_cast<int>(tel.duplicateEvents), 1);
            expectEquals(static_cast<int>(tel.invalidMessages), 1);
        }

        beginTest("Velocity scaling, rapid polyphonic hits, and AudioEngine callback safety");
        {
            const juce::File tempDir = juce::File::getSpecialLocation(juce::File::tempDirectory)
                                           .getChildFile("gesturedrum_test_poly");
            tempDir.createDirectory();
            expect(writeTestSineWav(tempDir.getChildFile("snare.wav"), 44100.0, 4096, 200.0f));

            AudioEngine engine;
            expectEquals(engine.loadSamples(tempDir), 1);
            engine.audioDeviceAboutToStart(nullptr);

            // Push multiple rapid events
            for (int i = 1; i <= 10; ++i)
            {
                GestureEvent ev {};
                const juce::String id = "rapid_" + juce::String(i);
                GestureEvent::copyTruncated(ev.eventId, sizeof(ev.eventId), id.toRawUTF8());
                ev.midiNote = 38;
                ev.velocity = 20 + i * 10;
                ev.confidence = 0.95f;
                expect(engine.pushNetworkEvent(ev));
            }

            juce::AudioBuffer<float> out(2, 256);
            float* ptrs[2] = { out.getWritePointer(0), out.getWritePointer(1) };
            juce::AudioDeviceCallbackContext ctx {};
            engine.audioDeviceIOCallbackWithContext(nullptr, 0, ptrs, 2, 256, ctx);

            expectEquals(static_cast<int>(engine.getPlayedEventCount()), 10);
            expect(out.getMagnitude(0, 256) > 0.0f);
            expect(out.getMagnitude(0, 256) <= 1.0f);

            // Soft vs loud velocity check
            DrumSampler sampler;
            sampler.prepare(44100.0, &engine.getSampleManager());
            expect(sampler.computeVelocityGain(10) < sampler.computeVelocityGain(120));

            engine.audioDeviceStopped();
            engine.stopAudio();
            tempDir.deleteRecursively();
        }
    }
};

static GestureDrumAudioTestSuite kTestSuite;

} // namespace

int main()
{
    juce::UnitTestRunner runner;
    runner.runAllTests();

    int failures = 0;
    for (int i = 0; i < runner.getNumResults(); ++i)
    {
        if (auto* res = runner.getResult(i))
            failures += res->failures;
    }
    return failures == 0 ? 0 : 1;
}
