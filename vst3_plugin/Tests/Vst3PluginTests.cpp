#include "GestureDrumAudioProcessor.h"
#include <juce_core/juce_core.h>
#include <cmath>

using namespace gesturedrum;

namespace
{

bool writeSineWav(const juce::File& target, double sampleRate, int numSamples, float freqHz)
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
    stream.release();

    juce::AudioBuffer<float> buf(1, numSamples);
    for (int i = 0; i < numSamples; ++i)
        buf.setSample(0, i, 0.8f * std::sin(2.0f * juce::MathConstants<float>::pi * freqHz * i / static_cast<float>(sampleRate)));
    return writer->writeFromAudioSampleBuffer(buf, 0, numSamples);
}

class GestureDrumVst3Tests : public juce::UnitTest
{
public:
    GestureDrumVst3Tests() : juce::UnitTest("GestureDrumVST3Tests") {}

    void runTest() override
    {
        beginTest("Processor initialization, MIDI NoteOn/NoteOff, and polyphonic audio");
        {
            const juce::File tempSamples = juce::File::getSpecialLocation(juce::File::tempDirectory)
                                               .getChildFile("gdv_vst3_test_samples");
            tempSamples.createDirectory();
            expect(writeSineWav(tempSamples.getChildFile("kick.wav"), 44100.0, 2048, 70.0f));
            expect(writeSineWav(tempSamples.getChildFile("snare.wav"), 44100.0, 2048, 200.0f));

            GestureDrumAudioProcessor proc;
            expectEquals(proc.reloadSamples(tempSamples), 2);
            proc.prepareToPlay(44100.0, 256);

            juce::AudioBuffer<float> audio(2, 256);
            juce::MidiBuffer midi;
            midi.addEvent(juce::MidiMessage::noteOn(10, 36, static_cast<juce::uint8>(100)), 0);
            midi.addEvent(juce::MidiMessage::noteOn(10, 38, static_cast<juce::uint8>(115)), 10);
            midi.addEvent(juce::MidiMessage::noteOff(10, 36), 120);

            proc.processBlock(audio, midi);
            expect(audio.getMagnitude(0, 256) > 0.0f);
            expectEquals(static_cast<int>(proc.getTelemetry().totalEvents), 2);

            proc.releaseResources();
            tempSamples.deleteRecursively();
        }

        beginTest("Gesture OSC input emits audio and auto-scheduled NoteOff prevents stuck notes");
        {
            const juce::File tempSamples = juce::File::getSpecialLocation(juce::File::tempDirectory)
                                               .getChildFile("gdv_vst3_test_osc");
            tempSamples.createDirectory();
            expect(writeSineWav(tempSamples.getChildFile("snare.wav"), 44100.0, 2048, 220.0f));

            GestureDrumAudioProcessor proc;
            proc.reloadSamples(tempSamples);
            proc.prepareToPlay(44100.0, 512);

            juce::OSCMessage msg("/gesturedrum/strike");
            msg.addString("vst_ev_001");
            msg.addString("10.5");
            msg.addString("Right");
            msg.addString("downward_strike");
            msg.addString("Snare");
            msg.addString("snare");
            msg.addInt32(38);
            msg.addInt32(95);
            msg.addFloat32(0.95f);
            expect(proc.getGestureProcessor().handleOscMessage(msg));

            juce::AudioBuffer<float> audio(2, 512);
            juce::MidiBuffer midi;
            proc.processBlock(audio, midi);
            expect(audio.getMagnitude(0, 512) > 0.0f);
            expect(proc.getMidiHandler().getActiveNoteCount() == 1);

            // Advance >= 80ms (~4410 samples) to verify automatic NoteOff fires cleanly
            for (int block = 0; block < 10; ++block)
            {
                midi.clear();
                proc.processBlock(audio, midi);
            }
            expectEquals(proc.getMidiHandler().getActiveNoteCount(), 0);

            proc.releaseResources();
            tempSamples.deleteRecursively();
        }

        beginTest("Parameter state save/restore and preset management");
        {
            GestureDrumAudioProcessor proc;
            auto& apvts = proc.getAPVTS();
            if (auto* p = apvts.getParameter(ParamIds::snareVolume))
                p->setValueNotifyingHost(p->convertTo0to1(1.35f));

            juce::MemoryBlock savedState;
            proc.getStateInformation(savedState);

            proc.resetAllSettings();
            const float resetVal = apvts.getRawParameterValue(ParamIds::snareVolume)->load();
            expectWithinAbsoluteError(resetVal, 1.0f, 0.01f);

            proc.setStateInformation(savedState.getData(), static_cast<int>(savedState.getSize()));
            const float restoredVal = apvts.getRawParameterValue(ParamIds::snareVolume)->load();
            expectWithinAbsoluteError(restoredVal, 1.35f, 0.02f);

            // Built-in presets cannot be overwritten
            const juce::File tempPresets = juce::File::getSpecialLocation(juce::File::tempDirectory)
                                                 .getChildFile("gdv_test_presets");
            tempPresets.createDirectory();
            expect(!proc.getPresetManager().saveUserPreset("Default Drum Kit", tempPresets));
            expect(proc.getPresetManager().saveUserPreset("Studio Custom", tempPresets));
            tempPresets.deleteRecursively();
        }
    }
};

static GestureDrumVst3Tests kVst3Tests;

} // namespace

int main()
{
    juce::UnitTestRunner runner;
    runner.runAllTests();
    int failures = 0;
    for (int i = 0; i < runner.getNumResults(); ++i)
        if (auto* res = runner.getResult(i))
            failures += res->failures;
    return failures == 0 ? 0 : 1;
}
