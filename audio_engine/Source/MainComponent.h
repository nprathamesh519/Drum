#pragma once

#include "AudioEngine.h"
#include "GestureReceiver.h"
#include <juce_audio_utils/juce_audio_utils.h>
#include <juce_gui_basics/juce_gui_basics.h>
#include <array>

namespace gesturedrum
{

/**
 * Studio-themed desktop interface for GestureDrum Vision C++ JUCE Audio Engine.
 */
class MainComponent : public juce::Component,
                      private juce::Timer
{
public:
    MainComponent();
    ~MainComponent() override;

    void paint(juce::Graphics& g) override;
    void resized() override;
    void mouseDown(const juce::MouseEvent& event) override;

private:
    struct KitPadVisual
    {
        juce::String name;
        int midiNote = 0;
        juce::Colour accent;
        juce::Rectangle<float> bounds;
        float flashIntensity = 0.0f;
    };

    void timerCallback() override;
    void refreshStatusUI();
    void openAudioDeviceSettings();
    void reloadSamples();
    void toggleMute();
    void runTestSequence();
    void flashPadForMidi(int midiNote);

    AudioEngine audioEngine_;
    GestureReceiver gestureReceiver_;

    juce::Label titleLabel_;
    juce::Label subtitleLabel_;

    juce::Label audioStatusLabel_;
    juce::Label pythonStatusLabel_;
    juce::Label deviceLabel_;
    juce::Label sampleSummaryLabel_;
    juce::Label lastGestureActionLabel_;
    juce::Label lastStatusLabel_;
    juce::Label totalEventsLabel_;
    juce::Label errorLabel_;

    juce::Label volumeLabel_;
    juce::Slider volumeSlider_;

    juce::Label portLabel_;
    juce::TextEditor portEditor_;

    juce::TextButton startAudioBtn_ { "Reconnect Audio" };
    juce::TextButton muteBtn_ { "Mute" };
    juce::TextButton connectPythonBtn_ { "Listen UDP" };
    juce::TextButton audioSettingsBtn_ { "Audio Settings" };
    juce::TextButton reloadSamplesBtn_ { "Reload Kit" };
    juce::TextButton testKitBtn_ { "Test Drum Sound" };

    std::array<KitPadVisual, 7> kitPads_;
    uint64_t lastSeenEvents_ = 0;
    bool isMuted_ = false;
    float savedVolume_ = 1.0f;

    JUCE_DECLARE_NON_COPYABLE_WITH_LEAK_DETECTOR(MainComponent)
};

} // namespace gesturedrum
