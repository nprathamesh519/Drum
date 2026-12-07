#pragma once

#include "GestureDrumAudioProcessor.h"
#include <juce_gui_basics/juce_gui_basics.h>
#include <array>

namespace gesturedrum
{

/**
 * Responsive VST3 / Standalone plugin GUI for GestureDrum Vision.
 */
class GestureDrumAudioProcessorEditor : public juce::AudioProcessorEditor,
                                        private juce::Timer
{
public:
    explicit GestureDrumAudioProcessorEditor(GestureDrumAudioProcessor& processor);
    ~GestureDrumAudioProcessorEditor() override;

    void paint(juce::Graphics& g) override;
    void resized() override;

private:
    void timerCallback() override;
    void refreshTelemetry();
    void refreshPresetList();

    GestureDrumAudioProcessor& audioProcessor_;

    juce::Label titleLabel_;
    juce::Label subtitleLabel_;

    juce::ComboBox presetCombo_;
    juce::TextButton savePresetBtn_ { "Save Preset" };
    juce::TextButton resetBtn_ { "Reset Settings" };

    juce::ToggleButton gestureEnableToggle_ { "Enable Gesture Input" };
    juce::ToggleButton midiEnableToggle_ { "Enable MIDI Input" };
    juce::ToggleButton audioEnableToggle_ { "Enable Audio Output" };

    juce::Label masterLabel_;
    juce::Slider masterSlider_;
    juce::Label velSensLabel_;
    juce::Slider velSensSlider_;

    // Individual drum volume sliders (Kick, Snare, Hi-Hat, Tom, Crash, Ride)
    struct DrumStrip
    {
        juce::Label title;
        juce::Label status;
        juce::TextButton testBtn;
    };
    std::array<DrumStrip, 7> strips_;

    juce::Label kickVolLbl_, snareVolLbl_, hihatVolLbl_, tomVolLbl_, crashVolLbl_, rideVolLbl_;
    juce::Slider kickVol_, snareVol_, hihatVol_, tomVol_, crashVol_, rideVol_;

    juce::Label midiStatusLbl_, gestureStatusLbl_, sampleStatusLbl_;
    juce::Label currentInstLbl_, currentNoteLbl_, currentVelLbl_, eventCountLbl_;

    using SliderAttach = juce::AudioProcessorValueTreeState::SliderAttachment;
    using ButtonAttach = juce::AudioProcessorValueTreeState::ButtonAttachment;

    std::unique_ptr<SliderAttach> masterAttach_, velSensAttach_;
    std::unique_ptr<SliderAttach> kickAttach_, snareAttach_, hihatAttach_, tomAttach_, crashAttach_, rideAttach_;
    std::unique_ptr<ButtonAttach> gestureToggleAttach_, midiToggleAttach_, audioToggleAttach_;

    JUCE_DECLARE_NON_COPYABLE_WITH_LEAK_DETECTOR(GestureDrumAudioProcessorEditor)
};

} // namespace gesturedrum
