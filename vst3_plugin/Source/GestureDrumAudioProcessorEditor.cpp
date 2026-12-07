#include "GestureDrumAudioProcessorEditor.h"
#include "PluginParameters.h"

namespace gesturedrum
{

GestureDrumAudioProcessorEditor::GestureDrumAudioProcessorEditor(GestureDrumAudioProcessor& p)
    : AudioProcessorEditor(&p), audioProcessor_(p)
{
    setSize(820, 620);

    titleLabel_.setText("GestureDrum Vision", juce::dontSendNotification);
    titleLabel_.setFont(juce::FontOptions(24.0f, juce::Font::bold));
    addAndMakeVisible(titleLabel_);

    subtitleLabel_.setText("Phase 5 - VST3 Virtual Drum Instrument", juce::dontSendNotification);
    subtitleLabel_.setColour(juce::Label::textColourId, juce::Colours::lightgrey);
    addAndMakeVisible(subtitleLabel_);

    refreshPresetList();
    presetCombo_.onChange = [this]()
    {
        const int idx = presetCombo_.getSelectedItemIndex();
        if (idx >= 0)
            audioProcessor_.getPresetManager().loadPresetByIndex(idx);
    };
    addAndMakeVisible(presetCombo_);

    savePresetBtn_.onClick = [this]()
    {
        const int nextNum = static_cast<int>(audioProcessor_.getPresetManager().getPresets().size()) + 1;
        const juce::File userDir = juce::File::getSpecialLocation(juce::File::userDocumentsDirectory)
                                       .getChildFile("GestureDrumVision")
                                       .getChildFile("Presets");
        if (audioProcessor_.getPresetManager().saveUserPreset("Custom Kit " + juce::String(nextNum), userDir))
            refreshPresetList();
    };
    addAndMakeVisible(savePresetBtn_);

    resetBtn_.onClick = [this]() { audioProcessor_.resetAllSettings(); };
    addAndMakeVisible(resetBtn_);

    auto& apvts = audioProcessor_.getAPVTS();
    gestureToggleAttach_ = std::make_unique<ButtonAttach>(apvts, ParamIds::gestureInputEnabled, gestureEnableToggle_);
    midiToggleAttach_    = std::make_unique<ButtonAttach>(apvts, ParamIds::midiInputEnabled, midiEnableToggle_);
    audioToggleAttach_   = std::make_unique<ButtonAttach>(apvts, ParamIds::audioOutputEnabled, audioEnableToggle_);
    addAndMakeVisible(gestureEnableToggle_);
    addAndMakeVisible(midiEnableToggle_);
    addAndMakeVisible(audioEnableToggle_);

    auto setupSlider = [this](juce::Label& lbl, const juce::String& name,
                              juce::Slider& slider, const char* paramId,
                              std::unique_ptr<SliderAttach>& attach)
    {
        lbl.setText(name, juce::dontSendNotification);
        lbl.setJustificationType(juce::Justification::centred);
        addAndMakeVisible(lbl);

        slider.setSliderStyle(juce::Slider::LinearHorizontal);
        slider.setTextBoxStyle(juce::Slider::TextBoxRight, false, 48, 20);
        addAndMakeVisible(slider);
        attach = std::make_unique<SliderAttach>(audioProcessor_.getAPVTS(), paramId, slider);
    };

    setupSlider(masterLabel_,  "Master Volume",        masterSlider_,  ParamIds::masterVolume,        masterAttach_);
    setupSlider(velSensLabel_, "Velocity Sensitivity", velSensSlider_, ParamIds::velocitySensitivity, velSensAttach_);
    setupSlider(kickVolLbl_,   "Kick Vol",             kickVol_,       ParamIds::kickVolume,          kickAttach_);
    setupSlider(snareVolLbl_,  "Snare Vol",            snareVol_,      ParamIds::snareVolume,         snareAttach_);
    setupSlider(hihatVolLbl_,  "Hi-Hat Vol",           hihatVol_,      ParamIds::hihatVolume,         hihatAttach_);
    setupSlider(tomVolLbl_,    "Tom Vol",              tomVol_,        ParamIds::tomVolume,           tomAttach_);
    setupSlider(crashVolLbl_,  "Crash Vol",            crashVol_,      ParamIds::crashVolume,         crashAttach_);
    setupSlider(rideVolLbl_,   "Ride Vol",             rideVol_,       ParamIds::rideVolume,          rideAttach_);

    const auto& specs = SampleManager::getInstrumentSpecs();
    for (size_t i = 0; i < specs.size(); ++i)
    {
        strips_[i].title.setText(
            juce::String(specs[i].name) + " (" + juce::String(specs[i].midiNote) + ")",
            juce::dontSendNotification);
        strips_[i].title.setJustificationType(juce::Justification::centred);
        addAndMakeVisible(strips_[i].title);

        strips_[i].status.setJustificationType(juce::Justification::centred);
        strips_[i].status.setFont(juce::FontOptions(11.5f));
        addAndMakeVisible(strips_[i].status);

        strips_[i].testBtn.setButtonText("Test");
        const int note = specs[i].midiNote;
        strips_[i].testBtn.onClick = [this, note]() { audioProcessor_.triggerTestDrum(note, 108); };
        addAndMakeVisible(strips_[i].testBtn);
    }

    for (auto* lbl : { &midiStatusLbl_, &gestureStatusLbl_, &sampleStatusLbl_,
                       &currentInstLbl_, &currentNoteLbl_, &currentVelLbl_, &eventCountLbl_ })
    {
        addAndMakeVisible(lbl);
    }

    refreshTelemetry();
    startTimerHz(15);
}

GestureDrumAudioProcessorEditor::~GestureDrumAudioProcessorEditor()
{
    stopTimer();
}

void GestureDrumAudioProcessorEditor::refreshPresetList()
{
    presetCombo_.clear(juce::dontSendNotification);
    const auto names = audioProcessor_.getPresetManager().getPresetNames();
    for (int i = 0; i < names.size(); ++i)
        presetCombo_.addItem(names[i], i + 1);
    presetCombo_.setSelectedItemIndex(audioProcessor_.getPresetManager().getCurrentPresetIndex(),
                                      juce::dontSendNotification);
}

void GestureDrumAudioProcessorEditor::timerCallback()
{
    refreshTelemetry();
}

void GestureDrumAudioProcessorEditor::refreshTelemetry()
{
    const auto& samples = audioProcessor_.getSampleManager().getAllSamples();
    for (size_t i = 0; i < samples.size() && i < strips_.size(); ++i)
    {
        strips_[i].status.setText(
            samples[i].loaded ? "WAV Ready" : "Missing WAV",
            juce::dontSendNotification);
        strips_[i].status.setColour(
            juce::Label::textColourId,
            samples[i].loaded ? juce::Colour(0xff55efc4) : juce::Colour(0xffffb86c));
    }

    const auto tel = audioProcessor_.getTelemetry();
    midiStatusLbl_.setText(
        juce::String("MIDI Input: ") + (tel.midiInputActive ? "Active" : "Ready"),
        juce::dontSendNotification);
    gestureStatusLbl_.setText(
        tel.gestureConnected
            ? "Gesture Bridge: Connected"
            : (tel.gestureListening ? "Gesture Bridge: Listening (:9002)" : "Gesture Bridge: MIDI-only"),
        juce::dontSendNotification);
    sampleStatusLbl_.setText(
        "Samples Loaded: " + juce::String(tel.loadedSampleCount) + "/7",
        juce::dontSendNotification);
    currentInstLbl_.setText("Current Instrument: " + tel.currentInstrument, juce::dontSendNotification);
    currentNoteLbl_.setText(
        "Current MIDI Note: " + (tel.currentMidiNote > 0 ? juce::String(tel.currentMidiNote) : juce::String("-")),
        juce::dontSendNotification);
    currentVelLbl_.setText(
        "Current Velocity: " + (tel.currentVelocity > 0 ? juce::String(tel.currentVelocity) : juce::String("-")),
        juce::dontSendNotification);
    eventCountLbl_.setText("Event Counter: " + juce::String(tel.totalEvents), juce::dontSendNotification);
}

void GestureDrumAudioProcessorEditor::paint(juce::Graphics& g)
{
    g.fillAll(juce::Colour(0xff141820));
    g.setColour(juce::Colour(0xff252b37));
    g.drawRoundedRectangle(14.0f, 108.0f, static_cast<float>(getWidth() - 28), 116.0f, 8.0f, 1.0f);
    g.drawRoundedRectangle(14.0f, 236.0f, static_cast<float>(getWidth() - 28), 220.0f, 8.0f, 1.0f);
}

void GestureDrumAudioProcessorEditor::resized()
{
    auto area = getLocalBounds().reduced(20);

    auto header = area.removeFromTop(52);
    auto titleCol = header.removeFromLeft(340);
    titleLabel_.setBounds(titleCol.removeFromTop(28));
    subtitleLabel_.setBounds(titleCol);

    auto presetBar = header.reduced(0, 8);
    presetCombo_.setBounds(presetBar.removeFromLeft(210).reduced(3, 0));
    savePresetBtn_.setBounds(presetBar.removeFromLeft(110).reduced(3, 0));
    resetBtn_.setBounds(presetBar.removeFromLeft(120).reduced(3, 0));

    area.removeFromTop(6);
    auto toggleRow = area.removeFromTop(26);
    gestureEnableToggle_.setBounds(toggleRow.removeFromLeft(200));
    midiEnableToggle_.setBounds(toggleRow.removeFromLeft(190));
    audioEnableToggle_.setBounds(toggleRow.removeFromLeft(200));

    area.removeFromTop(14);
    auto stripRow = area.removeFromTop(104);
    const int stripW = stripRow.getWidth() / 7;
    for (auto& strip : strips_)
    {
        auto col = stripRow.removeFromLeft(stripW).reduced(4);
        strip.title.setBounds(col.removeFromTop(24));
        strip.status.setBounds(col.removeFromTop(22));
        strip.testBtn.setBounds(col.removeFromTop(30).reduced(4, 2));
    }

    area.removeFromTop(20);
    auto mixerArea = area.removeFromTop(208);
    auto leftMix = mixerArea.removeFromLeft(mixerArea.getWidth() / 2).reduced(8, 0);
    auto rightMix = mixerArea.reduced(8, 0);

    auto placeSlider = [](juce::Rectangle<int>& col, juce::Label& lbl, juce::Slider& sld)
    {
        auto row = col.removeFromTop(32);
        lbl.setBounds(row.removeFromLeft(140));
        sld.setBounds(row);
        col.removeFromTop(10);
    };

    placeSlider(leftMix, masterLabel_, masterSlider_);
    placeSlider(leftMix, velSensLabel_, velSensSlider_);
    placeSlider(leftMix, kickVolLbl_, kickVol_);
    placeSlider(leftMix, snareVolLbl_, snareVol_);

    placeSlider(rightMix, hihatVolLbl_, hihatVol_);
    placeSlider(rightMix, tomVolLbl_, tomVol_);
    placeSlider(rightMix, crashVolLbl_, crashVol_);
    placeSlider(rightMix, rideVolLbl_, rideVol_);

    area.removeFromTop(10);
    auto telRow1 = area.removeFromTop(24);
    midiStatusLbl_.setBounds(telRow1.removeFromLeft(220));
    gestureStatusLbl_.setBounds(telRow1.removeFromLeft(280));
    sampleStatusLbl_.setBounds(telRow1);

    auto telRow2 = area.removeFromTop(24);
    currentInstLbl_.setBounds(telRow2.removeFromLeft(220));
    currentNoteLbl_.setBounds(telRow2.removeFromLeft(180));
    currentVelLbl_.setBounds(telRow2.removeFromLeft(180));
    eventCountLbl_.setBounds(telRow2);
}

} // namespace gesturedrum
