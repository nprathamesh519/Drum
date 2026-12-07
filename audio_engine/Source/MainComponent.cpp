#include "MainComponent.h"

namespace gesturedrum
{

namespace
{
const juce::Colour kBgRoot      { 0xff0b0f1a };
const juce::Colour kBgNav       { 0xff101627 };
const juce::Colour kBgCard      { 0xff19223b };
const juce::Colour kBorder      { 0xff28365a };
const juce::Colour kPurple      { 0xff7c5cff };
const juce::Colour kCyan        { 0xff00d2ff };
const juce::Colour kMint        { 0xff2ee59d };
const juce::Colour kGold        { 0xffffc857 };
const juce::Colour kCoral       { 0xffff5c77 };
} // namespace

MainComponent::MainComponent()
    : gestureReceiver_(audioEngine_)
{
    setSize(920, 620);

    kitPads_ = {{
        { "Crash Cymbal", 49, kGold, {}, 0.0f },
        { "Hi-Hat",       42, juce::Colour(0xffffd97d), {}, 0.0f },
        { "High Tom",     50, kCyan, {}, 0.0f },
        { "Floor Tom",    43, juce::Colour(0xff4f9dff), {}, 0.0f },
        { "Snare",        38, kMint, {}, 0.0f },
        { "Kick",         36, kPurple, {}, 0.0f },
        { "Ride Cymbal",  51, juce::Colour(0xfff4b942), {}, 0.0f }
    }};

    titleLabel_.setText("GestureDrum Vision Studio", juce::dontSendNotification);
    titleLabel_.setFont(juce::FontOptions(22.0f, juce::Font::bold));
    titleLabel_.setColour(juce::Label::textColourId, juce::Colour(0xfff4f7ff));
    addAndMakeVisible(titleLabel_);

    subtitleLabel_.setText("Native C++ Audio Studio  |  Low-Latency WAV Drum Engine", juce::dontSendNotification);
    subtitleLabel_.setFont(juce::FontOptions(12.5f));
    subtitleLabel_.setColour(juce::Label::textColourId, kCyan);
    addAndMakeVisible(subtitleLabel_);

    auto configureStatus = [this](juce::Label& lbl, const juce::String& text, float size = 13.5f)
    {
        lbl.setText(text, juce::dontSendNotification);
        lbl.setFont(juce::FontOptions(size));
        lbl.setColour(juce::Label::textColourId, juce::Colour(0xffe6ecf8));
        addAndMakeVisible(lbl);
    };

    configureStatus(audioStatusLabel_, "Audio Engine: Initializing...");
    configureStatus(pythonStatusLabel_, "Tracker Link: Waiting for Python");
    configureStatus(deviceLabel_, "Audio Device: Detecting...");
    configureStatus(sampleSummaryLabel_, "Drum Kit: Loading...");
    configureStatus(lastGestureActionLabel_, "Action: Ready to play", 17.0f);
    lastGestureActionLabel_.setFont(juce::FontOptions(17.0f, juce::Font::bold));
    configureStatus(lastStatusLabel_, "Move hands in camera studio or click any pad below to test sound.", 13.0f);
    lastStatusLabel_.setColour(juce::Label::textColourId, kMint);
    configureStatus(totalEventsLabel_, "Hits Played: 0", 13.0f);

    errorLabel_.setText("", juce::dontSendNotification);
    errorLabel_.setFont(juce::FontOptions(13.0f, juce::Font::bold));
    errorLabel_.setColour(juce::Label::textColourId, kCoral);
    addAndMakeVisible(errorLabel_);

    volumeLabel_.setText("Master Volume", juce::dontSendNotification);
    volumeLabel_.setColour(juce::Label::textColourId, juce::Colour(0xffa7b7d9));
    addAndMakeVisible(volumeLabel_);

    volumeSlider_.setRange(0.0, 1.50, 0.01);
    volumeSlider_.setValue(1.00, juce::dontSendNotification);
    volumeSlider_.setSliderStyle(juce::Slider::LinearHorizontal);
    volumeSlider_.setTextBoxStyle(juce::Slider::TextBoxRight, false, 54, 22);
    volumeSlider_.setColour(juce::Slider::thumbColourId, kCyan);
    volumeSlider_.setColour(juce::Slider::trackColourId, kPurple);
    volumeSlider_.onValueChange = [this]()
    {
        savedVolume_ = static_cast<float>(volumeSlider_.getValue());
        if (!isMuted_)
            audioEngine_.setMasterVolume(savedVolume_);
    };
    addAndMakeVisible(volumeSlider_);

    portLabel_.setText("UDP Port:", juce::dontSendNotification);
    portLabel_.setColour(juce::Label::textColourId, juce::Colour(0xffa7b7d9));
    addAndMakeVisible(portLabel_);

    portEditor_.setText("9005", juce::dontSendNotification);
    portEditor_.setInputRestrictions(5, "0123456789");
    portEditor_.setColour(juce::TextEditor::backgroundColourId, kBgRoot);
    portEditor_.setColour(juce::TextEditor::textColourId, juce::Colours::white);
    addAndMakeVisible(portEditor_);

    auto styleBtn = [](juce::TextButton& btn, juce::Colour bg, juce::Colour fg)
    {
        btn.setColour(juce::TextButton::buttonColourId, bg);
        btn.setColour(juce::TextButton::textColourOffId, fg);
    };
    styleBtn(startAudioBtn_, kPurple, juce::Colours::white);
    styleBtn(muteBtn_, kBgCard, juce::Colours::white);
    styleBtn(connectPythonBtn_, kBgCard, kCyan);
    styleBtn(audioSettingsBtn_, kBgCard, juce::Colours::white);
    styleBtn(reloadSamplesBtn_, kBgCard, juce::Colours::white);
    styleBtn(testKitBtn_, kMint, kBgRoot);

    startAudioBtn_.onClick = [this]()
    {
        if (!audioEngine_.startAudio())
            errorLabel_.setText("Audio could not start: " + audioEngine_.getLastError(), juce::dontSendNotification);
        else
            errorLabel_.setText("", juce::dontSendNotification);
        refreshStatusUI();
    };

    muteBtn_.onClick = [this]() { toggleMute(); };
    testKitBtn_.onClick = [this]() { runTestSequence(); };

    connectPythonBtn_.onClick = [this]()
    {
        const int port = portEditor_.getText().getIntValue();
        if (!gestureReceiver_.startListening(port))
            errorLabel_.setText(gestureReceiver_.getTelemetry().lastError, juce::dontSendNotification);
        else
            errorLabel_.setText("", juce::dontSendNotification);
        refreshStatusUI();
    };

    audioSettingsBtn_.onClick = [this]() { openAudioDeviceSettings(); };
    reloadSamplesBtn_.onClick = [this]() { reloadSamples(); };

    for (auto* btn : { &startAudioBtn_, &muteBtn_, &connectPythonBtn_,
                       &audioSettingsBtn_, &reloadSamplesBtn_, &testKitBtn_ })
    {
        addAndMakeVisible(btn);
    }

    reloadSamples();
    gestureReceiver_.startListening(9005);
    audioEngine_.setMasterVolume(1.00f);
    audioEngine_.startAudio();
    refreshStatusUI();
    startTimerHz(30);
}

MainComponent::~MainComponent()
{
    stopTimer();
    gestureReceiver_.stopListening();
    audioEngine_.stopAudio();
}

void MainComponent::toggleMute()
{
    isMuted_ = !isMuted_;
    audioEngine_.setMasterVolume(isMuted_ ? 0.0f : savedVolume_);
    muteBtn_.setButtonText(isMuted_ ? "Unmute" : "Mute");
    muteBtn_.setColour(juce::TextButton::buttonColourId, isMuted_ ? kCoral : kBgCard);
    refreshStatusUI();
}

void MainComponent::flashPadForMidi(int midiNote)
{
    for (auto& pad : kitPads_)
    {
        if (pad.midiNote == midiNote)
            pad.flashIntensity = 1.0f;
    }
}

void MainComponent::runTestSequence()
{
    if (isMuted_)
        toggleMute();
    audioEngine_.triggerTestDrum(36, 112);
    flashPadForMidi(36);
    audioEngine_.triggerTestDrum(38, 108);
    flashPadForMidi(38);
    lastGestureActionLabel_.setText("Action: DRUM KIT TEST", juce::dontSendNotification);
    lastStatusLabel_.setText("Status: Sound triggered successfully.", juce::dontSendNotification);
}

void MainComponent::mouseDown(const juce::MouseEvent& event)
{
    const auto pos = event.position;
    for (auto& pad : kitPads_)
    {
        if (pad.bounds.contains(pos))
        {
            if (audioEngine_.triggerTestDrum(pad.midiNote, 112))
            {
                pad.flashIntensity = 1.0f;
                lastGestureActionLabel_.setText("Action: " + pad.name.toUpperCase() + " HIT", juce::dontSendNotification);
                lastStatusLabel_.setText("Status: Sound triggered successfully.", juce::dontSendNotification);
            }
            repaint();
            return;
        }
    }
}

void MainComponent::reloadSamples()
{
    juce::File samplesDir(GESTUREDRUM_DEFAULT_SAMPLES_DIR);
    if (!samplesDir.isDirectory())
    {
        samplesDir = juce::File::getCurrentWorkingDirectory()
                         .getChildFile("audio_engine")
                         .getChildFile("Resources")
                         .getChildFile("Samples");
    }

    audioEngine_.loadSamples(samplesDir);
    refreshStatusUI();
}

void MainComponent::openAudioDeviceSettings()
{
    auto* selector = new juce::AudioDeviceSelectorComponent(
        audioEngine_.getDeviceManager(),
        0, 0,
        1, 2,
        false, false, false, false
    );
    selector->setSize(480, 360);

    juce::DialogWindow::LaunchOptions options;
    options.content.setOwned(selector);
    options.dialogTitle = "Audio Device Settings";
    options.dialogBackgroundColour = kBgCard;
    options.escapeKeyTriggersCloseButton = true;
    options.useNativeTitleBar = true;
    options.resizable = true;
    options.launchAsync();
}

void MainComponent::timerCallback()
{
    bool animating = false;
    for (auto& pad : kitPads_)
    {
        if (pad.flashIntensity > 0.0f)
        {
            pad.flashIntensity = juce::jmax(0.0f, pad.flashIntensity - 0.12f);
            animating = true;
        }
    }
    refreshStatusUI();
    if (animating)
        repaint();
}

void MainComponent::refreshStatusUI()
{
    if (isMuted_)
    {
        audioStatusLabel_.setText("Audio: Muted", juce::dontSendNotification);
        audioStatusLabel_.setColour(juce::Label::textColourId, kCoral);
    }
    else if (audioEngine_.isAudioRunning())
    {
        audioStatusLabel_.setText(
            "Audio: Connected (" + juce::String(audioEngine_.getCurrentSampleRate(), 0) + " Hz)",
            juce::dontSendNotification);
        audioStatusLabel_.setColour(juce::Label::textColourId, kMint);
    }
    else
    {
        audioStatusLabel_.setText("Audio: Disconnected (Click Reconnect Audio)", juce::dontSendNotification);
        audioStatusLabel_.setColour(juce::Label::textColourId, kCoral);
    }

    const auto tel = gestureReceiver_.getTelemetry();
    if (tel.pythonConnected)
    {
        pythonStatusLabel_.setText("Tracker Link: Connected (UDP :" + juce::String(tel.port) + ")", juce::dontSendNotification);
        pythonStatusLabel_.setColour(juce::Label::textColourId, kMint);
    }
    else if (tel.listening)
    {
        pythonStatusLabel_.setText("Tracker Link: Waiting on UDP :" + juce::String(tel.port), juce::dontSendNotification);
        pythonStatusLabel_.setColour(juce::Label::textColourId, kGold);
    }
    else
    {
        pythonStatusLabel_.setText("Tracker Link: Offline", juce::dontSendNotification);
        pythonStatusLabel_.setColour(juce::Label::textColourId, kCoral);
    }

    deviceLabel_.setText("Device: " + audioEngine_.getCurrentDeviceName(), juce::dontSendNotification);

    const auto& sm = audioEngine_.getSampleManager();
    sampleSummaryLabel_.setText("Drum Sounds: " + juce::String(sm.getLoadedCount()) + "/7 WAVs Ready", juce::dontSendNotification);

    if (tel.receivedEvents > lastSeenEvents_ && tel.lastMidiNote > 0)
    {
        lastSeenEvents_ = tel.receivedEvents;
        flashPadForMidi(tel.lastMidiNote);
        lastGestureActionLabel_.setText("Action: " + tel.lastInstrument.toUpperCase() + " HIT", juce::dontSendNotification);
        lastStatusLabel_.setText(
            "Velocity: " + juce::String(tel.lastVelocity) + "  |  Sound triggered successfully.",
            juce::dontSendNotification);
    }

    totalEventsLabel_.setText("Total Drum Hits Played: " + juce::String(audioEngine_.getPlayedEventCount()), juce::dontSendNotification);

    if (tel.lastError.isNotEmpty())
        errorLabel_.setText(tel.lastError, juce::dontSendNotification);
    else if (audioEngine_.getLastError().isNotEmpty())
        errorLabel_.setText(audioEngine_.getLastError(), juce::dontSendNotification);
    else if (sm.getLoadedCount() == 0)
        errorLabel_.setText("No drum WAV files found in Resources/Samples/.", juce::dontSendNotification);
    else
        errorLabel_.setText("", juce::dontSendNotification);
}

void MainComponent::paint(juce::Graphics& g)
{
    juce::ColourGradient bgGrad(kBgRoot, 0.0f, 0.0f, juce::Colour(0xff141c33), 0.0f, static_cast<float>(getHeight()), false);
    g.setGradientFill(bgGrad);
    g.fillAll();

    // Top studio header panel
    g.setColour(kBgNav);
    g.fillRoundedRectangle(14.0f, 10.0f, static_cast<float>(getWidth() - 28), 64.0f, 10.0f);
    g.setColour(kBorder);
    g.drawRoundedRectangle(14.0f, 10.0f, static_cast<float>(getWidth() - 28), 64.0f, 10.0f, 1.0f);

    // Status & live feedback cards
    g.setColour(kBgCard);
    g.fillRoundedRectangle(14.0f, 86.0f, static_cast<float>(getWidth() - 28), 156.0f, 10.0f);
    g.setColour(kPurple.withAlpha(0.6f));
    g.drawRoundedRectangle(14.0f, 86.0f, static_cast<float>(getWidth() - 28), 156.0f, 10.0f, 1.2f);

    // Interactive 7-pad Electronic Drum Kit visualization
    for (const auto& pad : kitPads_)
    {
        if (pad.bounds.isEmpty())
            continue;

        const float flash = pad.flashIntensity;
        g.setColour(pad.accent.interpolatedWith(kBgCard, 1.0f - (0.35f * flash + 0.10f)));
        g.fillRoundedRectangle(pad.bounds, 10.0f);

        g.setColour(flash > 0.1f ? juce::Colours::white : pad.accent.withAlpha(0.75f));
        g.drawRoundedRectangle(pad.bounds, 10.0f, flash > 0.1f ? 2.5f : 1.3f);

        const auto cx = pad.bounds.getCentreX();
        const auto cy = pad.bounds.getCentreY() - 8.0f;
        const float r = juce::jmin(pad.bounds.getWidth(), pad.bounds.getHeight()) * 0.25f;
        g.setColour(pad.accent.withAlpha(0.85f));
        g.drawEllipse(cx - r, cy - r, r * 2.0f, r * 2.0f, 2.0f);
        if (flash > 0.05f)
        {
            const float rip = r + (1.0f - flash) * 14.0f;
            g.setColour(juce::Colours::white.withAlpha(flash));
            g.drawEllipse(cx - rip, cy - rip, rip * 2.0f, rip * 2.0f, 1.8f);
        }

        g.setColour(juce::Colour(0xfff4f7ff));
        g.setFont(juce::FontOptions(12.5f, juce::Font::bold));
        g.drawText(pad.name, pad.bounds.withTop(pad.bounds.getBottom() - 24.0f), juce::Justification::centred);
    }
}

void MainComponent::resized()
{
    auto area = getLocalBounds().reduced(22);

    auto header = area.removeFromTop(54);
    auto titleArea = header.removeFromLeft(440);
    titleLabel_.setBounds(titleArea.removeFromTop(28));
    subtitleLabel_.setBounds(titleArea.removeFromTop(20));

    audioStatusLabel_.setBounds(header.removeFromLeft(210).reduced(4, 10));
    pythonStatusLabel_.setBounds(header.reduced(4, 10));

    area.removeFromTop(20);
    auto feedbackArea = area.removeFromTop(140);
    auto leftStats = feedbackArea.removeFromLeft(feedbackArea.getWidth() / 2).reduced(6);
    auto rightHero = feedbackArea.reduced(6);

    deviceLabel_.setBounds(leftStats.removeFromTop(28));
    sampleSummaryLabel_.setBounds(leftStats.removeFromTop(28));
    totalEventsLabel_.setBounds(leftStats.removeFromTop(28));
    errorLabel_.setBounds(leftStats.removeFromTop(42));

    lastGestureActionLabel_.setBounds(rightHero.removeFromTop(34));
    lastStatusLabel_.setBounds(rightHero.removeFromTop(48));

    area.removeFromTop(14);
    auto padsRow = area.removeFromTop(145);
    const float gap = 8.0f;
    const float padW = (static_cast<float>(padsRow.getWidth()) - gap * 6.0f) / 7.0f;
    for (size_t i = 0; i < kitPads_.size(); ++i)
    {
        kitPads_[i].bounds = {
            static_cast<float>(padsRow.getX()) + static_cast<float>(i) * (padW + gap),
            static_cast<float>(padsRow.getY()),
            padW,
            static_cast<float>(padsRow.getHeight())
        };
    }

    area.removeFromTop(18);
    auto volRow = area.removeFromTop(32);
    volumeLabel_.setBounds(volRow.removeFromLeft(110));
    volumeSlider_.setBounds(volRow.removeFromLeft(280));
    volRow.removeFromLeft(12);
    muteBtn_.setBounds(volRow.removeFromLeft(95));
    volRow.removeFromLeft(14);
    testKitBtn_.setBounds(volRow.removeFromLeft(145));
    volRow.removeFromLeft(14);
    portLabel_.setBounds(volRow.removeFromLeft(74));
    portEditor_.setBounds(volRow.removeFromLeft(70));

    area.removeFromTop(14);
    auto ctrlRow = area.removeFromTop(34);
    const int cw = 150;
    startAudioBtn_.setBounds(ctrlRow.removeFromLeft(cw).reduced(4, 0));
    connectPythonBtn_.setBounds(ctrlRow.removeFromLeft(cw).reduced(4, 0));
    audioSettingsBtn_.setBounds(ctrlRow.removeFromLeft(cw).reduced(4, 0));
    reloadSamplesBtn_.setBounds(ctrlRow.removeFromLeft(cw).reduced(4, 0));
}

} // namespace gesturedrum
