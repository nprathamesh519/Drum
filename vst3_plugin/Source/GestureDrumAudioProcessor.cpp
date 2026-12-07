#include "GestureDrumAudioProcessor.h"
#include "GestureDrumAudioProcessorEditor.h"

namespace gesturedrum
{

GestureDrumAudioProcessor::GestureDrumAudioProcessor()
    : AudioProcessor(BusesProperties()
                         .withOutput("Output", juce::AudioChannelSet::stereo(), true)),
      apvts_(*this, nullptr, "PARAMETERS", PluginParameters::createLayout()),
      presetManager_(apvts_, midiHandler_)
{
    paramPtrs_ = PluginParameters::bindPointers(apvts_);
    reloadSamples();
    presetManager_.scanPresets(resolveSharedPresetsDir(), resolveUserPresetsDir());
    gestureProcessor_.startListening(9002);
}

GestureDrumAudioProcessor::~GestureDrumAudioProcessor()
{
    gestureProcessor_.stopListening();
}

juce::File GestureDrumAudioProcessor::resolveDefaultSamplesDir()
{
#ifdef GESTUREDRUM_DEFAULT_SAMPLES_DIR
    juce::File compiledDir(GESTUREDRUM_DEFAULT_SAMPLES_DIR);
    if (compiledDir.isDirectory())
        return compiledDir;
#endif
    const auto userSamples = juce::File::getSpecialLocation(juce::File::userDocumentsDirectory)
                                 .getChildFile("GestureDrumVision")
                                 .getChildFile("Samples");
    if (userSamples.isDirectory())
        return userSamples;

    return juce::File::getCurrentWorkingDirectory()
        .getChildFile("audio_engine")
        .getChildFile("Resources")
        .getChildFile("Samples");
}

juce::File GestureDrumAudioProcessor::resolveSharedPresetsDir()
{
#ifdef GESTUREDRUM_SHARED_DIR
    juce::File compiledDir = juce::File(GESTUREDRUM_SHARED_DIR).getChildFile("presets");
    if (compiledDir.isDirectory())
        return compiledDir;
#endif
    return juce::File::getCurrentWorkingDirectory()
        .getChildFile("shared")
        .getChildFile("presets");
}

juce::File GestureDrumAudioProcessor::resolveUserPresetsDir()
{
    return juce::File::getSpecialLocation(juce::File::userDocumentsDirectory)
        .getChildFile("GestureDrumVision")
        .getChildFile("Presets");
}

int GestureDrumAudioProcessor::reloadSamples(const juce::File& customDir)
{
    const juce::File dir = customDir.isDirectory() ? customDir : resolveDefaultSamplesDir();
    suspendProcessing(true);
    drumSampler_.resetAllVoices();
    const int count = sampleManager_.loadSamples(dir);
    suspendProcessing(false);
    return count;
}

bool GestureDrumAudioProcessor::isBusesLayoutSupported(const BusesLayout& layouts) const
{
    const auto outSet = layouts.getMainOutputChannelSet();
    return outSet == juce::AudioChannelSet::mono()
        || outSet == juce::AudioChannelSet::stereo();
}

void GestureDrumAudioProcessor::prepareToPlay(double sampleRate, int /*samplesPerBlock*/)
{
    drumSampler_.prepare(sampleRate, &sampleManager_);
    midiHandler_.prepare(sampleRate);
}

void GestureDrumAudioProcessor::releaseResources()
{
    drumSampler_.resetAllVoices();
    midiHandler_.reset();
}

void GestureDrumAudioProcessor::updateAtomicTelemetry(int midiNote,
                                                      int velocity,
                                                      bool fromMidi) noexcept
{
    lastMidiNote_.store(midiNote, std::memory_order_relaxed);
    lastVelocity_.store(velocity, std::memory_order_relaxed);
    totalEvents_.fetch_add(1, std::memory_order_relaxed);
    if (fromMidi)
        lastMidiActivityMs_.store(juce::Time::currentTimeMillis(), std::memory_order_relaxed);
}

void GestureDrumAudioProcessor::processBlock(juce::AudioBuffer<float>& buffer,
                                             juce::MidiBuffer& midiMessages)
{
    juce::ScopedNoDenormals noDenormals;

    const bool midiEnabled = paramPtrs_.midiInputEnabled != nullptr
        && paramPtrs_.midiInputEnabled->load(std::memory_order_relaxed) >= 0.5f;
    const bool gestureEnabled = paramPtrs_.gestureInputEnabled != nullptr
        && paramPtrs_.gestureInputEnabled->load(std::memory_order_relaxed) >= 0.5f;
    const bool audioEnabled = paramPtrs_.audioOutputEnabled == nullptr
        || paramPtrs_.audioOutputEnabled->load(std::memory_order_relaxed) >= 0.5f;
    const float masterVol = paramPtrs_.masterVolume != nullptr
        ? paramPtrs_.masterVolume->load(std::memory_order_relaxed)
        : 0.85f;
    const float velSens = paramPtrs_.velocitySensitivity != nullptr
        ? paramPtrs_.velocitySensitivity->load(std::memory_order_relaxed)
        : 1.0f;

    // 1. Handle incoming DAW MIDI notes (real-time safe)
    const auto midiFb = midiHandler_.processIncomingMidi(
        midiMessages, drumSampler_, paramPtrs_, midiEnabled);
    if (midiFb.triggered)
        updateAtomicTelemetry(midiFb.midiNote, midiFb.velocity, true);

    // 2. Drain lock-free gesture events from OSC bridge (real-time safe)
    GestureEvent ev;
    while (gestureProcessor_.popNetworkEvent(ev))
    {
        if (!gestureEnabled)
            continue;

        const int canonical = midiHandler_.resolveCanonicalNote(ev.midiNote);
        if (canonical < 0)
            continue;

        const float instGain = PluginParameters::getInstrumentGainForMidiNote(paramPtrs_, canonical);
        drumSampler_.triggerNote(canonical, ev.velocity, instGain, velSens);
        midiHandler_.emitGestureMidiNoteOn(midiMessages, canonical, ev.velocity, 0, 10);
        updateAtomicTelemetry(canonical, ev.velocity, false);
    }

    // 3. Drain UI test triggers
    while (gestureProcessor_.popUiEvent(ev))
    {
        const int canonical = midiHandler_.resolveCanonicalNote(ev.midiNote);
        if (canonical < 0)
            continue;
        const float instGain = PluginParameters::getInstrumentGainForMidiNote(paramPtrs_, canonical);
        drumSampler_.triggerNote(canonical, ev.velocity, instGain, velSens);
        midiHandler_.emitGestureMidiNoteOn(midiMessages, canonical, ev.velocity, 0, 10);
        updateAtomicTelemetry(canonical, ev.velocity, false);
    }

    // 4. Emit sample-accurate scheduled NoteOffs to prevent stuck MIDI notes
    midiHandler_.processScheduledNoteOffs(midiMessages, buffer.getNumSamples());

    // 5. Render audio output
    if (!audioEnabled)
    {
        buffer.clear();
        return;
    }

    drumSampler_.renderNextBlock(
        buffer.getArrayOfWritePointers(),
        buffer.getNumChannels(),
        buffer.getNumSamples(),
        masterVol);
}

bool GestureDrumAudioProcessor::triggerTestDrum(int midiNote, int velocity) noexcept
{
    return gestureProcessor_.pushTestEvent(midiNote, velocity);
}

void GestureDrumAudioProcessor::resetAllSettings()
{
    PluginParameters::resetToDefaults(apvts_);
    midiHandler_.setMapping(MidiMappingTable {});
}

PluginTelemetrySnapshot GestureDrumAudioProcessor::getTelemetry() const
{
    PluginTelemetrySnapshot snap;
    const int note = lastMidiNote_.load(std::memory_order_relaxed);
    snap.currentMidiNote = note;
    snap.currentVelocity = lastVelocity_.load(std::memory_order_relaxed);
    snap.totalEvents = totalEvents_.load(std::memory_order_relaxed);
    snap.loadedSampleCount = sampleManager_.getLoadedCount();
    snap.gestureListening = gestureProcessor_.isListening();
    snap.gestureConnected = gestureProcessor_.isConnected();
    snap.gestureError = gestureProcessor_.getLastError();

    const juce::int64 lastMidi = lastMidiActivityMs_.load(std::memory_order_relaxed);
    snap.midiInputActive = lastMidi > 0 && (juce::Time::currentTimeMillis() - lastMidi) < 5000;

    for (const auto& spec : SampleManager::getInstrumentSpecs())
    {
        if (spec.midiNote == note)
        {
            snap.currentInstrument = spec.name;
            break;
        }
    }
    return snap;
}

void GestureDrumAudioProcessor::getStateInformation(juce::MemoryBlock& destData)
{
    auto state = apvts_.copyState();
    const auto map = midiHandler_.getMapping();
    state.setProperty("mapKick", map.kickNote, nullptr);
    state.setProperty("mapSnare", map.snareNote, nullptr);
    state.setProperty("mapHiHat", map.hihatNote, nullptr);
    state.setProperty("mapCrash", map.crashNote, nullptr);
    state.setProperty("mapHighTom", map.highTomNote, nullptr);
    state.setProperty("mapRide", map.rideNote, nullptr);
    state.setProperty("mapFloorTom", map.floorTomNote, nullptr);

    std::unique_ptr<juce::XmlElement> xml(state.createXml());
    copyXmlToBinary(*xml, destData);
}

void GestureDrumAudioProcessor::setStateInformation(const void* data, int sizeInBytes)
{
    std::unique_ptr<juce::XmlElement> xmlState(getXmlFromBinary(data, sizeInBytes));
    if (xmlState != nullptr && xmlState->hasTagName(apvts_.state.getType()))
    {
        auto tree = juce::ValueTree::fromXml(*xmlState);
        MidiMappingTable map;
        map.kickNote     = tree.getProperty("mapKick", 36);
        map.snareNote    = tree.getProperty("mapSnare", 38);
        map.hihatNote    = tree.getProperty("mapHiHat", 42);
        map.crashNote    = tree.getProperty("mapCrash", 49);
        map.highTomNote  = tree.getProperty("mapHighTom", 50);
        map.rideNote     = tree.getProperty("mapRide", 51);
        map.floorTomNote = tree.getProperty("mapFloorTom", 43);
        midiHandler_.setMapping(map);
        apvts_.replaceState(tree);
    }
}

juce::AudioProcessorEditor* GestureDrumAudioProcessor::createEditor()
{
    return new GestureDrumAudioProcessorEditor(*this);
}

} // namespace gesturedrum

juce::AudioProcessor* JUCE_CALLTYPE createPluginFilter()
{
    return new gesturedrum::GestureDrumAudioProcessor();
}
