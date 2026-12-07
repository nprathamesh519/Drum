#include "PresetManager.h"
#include "PluginParameters.h"

namespace gesturedrum
{

PresetManager::PresetManager(juce::AudioProcessorValueTreeState& apvts,
                             MidiEventHandler& midiHandler)
    : apvts_(apvts), midiHandler_(midiHandler)
{
    addEmbeddedBuiltinsIfMissing();
}

void PresetManager::addEmbeddedBuiltinsIfMissing()
{
    auto hasName = [this](const juce::String& name)
    {
        for (const auto& p : presets_)
            if (p.name == name)
                return true;
        return false;
    };

    auto addBuiltin = [&](const juce::String& name,
                          float master, float kick, float snare, float hihat,
                          float tom, float crash, float ride, float velSens)
    {
        if (hasName(name))
            return;
        DrumPreset p;
        p.name = name;
        p.isBuiltin = true;
        p.parameters = {
            { ParamIds::masterVolume, master },
            { ParamIds::kickVolume, kick },
            { ParamIds::snareVolume, snare },
            { ParamIds::hihatVolume, hihat },
            { ParamIds::tomVolume, tom },
            { ParamIds::crashVolume, crash },
            { ParamIds::rideVolume, ride },
            { ParamIds::velocitySensitivity, velSens },
            { ParamIds::midiInputEnabled, 1.0f },
            { ParamIds::gestureInputEnabled, 1.0f },
            { ParamIds::audioOutputEnabled, 1.0f },
        };
        presets_.push_back(std::move(p));
    };

    addBuiltin("Default Drum Kit",    0.85f, 1.00f, 1.00f, 0.95f, 1.00f, 0.90f, 0.90f, 1.00f);
    addBuiltin("Rock Drum Kit",       0.95f, 1.15f, 1.15f, 0.90f, 1.10f, 1.05f, 0.95f, 1.15f);
    addBuiltin("Electronic Drum Kit", 0.90f, 1.20f, 1.05f, 1.00f, 0.95f, 0.85f, 0.85f, 0.85f);
    addBuiltin("Soft Drum Kit",       0.75f, 0.85f, 0.80f, 0.75f, 0.85f, 0.70f, 0.75f, 1.30f);
}

bool PresetManager::parsePresetJson(const juce::File& file,
                                    bool isBuiltin,
                                    DrumPreset& outPreset)
{
    const juce::var parsed = juce::JSON::parse(file);
    if (!parsed.isObject())
        return false;

    auto* obj = parsed.getDynamicObject();
    if (obj == nullptr || !obj->hasProperty("name"))
        return false;

    outPreset.name = obj->getProperty("name").toString();
    outPreset.isBuiltin = isBuiltin;
    outPreset.sourceFile = file;

    if (auto* paramsObj = obj->getProperty("parameters").getDynamicObject())
    {
        for (const auto& kv : paramsObj->getProperties())
        {
            const float val = kv.value.isBool()
                ? (static_cast<bool>(kv.value) ? 1.0f : 0.0f)
                : static_cast<float>(static_cast<double>(kv.value));
            outPreset.parameters[kv.name.toString()] = val;
        }
    }

    if (auto* mapObj = obj->getProperty("midi_mapping").getDynamicObject())
    {
        auto readNote = [mapObj](const char* key, int fallback)
        {
            return mapObj->hasProperty(key)
                ? juce::jlimit(0, 127, static_cast<int>(mapObj->getProperty(key)))
                : fallback;
        };
        outPreset.midiMapping.kickNote     = readNote("kick", 36);
        outPreset.midiMapping.snareNote    = readNote("snare", 38);
        outPreset.midiMapping.hihatNote    = readNote("hihat", 42);
        outPreset.midiMapping.crashNote    = readNote("crash", 49);
        outPreset.midiMapping.highTomNote  = readNote("high_tom", 50);
        outPreset.midiMapping.rideNote     = readNote("ride", 51);
        outPreset.midiMapping.floorTomNote = readNote("floor_tom", 43);
    }

    return true;
}

void PresetManager::scanPresets(const juce::File& builtinPresetsDir,
                                const juce::File& userPresetsDir)
{
    presets_.clear();

    if (builtinPresetsDir.isDirectory())
    {
        for (const auto& f : builtinPresetsDir.findChildFiles(juce::File::findFiles, false, "*.json"))
        {
            DrumPreset p;
            if (parsePresetJson(f, true, p))
                presets_.push_back(std::move(p));
        }
    }

    addEmbeddedBuiltinsIfMissing();

    if (userPresetsDir.isDirectory())
    {
        for (const auto& f : userPresetsDir.findChildFiles(juce::File::findFiles, false, "*.json"))
        {
            DrumPreset p;
            if (parsePresetJson(f, false, p))
                presets_.push_back(std::move(p));
        }
    }
}

juce::StringArray PresetManager::getPresetNames() const
{
    juce::StringArray names;
    for (const auto& p : presets_)
        names.add(p.isBuiltin ? p.name : (p.name + " (User)"));
    return names;
}

bool PresetManager::loadPresetByIndex(int index)
{
    if (index < 0 || index >= static_cast<int>(presets_.size()))
        return false;

    const auto& preset = presets_[static_cast<size_t>(index)];
    for (const auto& kv : preset.parameters)
    {
        if (auto* param = apvts_.getParameter(kv.first))
            param->setValueNotifyingHost(param->convertTo0to1(kv.second));
    }

    midiHandler_.setMapping(preset.midiMapping);
    currentIndex_ = index;
    return true;
}

bool PresetManager::loadPresetByName(const juce::String& name)
{
    for (size_t i = 0; i < presets_.size(); ++i)
    {
        if (presets_[i].name.equalsIgnoreCase(name))
            return loadPresetByIndex(static_cast<int>(i));
    }
    return false;
}

bool PresetManager::saveUserPreset(const juce::String& name,
                                   const juce::File& userPresetsDir)
{
    const juce::String cleanName = name.trim();
    if (cleanName.isEmpty())
        return false;

    // Protect built-in presets from accidental overwrite.
    for (const auto& existing : presets_)
    {
        if (existing.isBuiltin && existing.name.equalsIgnoreCase(cleanName))
            return false;
    }

    userPresetsDir.createDirectory();
    const juce::String safeFile = juce::File::createLegalFileName(
        cleanName.toLowerCase().replaceCharacter(' ', '_')) + ".json";
    const juce::File targetFile = userPresetsDir.getChildFile(safeFile);

    auto* root = new juce::DynamicObject();
    root->setProperty("name", cleanName);
    root->setProperty("builtin", false);

    auto* paramsObj = new juce::DynamicObject();
    for (auto* param : apvts_.processor.getParameters())
    {
        if (auto* paramWithId = dynamic_cast<juce::AudioProcessorParameterWithID*>(param))
        {
            const float val = paramWithId->convertFrom0to1(paramWithId->getValue());
            paramsObj->setProperty(paramWithId->paramID, val);
        }
    }
    root->setProperty("parameters", juce::var(paramsObj));

    const auto map = midiHandler_.getMapping();
    auto* mapObj = new juce::DynamicObject();
    mapObj->setProperty("kick", map.kickNote);
    mapObj->setProperty("snare", map.snareNote);
    mapObj->setProperty("hihat", map.hihatNote);
    mapObj->setProperty("crash", map.crashNote);
    mapObj->setProperty("high_tom", map.highTomNote);
    mapObj->setProperty("ride", map.rideNote);
    mapObj->setProperty("floor_tom", map.floorTomNote);
    root->setProperty("midi_mapping", juce::var(mapObj));

    if (!targetFile.replaceWithText(juce::JSON::toString(juce::var(root), true)))
        return false;

    DrumPreset saved;
    if (parsePresetJson(targetFile, false, saved))
    {
        presets_.push_back(std::move(saved));
        currentIndex_ = static_cast<int>(presets_.size()) - 1;
    }
    return true;
}

} // namespace gesturedrum
