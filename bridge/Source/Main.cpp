#include "BridgeService.h"
#include <iostream>
#include <csignal>
#include <atomic>

namespace
{
std::atomic<bool> gRunning { true };

void handleSignal(int)
{
    gRunning.store(false);
}
} // namespace

int main(int argc, char* argv[])
{
    juce::ScopedJuceInitialiser_GUI juceInit;
    gesturedrum::BridgeConfig cfg;

    for (int i = 1; i < argc; ++i)
    {
        const juce::String arg(argv[i]);
        if (arg == "--list-midi")
        {
            const auto devs = gesturedrum::BridgeService::listMidiOutputDevices();
            std::cout << "Available MIDI Output Devices:\n";
            for (const auto& d : devs)
                std::cout << "  - " << d << "\n";
            return 0;
        }
        if (arg == "--listen-port" && i + 1 < argc)
            cfg.listenPort = juce::String(argv[++i]).getIntValue();
        else if (arg == "--plugin-osc-port" && i + 1 < argc)
            cfg.forwardOscPort = juce::String(argv[++i]).getIntValue();
        else if (arg == "--midi-out" && i + 1 < argc)
            cfg.midiOutNameFilter = juce::String(argv[++i]);
        else if (arg == "--midi-channel" && i + 1 < argc)
            cfg.midiChannel = juce::jlimit(1, 16, juce::String(argv[++i]).getIntValue());
    }

    std::signal(SIGINT, handleSignal);
    std::signal(SIGTERM, handleSignal);

    gesturedrum::BridgeService bridge;
    if (!bridge.start(cfg))
    {
        std::cerr << "[GestureDrumBridge] Failed to bind OSC UDP port " << cfg.listenPort << "\n";
        return 1;
    }

    const auto initStats = bridge.getStats();
    std::cout << "[GestureDrumBridge] Listening on UDP :" << cfg.listenPort << "\n";
    std::cout << "[GestureDrumBridge] Forwarding OSC to " << cfg.forwardHost << ":" << cfg.forwardOscPort << "\n";
    if (initStats.midiOutConnected)
        std::cout << "[GestureDrumBridge] MIDI Output connected: " << initStats.midiOutDeviceName << "\n";
    else
        std::cout << "[GestureDrumBridge] No matching MIDI Output ('" << cfg.midiOutNameFilter
                  << "') found; forwarding via OSC only.\n";

    std::cout << "[GestureDrumBridge] Press Ctrl+C to exit.\n";
    while (gRunning.load())
    {
        juce::MessageManager::getInstance()->runDispatchLoopUntil(100);
    }

    bridge.stop();
    return 0;
}
