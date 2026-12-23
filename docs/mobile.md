# Mobile apps (iOS and Android), standalone chat, and optional QR pairing

VoiceRT on Android and iOS works standalone: chat runs directly against the
OpenCode API (OpenCode Go endpoint, default free model `subq-savant-1.4-free`)
through a native Tauri command, with the key, model and conversation history
stored on the device. Pairing over the same Wi-Fi with a PC is optional and
unlocks voice mode, tools and local models. The phone does not bundle the
Python backend or model weights.

## iOS

The iOS companion uses the same standalone OpenCode chat and optional LAN
pairing. `src-tauri/tauri.ios.conf.json` clears the desktop backend resources
so the app ships without the Python runtime.

### Unsigned .ipa

Each release attaches `VoiceRT_<version>_unsigned.ipa`, built in CI with
`tauri ios build --no-sign`. It is not signed for the App Store or for a
device; install it by re-signing with your Apple ID (Xcode, Apple
Configurator, Sideloadly, AltStore) or build from source below.

### Build from source

Prerequisites: macOS with Xcode, `xcodegen`, `cocoapods`, Rust with the iOS
target, and Node 22.

```bash
rustup target add aarch64-apple-ios
brew install xcodegen cocoapods
cd src/frontend
npm ci
npm run ios:init
```

Add microphone and camera usage descriptions to the generated
`Info.plist` under `src-tauri/gen/apple/<App>_iOS/Info.plist` (CI applies the
same entries with PlistBuddy):

- `NSMicrophoneUsageDescription` — VoiceRT records your voice for dictation and calls.
- `NSCameraUsageDescription` — VoiceRT scans pairing QR codes with the camera.

Then build the unsigned IPA or run on a device/simulator:

```bash
npm run ios:build -- --no-sign   # gen/apple/build/arm64/VoiceRT.ipa
npm run ios:dev
```

Pair the phone with a desktop backend over LAN as described below; the iOS
shell grants microphone and camera permission requests from the WebView.

## Standalone OpenCode chat

Open **Settings -> OpenCode** on the phone to paste an API key and pick a model.
Configuration stays in the device's local storage. For a ready-to-use debug APK
built from this machine, pass the key at build time (never commit it):

```bash
cd src/frontend
VITE_OPENCODE_API_KEY=oc_sk_... VITE_OPENCODE_MODEL=subq-savant-1.4-free npm run android:build -- --debug
```

Requests target the OpenCode Go endpoint
(`https://opencode.ai/inference/go/openai/v1`) and send an
`x-opencode-session` header, as OpenCode Go requires. `subq-savant-1.4-free`
is included with the provided key; other Go models need Go credits. The PC
backend reads `OPENCODE_API_KEY` from the environment, OS keychain or its
gitignored `.env`.

## Pair a phone (optional, PC -> phone)

1. On the PC start VoiceRT desktop (it spawns `python -m src.server --host 0.0.0.0`)
   or run `PYTHONPATH=. .venv/bin/python -m src.server --host 0.0.0.0`.
2. Open **Settings -> Connection** on the PC, or press the QR button in the
   top bar. A one-time QR code and link are shown.
3. In VoiceRT on the phone, open **Settings -> Connection (optional)** and tap
   **Scan QR code** toward the PC screen (or expand **Enter address + pairing
   code**).
4. The code is single-use and expires in 5 minutes. The phone exchanges it
   for a persistent device token and stores it locally.

The QR payload is `http://<pc-ip>:8004/pair#token=<code>`. Both devices must be
on the same network, and the PC firewall must allow TCP port 8004.

## LAN protection

When the backend binds `0.0.0.0`, requests and WebSockets from non-loopback
clients need `Authorization: Bearer <device-token>` (or `?token=` for
WebSockets). Exceptions are `GET /health` and `POST /pair/claim`; `POST
/pair/new` is refused off-loopback so only the PC can mint pairing codes.
Device tokens are stored hashed in `<config-dir>/paired.json` (mode 0600) and
expire after 30 days. Localhost traffic stays unrestricted.

## Build the Android app

Prerequisites: Rust Android targets, JDK 17, Android SDK (platform + build
tools) and NDK, with `JAVA_HOME`, `ANDROID_HOME` and `NDK_HOME` set.

```bash
rustup target add aarch64-linux-android armv7-linux-androideabi i686-linux-android x86_64-linux-android
cd src/frontend
npm ci
npm run android:init
```

After `android:init` creates `src-tauri/gen/android/`, add camera and
microphone permissions to `src-tauri/gen/android/app/src/main/AndroidManifest.xml`
(inside `<manifest>`):

```xml
<uses-permission android:name="android.permission.INTERNET" />
<uses-permission android:name="android.permission.RECORD_AUDIO" />
<uses-permission android:name="android.permission.CAMERA" />
```

Then run on a connected device/emulator or build an APK:

```bash
npm run android:dev
npm run android:build
```

`src-tauri/tauri.android.conf.json` removes the desktop `backend-dist`
resources from the Android bundle; `src-tauri/src/main.rs` grants
WebView microphone and camera permission requests.
