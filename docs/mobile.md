# Mobile app (Android) and QR pairing

VoiceRT on Android is a thin client: the phone connects over the same Wi-Fi to
the VoiceRT backend running on your PC. It does not bundle the Python backend
or model weights.

## Pair a phone (PC -> phone)

1. On the PC start VoiceRT desktop (it spawns `python -m src.server --host 0.0.0.0`)
   or run `PYTHONPATH=. .venv/bin/python -m src.server --host 0.0.0.0`.
2. Open **Settings -> Connection** on the PC, or press the QR button in the
   top bar. A one-time QR code and link are shown.
3. In VoiceRT on the phone, tap **Scan QR code** and point at the PC screen
   (or expand **Enter address + pairing code**).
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
cd src/tauri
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
