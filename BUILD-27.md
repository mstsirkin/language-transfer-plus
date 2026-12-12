# Android test build 27 (2.4.9)

Install over Build 26 on arm64 Android. The package is org.languagetransfer.autopause and retains the Expo test signature. The native detector, playback controller and decoder were rebuilt incrementally. The existing Hermes bundle is unchanged. The native APK changes are in build27.patch relative to 4b0cfec. Version and test package metadata are in app.json. See docs/auto-pause.md for runtime behavior.

## Validation

The Kotlin detector and host build of the JNI decoder reproduced all 435 desktop reference timestamps across 14 Spanish lessons. These are regression results. Only a subset was manually labeled. Lesson 2 includes 142411 ms. Lesson 3 includes 5521 ms in the first publication. Run python validation/compare_results.py to compare the captured snapshots against decisions.csv. Each log line begins with the playback limit in milliseconds or result for the completed list. The reference scripts need separate feature caches and audio. No course recordings are included.

The host simulation of the controller passed startup, catch-up, automatic stop, manual resume, final publication and rewind. Android hardware, headset and background behavior remain untested. Lint passed. TypeScript passed with --types jest,node. The default type configuration lacks global, and the Expo Jest runtime failed during setup before any tests ran.

For the host test, extract the two new Kotlin files from the track-player patch into opt. Run validation/clock.py from that directory’s parent with a lab27 subdirectory, compile the generated Clock.kt with Kotlin and coroutines, and run ClockKt. For audio replay use validation/Run.kt with SpeakerPauseDetector.kt, replacing the Android Context model loader with a local speaker-models path and removing the Context constructor parameter and import. Compile with coroutines and ONNX Runtime 1.22.0, use the host libltff.so built with buildff.sh host and link.sh host, and pass one MP4 lesson per process.

## Native decoder

The bundled FFmpeg 7.1.3 tarball is unmodified from https://ffmpeg.org/releases/ffmpeg-7.1.3.tar.xz and SHA-256 f0bf043299db9e3caacb435a712fc541fbb07df613c4b893e8b77e67baf3adbe. See native/ltff/COPYING.LGPLv2.1 and NOTICE.txt. The app loads a replaceable shared library. To rebuild or modify it on Linux with Android NDK r27d, set ANDROID_NDK_HOME and run from native/ltff

```sh
tar xf ffmpeg-7.1.3.tar.xz
bash buildff.sh arm64
bash link.sh arm64
```

The resulting ff-arm64/libltff.so is copied by plugins/withSpeakerModels.js during Android prebuild. The bindings expect the original Java package and method names. Use the standard Expo release flow with minification disabled and arm64-v8a only. Use a local test signing key. A different signing key requires a separate package ID or removal of the existing installation.

```sh
npm ci
npx expo prebuild --platform android --no-install
cd android
./gradlew :app:assembleRelease -PreactNativeArchitectures=arm64-v8a
```

For local testing, check the repository signing plugin before building. This clean Gradle build was not run here. The packaged application was verified with apksigner, zipalign, DEX checksum and ZIP integrity tests. No phone playback test was available. The included models retain the separate licensing described in speaker-models.
