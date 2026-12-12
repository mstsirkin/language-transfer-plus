# Android build 28 (2.5.0)

Install over build 27 on arm64 Android. Both decoder cache keys now end in v2. A turn without 100 ms of quiet containing the stop is rejected when the local speaker score following the boundary favors the teacher. The existing gap recovery and short-answer rules remain unchanged.

Run `python validation/regression28.py` with NumPy. The included feature caches allow offline replay against the 14 build 27 Android logs. Of 435 stops only 422133 ms in lesson 4 disappears. The next stop at 422753 ms remains. The older logs and decisions.csv are the build 27 baseline.

This incremental build uses the compiled Kotlin detector (Kotlin 2.1.20, language level 2.0, ONNX Runtime Android 1.22, D8 API 24) in the build 27 application with updated cache strings and manifest. The Hermes bundle is unchanged. See BUILD-27.md for full build instructions. Signature, alignment and ZIP integrity verified. No on-device test.

APK SHA-256 2bc8fc13e9c0b15c39bb89c1d079c4e844dc1b9697def2ee668c3da7fa5fb771
