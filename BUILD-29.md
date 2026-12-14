# Android 2.5.1 (29)

Install over build 28 on arm64 Android. Both decoder cache keys advance from v2 to v3, so old results are recomputed on next use.

The detector still accepts a teacher score of at least 0.07 followed by a student score at or below -0.07 across 750 ms or more of quiet. When the first score is strictly between -0.07 and 0.07, recovery now requires at least 1000 ms of quiet and a student score at or below -0.35. A clear student before the gap still fails recovery. Place the stop 200 ms into the gap. Normal turn detection is unchanged.

Run `python -B validation/regression29.py` with NumPy for 14 archived lessons (434 stops unchanged from build 28) and the boundary cases. Lesson 5 desktop Kotlin replay used the bundled models, file-based asset loading and FFmpeg mono 16 kHz float PCM. Both versions now pause before "Quiero celebrar" at about 0:56.84. These tests do not exercise Android playback. The JavaScript tools were unavailable in this workspace.

This APK uses an incremental build as in BUILD-28.md. The detector was compiled against Android, converted with D8 and substituted in classes2.dex of build 28. Updated both cache keys and the manifest, kept the existing Hermes bundle and native dependencies, aligned and signed with the matching debug certificate. See BUILD-27.md for a full source build.

APK SHA-256 8ae716bd953f8c496d284fd1327db6a9c8dd329503992f36e595cb6e0034058e
