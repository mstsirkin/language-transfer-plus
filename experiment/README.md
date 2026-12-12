# Streaming speaker detection experiment

## Decision

Use incremental profiles for live playback in a future test build. Keep the global detector as a comparator. Do not let a later global run silently overwrite a useful streaming result. In lessons 9 and 60 global average-link clustering isolated a single voice vector and grouped nearly everything else together. On lesson 90 both detectors returned no stops. Agreement alone cannot validate that case.

## Evidence

The desktop experiment covered 11 Complete Spanish lessons, 84.5 minutes of low-quality recordings. get.log records the lesson numbers and content hashes from Language Transfer. No lesson audio is bundled. The baseline used the Kotlin Build 25 detector and desktop build of the same FFmpeg wrapper. The Python replay consumed the model outputs in recording order. It simulated incremental release of stops without measuring performance on an Android device.

We tuned on lessons 2, 3, 6, 15, 30 and 50. We tested on 9, 35, 60, 80 and 90. A match is a one-to-one pair within 250 ms of the baseline stop. The objective counted a missing baseline stop three times as heavily as an additional one. Several parameter combinations tied across the 378 trials.

| Evaluation | Global | Incremental | Matched | Global only | Incremental only |
|---|---:|---:|---:|---:|---:|
| Tuning, 0.09 margin | 207 | 208 | 207 | 0 | 1 |
| Held out, 0.09 margin | 51 | 130 | 50 | 1 | 80 |
| All, after adjusting to 0.07 | 258 | 339 | 258 | 0 | 81 |

After seeing lesson 35, we selected the tied 0.07 margin. It recovered 88.473 seconds. This uses the held-out results and requires fresh testing. The 81 additional stops are one on lesson 2, 46 on lesson 9 and 34 on lesson 60. Of the 80 on 9 and 60, 77 allowed a pitch comparison and 71 showed a rise. Pitch is weak supporting evidence and can change within a single voice. A separate comparison to lesson 3 speaker centroids agreed with incremental assignments for 96 of 97 vectors on lesson 9 and 79 of 80 on lesson 60. The same embedding model generated those vectors. Neither test proves the stops were questions. Only lesson 3 has a full set of previously audited answer gaps here. All 30 stops fell inside those gaps. Lesson 2 also retained the reported short response near 142.4 seconds.

## Proposed settings

1. Process 10-second windows every 9 seconds. Within each window, order speakers by first speech. Seed the teacher from the first usable voice. Until the second speaker is enrolled, use a teacher cosine similarity cutoff of 0.20. Never force two distinct roles in each window.
2. Once both profiles exist, use the closer normalized profile. Update when the similarity advantage is at least 0.08, weighting by exclusive speech duration with a cap. Freeze published labels. A wrong first speaker can bias the rest of the lesson.
3. Merge overlapping votes. Retain the short-answer exception after 500 ms of actual quiet. For the extra gap test require 750 ms and opposing similarity margins of 0.07. Use no more than two seconds of speech on either side, plus 150 ms to confirm trailing silence.
4. Emit stops in the stable portion of each new window. Keep the overlap and one second of context pending until the next window. Flush at EOF. Actual playback should wait when it approaches an unanalysed section, especially after a seek. Cache results separately from the global detector.

The first window needs 10 seconds of audio, nominally 3.3 seconds of work at a constant 3x analysis rate. Across all stops the median required lookahead was 7.35 seconds of audio, the 95th percentile 11.87 and maximum 12.64. For lesson 3 the first stop was 5.521 seconds and was available at 10 seconds of decoded audio. The timing model excludes network, model startup, scheduling and thermal effects. A safe first trial should wait for a processed window and maintain a playback guard. Preprocessing on completed downloads could eliminate startup delay for saved lessons.

## Reproduction

Run these commands from this directory with Python and NumPy. No model download is required for replay. The data logs contain speaker model features. Keep these local.

    python tune.py
    python report.py
    python audit.py

The frozen 0.09 results are heldout.csv and heldout-stops.csv. The proposed 0.07 outputs are summary.csv and stops.csv. The split column records original assignment. Additional pitch analysis needs curl, FFmpeg and internet access. Run python fetch.py and then python pitch.py. The extra logs supply independent gap embeddings where global clustering failed to build both profiles. The local Kotlin harness files show how the observations were captured. The offline replay stores all observations but uses only completed windows for speaker decisions. This is a prototype, not a real-time Android benchmark.
