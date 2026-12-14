"""Run the archived replay and test the uncertain-prompt exception."""
import regression28
from compare import recover_gap

# Spanish 5, both audio variants
assert recover_gap(2187*16, -.05292668, -.50754)
assert recover_gap(2190*16, .0683998, -.4746395)
# Spanish 30, student hesitates within the answer
assert not recover_gap(804*16, -.069, -.564)
assert not recover_gap(15999, 0, -.5)
assert recover_gap(16000, 0, -.35)
assert not recover_gap(16000, 0, -.349)
assert not recover_gap(32000, -.07, -.6)
assert recover_gap(12000, .07, -.07)
print("Passed gap recovery cases.")
