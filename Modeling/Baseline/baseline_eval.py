# baseline_eval.py

import pandas as pd
from pathlib import Path
from baseline_normalizer import normalize

def word_error_rate(ref, hyp):
    r = ref.split()
    h = hyp.split()
    dp = [[0]*(len(h)+1) for _ in range(len(r)+1)]
    for i in range(len(r)+1):
        dp[i][0] = i
    for j in range(len(h)+1):
        dp[0][j] = j
    for i in range(1, len(r)+1):
        for j in range(1, len(h)+1):
            cost = 0 if r[i-1] == h[j-1] else 1
            dp[i][j] = min(
                dp[i-1][j] + 1,
                dp[i][j-1] + 1,
                dp[i-1][j-1] + cost
            )
    return dp[-1][-1] / max(1, len(r))

SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = SCRIPT_DIR.parent.parent
TEST_PATH = PROJECT_ROOT / "Data set" / "Final_Output" / "test.csv"

df = pd.read_csv(TEST_PATH)

wers = []
exact = 0

for _, row in df.iterrows():
    pred = normalize(row["noisy"])
    ref = row["normalized"]
    wers.append(word_error_rate(ref, pred))
    if pred == ref:
        exact += 1

print("Baseline WER:", sum(wers)/len(wers))
print("Baseline Exact Match %:", exact/len(df)*100)
