# Bug Fix Report – Malligai Fibernet

## Overview

Six intentional bugs were identified and fixed in `ml_utils.py`. Each bug was tested before the fix was implemented. Separate Git commits were created for each correction.

## Bug Fix Summary

| Bug | Cause | Fix | How it was identified |
|---|---|---|---|
| 1. Yes/No normalization | Labels were looked up without removing spaces or normalizing case. | Used `strip().lower()` before lookup. | Test with mixed-case and space-padded labels. |
| 2. Data leakage | Scaler was fitted before splitting the dataset. | Split data first and fit the scaler only on training data. | Test checked training and testing split and training mean. |
| 3. Threshold equality | Probability equal to the threshold was classified as 0. | Changed comparison from `>` to `>=`. | Test with probability exactly 0.5. |
| 4. Confusion matrix order | False positives and false negatives were counted incorrectly. | Corrected the conditions to return `(tn, fp, fn, tp)`. | Test with known actual and predicted labels. |
| 5. Zero denominator | Precision and recall caused division-by-zero errors. | Return `0.0` when the respective denominator is zero. | Test with all-negative actual and predicted labels. |
| 6. Incorrect F1 score | Arithmetic mean was used instead of harmonic mean. | Implemented the harmonic mean formula and zero handling. | Test using precision 0.75 and recall 0.50. |

## Testing

- Added tests for all six bug fixes.
- Added tests for data cleaning, text classification, model training and prediction.
- Used `pytest.raises` to test invalid label handling.
- Executed the complete test suite.

**Final result:** 15 tests passed, 0 failed.

## Conclusion

All six intentional bugs were corrected using a test-first approach. Each fix was committed separately using Git. Additional tests were added to verify the ticket classification pipeline and prediction behaviour.