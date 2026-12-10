# Dataset and feature summary

Source SHA-256: `df1500146705305006ea506eeccc97f5c2e9593928d6650c503c4f5b5529d0bb`

## Cleaning
- Raw messages: 199,082
- Exact duplicate rows removed: 0
- Rows with conflicting timestamps: 0
- Rows with invalid time or risk: 0
- Quarantined events: 0

## Primary cohort
- 3-day cutoff: 8,694 events, 160 high endpoints (1.84%), 8,637 related groups, 19 missions.
- Median visible messages 11; median visible span 3.57 days; 2.4% of events have a single visible message (history levels then equal the latest value, SD and change are 0, rate and last change are missing).
- Related groups: 57 contain more than one event (largest has 2 events); the rest are single events.
- Majority-class accuracy would be 98.16%, which is why accuracy is not a headline metric.

## Chaser classes

| Class | Events | High | Prevalence |
| --- | ---: | ---: | ---: |
| DEBRIS | 5,120 | 91 | 1.78% |
| UNKNOWN | 2,491 | 67 | 2.69% |
| PAYLOAD | 964 | 1 | 0.10% |
| ROCKET BODY | 110 | 1 | 0.91% |
| TBA | 9 | 0 | 0.00% |

## Features
- 147 D input columns (97 snapshot + 50 history); 96 never missing, 0 missing in over half of events, 0 constant in this cohort.
- Constant columns are kept: the allowlist is fixed before evaluation, and imputers/encoders tolerate them.
- Missing indicators and one-hot encoding add model columns beyond these counts; they are fitted per training fold.

## Event eligibility (from the raw archive)

Cutoff rows each start from the events left after the first two rules.

| Step | Removed | Remaining |
| --- | ---: | ---: |
| events after cleaning | 0 | 15,321 |
| fewer than two messages | 225 | 15,096 |
| final message not within the last day before TCA | 4,142 | 10,954 |
| no message visible at 2 days | 922 | 10,032 |
| no message visible at 3 days | 1,566 | 9,388 |
| no message visible at 4 days | 2,260 | 8,694 |

Label-based counts here are cohort descriptions. No feature or setting was selected from them.
