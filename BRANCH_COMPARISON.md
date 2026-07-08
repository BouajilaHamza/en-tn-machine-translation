# Branch Comparison: Main vs claude/modal-apps-bugs-yhcuox

## Current Main Branch
- **Data**: 10,387 train / 250 val / 250 test (53-56% single-word)
- **Target**: ACL workshop
- **Primary metric**: BLEU (5.59 on SFT)
- **Issue**: Mixed lexicon + sentences → BLEU unreliable

## New Branch Recommendation
- **Data**: 1,994 sentence-train / 300 val / 400 test (multi-word only)
- **Target**: ArabicNLP (SIGARAB) at EMNLP/ACL 2026
- **Primary metric**: Dialect fidelity (Tunisian classifier %)
- **Key insight**: "Accuracy Paradox" — BLEU rewards MSA collapse

## What New Branch Adds
1. `build_dataset.py` — provenance-aware builder with sentence/lexical split
2. `data_v2/` — clean sentence-level data + metadata
3. `writing-plans/arabicnlp-dpo-dialect-fidelity.md` — full paper strategy

## Critical Differences
| Aspect | Main (current) | New Branch |
|--------|----------------|------------|
| Data validity | Mixed lexicon+sentences | Sentence-only for MT |
| BLEU meaning | Unreliable (1-word targets) | Secondary metric |
| Novelty claim | "First DPO for MT" (false) | "Dialect fidelity via self-supervised DPO" |
| Acceptance odds | Unknown | 41% at ArabicNLP |

## My Recommendation

**MERGE the new branch's data strategy and paper framing.**

Reasons:
1. **Data problem is real**: 53% single-word makes BLEU meaningless. Reviewers will catch this.
2. **New framing is stronger**: "Dialect fidelity" is a sharper contribution than "first DPO for MT"
3. **ArabicNLP is achievable**: 41% acceptance rate, perfect scope match
4. **Current SFT results are still valid**: Can re-run on sentence-level data

## Immediate Actions
1. Merge `build_dataset.py` and `data_v2/` from new branch
2. Re-run SFT → DPO on sentence-level data (1,994 pairs)
3. Implement dialect fidelity classifier metric
4. Rewrite paper with new framing
