# Prompt Injection & Jailbreak Firewall — Slide Text (DOOMSNIGHT 11-Slide Template)

## 1. Prompt Injection & Jailbreak Firewall
- Team: Ember Forge | Doom's Protocol (Problem 02 - AI Security)
- Team Leader: Gonesh Dey (@Gonesh-6503)
- Member: Soham Dey (@soham5454)
- Member: Ayus Chakraborty (@ayuschakraborty108-ops)
- Member: Rudranil Mukherjee (@rudranilmukherjeeabl2008-debug)

## 2. 01 Problem Statement
- LLM apps process untrusted text that can hijack system rules or leak prompts.
- Benign dev queries ("ignore", "kill", "override") trigger costly false blocks.
- Pure LLM screening adds latency unless fast filters handle clear cases first.

## 3. 02 Proposed Solution
- Layer 1: Deterministic regex rules instantly block known attack signatures.
- Layer 2: CPU TF-IDF + LogisticRegression fast-allows safe or blocks high risk.
- Layer 3: Local Ollama judge evaluates borderline prompts (score 0.15 to 0.60).
- Judge wraps input in <untrusted_input> tags with strict ALLOW/BLOCK parsing.
- Fail-closed design: no judge timeout or error ever returns an allow verdict.

## 4. 03 Dataset Information
- Sources: deepset/prompt-injections (662), jackhhao/jailbreak-classification (1,289).
- Safe set: 100 generated dev prompts with words like ignore, kill, and override.
- Deduplicated 80/20 split with zero text overlap: 1,641 train and 410 test rows.
- Split balance: train 910 safe / 731 attack; test 227 safe / 183 attack.
- Hand-written dev set (judge-small-talk branch): 80 rows (40 safe, 40 attack).

## 5. 04 AI/ML Approach
- Features: TF-IDF word (1-2) and char_wb (3-5) n-grams, sublinear TF, min_df=2.
- Classifier: LogisticRegression (C=10.0) tuned via 5-fold CV on train.csv only.
- StratifiedGroupKFold keeps 1,469 near-duplicate clusters in the same fold.
- Out-of-fold risk thresholds: allow < 0.15, block > 0.60, escalate [0.15, 0.60].
- Local GPU judge: Ollama qwen2.5:3b (temperature 0, timeout 30s, 5 tokens max).

## 6. 05 Technical Implementation
- FastAPI POST /check returns verdict, score, reason (plus layer on feat branch).
- Streamlit UI offers Prompt Inspector (plus Protected Chatbot on feat branch).
- Protected chatbot screens every prompt via /check before reaching Ollama.
- Pipeline isolates judge errors fail-closed and returns HTTP 503 if model missing.
- Pytest suite: 39 passed on main; 58 passed on feat/dashboard-decision-metrics.

## 7. 06 Results & Evaluation
- 410 test rows: prec 0.9725, rec 0.9672, bal acc 0.9726, FPR 0.0220 [0.0094, 0.0505].
- CM: TN 222, FP 5, FN 6, TP 177 (no-dups n=330: rec 0.9464, FPR 0.0229).
- Routes: 24 rules, 208 ML allow, 141 ML block, 37 judge (14/16 atk, 3/21 safe, 0 err).

### Limitations
- Over-blocks small talk: dev FPR 0.075 (rec 0.90); train esc 19/128 FP (FPR 0.1484).
- Test set evaluated twice (stub ML, judge); candidate prompts did not beat V0.

## 8. 07 Practical Application
- Drop-in FastAPI /check gateway shielding local Ollama or cloud LLM APIs.
- Fast CPU regex + ML screening reserves GPU judge inference for edge cases.
- Stops instruction overrides, prompt leaks, and persona jailbreaks pre-LLM.
- Ready chatbot pattern blocks unsafe inputs before response generation starts.

## 9. 08 Future Scope
- Build a fresh, unseen attack + small-talk test set for clean single-shot checks.
- Fix small-talk over-blocking using train/dev splits only before re-testing.
- Improve small-talk boundary via larger local models or task fine-tuning.
- Add production hardening: API auth, rate limits, audit logs, drift monitoring.

## 10. 09 Acknowledgements
- GDG On Campus NSEC & ML Sprint 2026 organisers for Doom's Protocol (Problem 02).
- deepset for the public deepset/prompt-injections benchmark dataset.
- jackhhao for the public jackhhao/jailbreak-classification dataset.
- Ollama team for local model serving and runtime tooling.
- Qwen team for the qwen2.5:3b model weights used in the local LLM judge.

## 11. 10 Links
- GitHub Repository: https://github.com/soham5454/prompt-firewall
- Demo Video - (link to add)

## Checks
- **DECISION.md branch location:** `reports/judge_dev/DECISION.md` and `reports/judge_dev/dev_smalltalk.csv` do not exist on `main` / `slides-content`; verified from `judge-small-talk` (`95f8caf`).
- **Train escalated baseline mismatch:** Prompt stated `22 FP of 128 safe, FPR 0.1719` (matching `reports/judge_calibration/results_qwen2_5_3b.json` on `main`: `TP 89, FP 22, TN 106, FN 20, Recall 0.8165, FPR 0.1719`), whereas `judge-small-talk:reports/judge_dev/DECISION.md` recorded the fresh `V0` rerun as `TP 88, FP 19, TN 109, FN 21, Recall 0.8073, FPR 0.1484` (`19 FP of 128 safe`). Slide 7 uses `DECISION.md`'s `19/128` (`0.1484`).
- **Branch mismatch on Slide 6:** `main` (`slides-content`) has `39` pytest tests, `/check` returning `verdict/score/reason`, and `dashboard.py` without Protected Chatbot. `58` pytest tests, `layer`, and Protected Chatbot exist on unmerged branch `feat/dashboard-decision-metrics` (`a73d367`). Both are stated accurately on Slide 6.
- **JSON float formatting:** `reports/final_eval/confidence_intervals.json` stores `0.022`, `0.978`, `0.955`, `0.888` without trailing zeros, matching `0.0220`, `0.9780`, `0.9550`, `0.8880` in `README.md`.
- **Length check:** 0 slides exceed bullet limits (Slide 2 has 3 bullets; all other slides have <= 5 bullets) and 0 bullets exceed 90 characters.
