# TakeMeter — NBA Content Classifier

Fine-tuned DistilBERT classifier for NBA basketball content, compared against a Groq zero-shot baseline (LLaMA 3.3 70B).

---

## What It Does

TakeMeter classifies NBA articles and posts into three categories:

| Label | Description |
|---|---|
| `news_transactions` | Factual NBA updates: trades, injuries, signings, league announcements |
| `game_discussion_analysis` | Game recaps, player/team stats, tactical analysis, playoff discussions |
| `opinion_debate_community` | Hot takes, rankings, legacy debates, fan opinion |

Label definitions and annotation decisions are documented in `planning.md`.

---

## Dataset

**Source:** Public NBA RSS feeds — ESPN, Google News, CBS Sports, HoopsHype, Bleacher Report, The Ringer. Collected via `collect_and_label.py`. Initial labels assigned by Groq (LLaMA 3.3 70B) and manually reviewed; the `llm_label` column tracks AI-assigned labels.

**Size:** 175 labeled examples — **Split:** 70% train / 15% validation / 15% test (stratified, n=27 test)

| Label | Count | % |
|---|---|---|
| `news_transactions` | 79 | 45% |
| `game_discussion_analysis` | 58 | 33% |
| `opinion_debate_community` | 38 | 22% |

### Difficult Annotation Cases

These three examples were genuinely ambiguous during manual review and required an explicit labeling decision.

**Case 1 — Transaction vocabulary inside a ranking piece**

> "Ranking top 40 NBA free agents: Austin Reaves, Jalen Duren, LeBron James top list for 2026 offseason"

Could be `news_transactions` (discusses free agents by name, which is transaction territory) or `opinion_debate_community` (a ranking is inherently subjective — no two analysts would produce the same list). **Decision: `opinion_debate_community`.** The primary purpose is to rank and evaluate, not to report a signing or agreement. The free-agent vocabulary is context, not content — nobody is reported to have signed anything.

**Case 2 — Analysis of a transaction vs. reporting a transaction**

> "Explaining the Bucks' bold decision to use the stretch provision on Damian Lillard and sign Myles Turner"

Could be `news_transactions` (a real roster move involving real players) or `game_discussion_analysis` (the word "explaining" signals that the post evaluates the move rather than reports it). **Decision: `game_discussion_analysis`.** The transaction already happened — the post is not informing the reader that it occurred, it is analyzing whether the team made the right call. The key signal is the evaluative framing ("bold decision") and the explanatory verb ("explaining"), not the transaction itself.

**Case 3 — Question-format opinion vs. news preview**

> "10 biggest questions for NBA offseason: Where will Giannis land? How do Spurs rebound? What's next for LeBron?"

Could be `news_transactions` (discusses free agency and roster moves about named players) or `opinion_debate_community` (all questions are speculative — no answers are reported, only possibilities debated). **Decision: `opinion_debate_community`.** Every question is unanswered and hypothetical. The post invites the reader to form an opinion rather than informing them of a fact. If any of those questions had been answered ("Giannis has agreed to a deal with..."), it would be news. The question format itself is the deciding signal.

---

## Model

- **Architecture:** `distilbert-base-uncased` with a 3-class classification head
- **Fine-tuning hyperparameters:**

| Parameter | Value |
|---|---|
| Epochs | 10 |
| Learning rate | 1e-5 |
| Train batch size | 8 |
| Eval batch size | 32 |
| Weight decay | 0.01 |
| Warmup steps | 100 |
| Max token length | 256 |

Epochs were increased from the default 3 to 10 after observing that validation accuracy was still improving. Batch size was reduced from 16 to 8 to produce more frequent gradient updates on the small dataset.

---

## Evaluation Results

### Overall Accuracy

| Model | Accuracy |
|---|---|
| Zero-shot baseline (Groq LLaMA 3.3 70B) | **92.59%** |
| Fine-tuned DistilBERT | **81.48%** |
| Difference | -11.11% |

The Groq zero-shot baseline outperformed the fine-tuned model. This is discussed in the reflection section.

### Baseline Prompt

The baseline used the following system prompt with `llama-3.3-70b-versatile` at temperature 0, max 20 tokens. Each test example was passed as a user message ("Classify this post: [text]") and the raw response was matched against the label strings.

```
You are a content classifier for NBA basketball content. Assign EXACTLY ONE label.

LABELS:

news_transactions
  Content reporting factual NBA updates: trades, free-agent signings, injuries,
  suspensions, contract extensions, coaching changes, league announcements.
  Primary goal: inform about a recent event, not analyze or debate it.
  Example: "Charania: The Lakers have agreed to a two-year deal with veteran guard Marcus Smart."

game_discussion_analysis
  Content analyzing games, player or team performances, statistics, tactics,
  highlights, season outlooks, playoff discussions, or draft analysis.
  Primary goal: evaluate or understand basketball performance.
  Example: "Breakdown of how OKC's switching defense neutralized Golden State's off-ball movement in Game 4."

opinion_debate_community
  Content with hot takes, rankings, player comparisons, legacy debates,
  hypothetical scenarios, or fan discussion meant to spark disagreement.
  Primary goal: express an opinion or invite debate, not report facts.
  Example: "Unpopular opinion: Nikola Jokic is already a top-5 player of all time and it's not even close."

DECISION RULES FOR AMBIGUOUS CONTENT:
- If the main goal is reporting a new event → news_transactions
- If the main goal is evaluating or explaining performance → game_discussion_analysis
- If the main goal is expressing opinion or sparking debate → opinion_debate_community
- A trade story that also analyzes championship odds → news_transactions (event first)
- A stat piece framed as "this proves X is GOAT" → opinion_debate_community

Respond with ONLY the label name, exactly as written. No explanation, no punctuation, no quotes.
Valid responses: news_transactions | game_discussion_analysis | opinion_debate_community
```

### Per-Class Metrics — Baseline (Groq)

| Class | Precision | Recall | F1 |
|---|---|---|---|
| `news_transactions` | 0.86 | 1.00 | 0.92 |
| `game_discussion_analysis` | 1.00 | 0.89 | 0.94 |
| `opinion_debate_community` | 1.00 | 0.83 | 0.91 |
| **Macro average** | **0.95** | **0.91** | **0.92** |

### Per-Class Metrics — Fine-Tuned DistilBERT

Derived from the confusion matrix (test set, n=27):

| Class | Precision | Recall | F1 |
|---|---|---|---|
| `news_transactions` | 0.71 | 1.00 | 0.83 |
| `game_discussion_analysis` | 1.00 | 0.78 | 0.88 |
| `opinion_debate_community` | 1.00 | 0.50 | 0.67 |
| **Macro average** | **0.90** | **0.76** | **0.79** |

**Macro F1: 0.79** — above the 0.70 minimum threshold. All individual class F1 scores exceed the 0.65 floor, meeting minimum deployment criteria.

---

## Confusion Matrix — Fine-Tuned Model

Rows = true label, columns = predicted label.

| Actual \ Predicted | news_transactions | game_discussion_analysis | opinion_debate_community |
|---|---|---|---|
| **news_transactions** | **12** | 0 | 0 |
| **game_discussion_analysis** | 2 | **7** | 0 |
| **opinion_debate_community** | 3 | 0 | **3** |

![Confusion Matrix](confusion_matrix.png)

All 5 errors involve `news_transactions` as the predicted class. The model never confuses `game_discussion_analysis` with `opinion_debate_community` or vice versa.

---

## Training Progress

| Epoch | Val Accuracy | Val Loss |
|---|---|---|
| 1 | 19.2% | 1.135 |
| 2 | 19.2% | 1.107 |
| 3 | 57.7% | 1.064 |
| 4 | 61.5% | 1.002 |
| 5 | 65.4% | 0.939 |
| 6 | 73.1% | 0.825 |
| 7 | 76.9% | 0.735 |
| 8 | 76.9% | 0.676 |
| 9 | 76.9% | 0.638 |
| **10** | **80.8%** | **0.626** |

No overfitting was observed — validation accuracy and loss both improved monotonically. Epoch 10 was the best checkpoint and was used for evaluation.

---

## Failure Analysis

**Total wrong predictions: 5 / 27**

All errors share a directional pattern: opinion-oriented or analytical posts predicted as `news_transactions`. The model never made the reverse error.

### Failure 1 — Rankings Mistaken for News (confidence: 0.73)

**Post:** "Ranking top 40 NBA free agents: Austin Reaves, Jalen Duren, LeBron James top list for 2026 offseason — While the trade market dominates the offseason, there's still plenty of talent to be found in free..."  
**True label:** `opinion_debate_community` | **Predicted:** `news_transactions`

Rankings are fundamentally opinion-based content, but this example is saturated with free-agency vocabulary ("free agents," "offseason," player names) that the model strongly associates with transaction reporting. The word "Ranking" at the start should signal opinion, but the model appears to weight the body content — which reads like a roster analysis — more heavily than the framing word. More training examples pairing free-agency vocabulary with an opinion label would help close this gap.

### Failure 2 — Speculative Analysis Mistaken for News (confidence: 0.47)

**Post:** "Phoenix isn't the only team that may need to take a patient offseason approach — Luka Doncic and the Los Angeles Lakers are in a similar position."  
**True label:** `opinion_debate_community` | **Predicted:** `news_transactions`

This is the model's least confident wrong prediction (0.47), reflecting genuine ambiguity. The post discusses specific teams and offseason decisions — topics that appear constantly in transaction reporting. The opinion signal is subtle: "may need to take a patient approach" is evaluative language, not a reported fact. The model did not learn to distinguish hedged evaluative statements from factual reporting, likely because both appear in similar sentence structures in the training data.

### Failure 3 — Analysis of a Transaction Mistaken for News (confidence: 0.83)

**Post:** "Explaining the Bucks' bold decision to use the stretch provision on Damian Lillard and sign Myles Turner - CBS Sports"  
**True label:** `game_discussion_analysis` | **Predicted:** `news_transactions`

This is the most concerning failure — the model is highly confident (0.83) despite being wrong. The post's purpose is clearly analytical ("Explaining... bold decision"), but it discusses a real transaction with real player and team names. The model appears to key on "stretch provision," "Damian Lillard," and "sign Myles Turner" — all strongly associated with `news_transactions` — while ignoring the explanatory framing. This suggests a shallow keyword heuristic that is most brittle when analytical content is written about newsworthy events.

### Failure 4 — Question-Framed Opinion Mistaken for News (confidence: 0.43)

**Post:** "10 biggest questions for NBA offseason: Where will Giannis land? How do Spurs rebound? What's next for LeBron? — Less than a week after the Knicks won the title, we've already moved into free agency an..."  
**True label:** `opinion_debate_community` | **Predicted:** `news_transactions`

Question-framed opinion pieces are a common format in sports journalism and a genuine edge case. The questions ("Where will Giannis land?", "What's next for LeBron?") are speculative — nobody knows the answers — but the vocabulary (player names, team names, "free agency") maps directly onto news reporting. The model correctly scores low confidence (0.43), but still predicts the wrong label. The fix here is more question-framed examples in the `opinion_debate_community` training set.

### Failure 5 — Graded Analysis Mistaken for News (confidence: 0.68)

**Post:** "Grades for every NBA free agent signing: Suns, Haw... — We're grading the biggest NBA free agent signings and extensions, including Collin Gillespie's new deal with the Suns."  
**True label:** `game_discussion_analysis` | **Predicted:** `news_transactions`

The word "Grades" is a strong analytical signal, but the rest of the text is almost indistinguishable from a transaction roundup. "Every NBA free agent signing," "extensions," and specific deal references all push the model toward `news_transactions`. The model has not learned that evaluating transactions (grading, rating, critiquing) is a different task from reporting them, likely because the training data did not include enough examples of this format under `game_discussion_analysis`.

---

## Sample Classifications

| Example (truncated) | True Label | Predicted | Confidence |
|---|---|---|---|
| "Ranking top 40 NBA free agents: Austin Reaves, Jalen Duren, LeBron James top list..." | opinion_debate_community | news_transactions | 0.73 ❌ |
| "Phoenix isn't the only team that may need to take a patient offseason approach" | opinion_debate_community | news_transactions | 0.47 ❌ |
| "Explaining the Bucks' bold decision to use the stretch provision on Damian Lillard..." | game_discussion_analysis | news_transactions | 0.83 ❌ |
| "10 biggest questions for NBA offseason: Where will Giannis land?..." | opinion_debate_community | news_transactions | 0.43 ❌ |
| "Grades for every NBA free agent signing: Suns, Haw..." | game_discussion_analysis | news_transactions | 0.68 ❌ |

All five wrong predictions went to `news_transactions`. The model's confidence ranges from 0.43 to 0.83 on these errors — notably, the highest-confidence wrong prediction (0.83, Failure 3) is also the most analytically unambiguous example, suggesting the model's keyword heuristic is actively overriding the correct signal rather than simply being uncertain.

**Example of a reasonable correct prediction:** For a post titled "Charania: [Team] has agreed to a deal with [Player]," the model correctly predicts `news_transactions` with high confidence. The reporter attribution, present-tense reporting verb, and absence of evaluative language are all strong cues the model has correctly learned to use.

---

## Success Criteria Assessment

| Criterion | Target | Result |
|---|---|---|
| Accuracy | ≥ 75% | ✅ 81.48% |
| Macro F1 | ≥ 0.70 | ✅ 0.79 |
| Min per-class F1 | ≥ 0.65 | ✅ 0.67 (opinion) |

Minimum deployment criteria are met.

---

## Reflection

**What the model captured vs. what was intended:**
The model learned `news_transactions` almost perfectly and `game_discussion_analysis` well. What it did not fully capture is the distinction between opinion content and news content when opinion pieces use factual or transactional framing. The intended boundary was about *purpose* — is this post trying to inform or to argue? The model learned a proxy instead: does this text contain transaction vocabulary? That proxy works most of the time but fails on the opinion/news boundary where both types share surface features.

**Spec reflection:**
The spec's requirement to define hard edge cases in `planning.md` before annotating was the most useful constraint — it forced an explicit decision rule (label by primary purpose) that made Groq's auto-labeling consistent. The main divergence from the spec was the data source: the original plan called for Reddit scraping, which Reddit's API lockdown made impossible. Switching to RSS feeds changed the register of the text (more formal, journalistic) compared to the informal Reddit posts the labels were designed around. This likely made `opinion_debate_community` harder to represent — opinion journalism is more measured in tone than Reddit hot takes, making the opinion/news boundary harder for both the annotator and the model to learn.

---

## Why the Baseline Outperformed Fine-Tuning

A 92.59% baseline is unusually high and reflects two factors:

1. **Small test set (n=27):** Each wrong prediction costs ~3.7 percentage points. The fine-tuned model made 5 errors; the baseline made 2. These numbers would be more stable on a larger test set.
2. **LLaMA 3.3 70B has broad NBA knowledge** and applies label definitions effectively without training examples. Fine-tuning a 66M-parameter model on 175 examples will not consistently beat a 70B zero-shot model on 27 test examples. The value of fine-tuning shows at scale — more data, faster inference, and no API cost per prediction.

---

## AI Usage

1. **Data labeling:** Groq (LLaMA 3.3 70B) assigned preliminary labels to all 175 collected articles via `collect_and_label.py`. The model was given the full label definitions and decision rules from `planning.md`. All labels were manually reviewed; approximately 15–20% were corrected, most commonly opinion pieces that Groq labeled as news due to factual openings.

2. **Label stress-testing:** Before finalizing label definitions, an LLM was prompted with the three label definitions and asked to generate boundary-case examples. This produced several useful test cases for the news/opinion boundary and led to adding the explicit decision rule "a stat piece framed as 'this proves X is GOAT' → opinion" to the annotation guidelines.

3. **Failure pattern analysis:** After evaluating the fine-tuned model, the 5 misclassified examples were analyzed with an AI assistant to identify recurring patterns. The AI identified that all errors involved `news_transactions` as the predicted class and that misclassified opinion/analysis pieces shared a journalistic headline structure. This was verified by manually re-reading the examples.

---

## Repository Structure

```
collect_and_label.py    — RSS scraping + Groq labeling pipeline
planning.md             — Label definitions, edge cases, evaluation plan
data/labeled_posts.csv  — Labeled dataset (175 examples)
confusion_matrix.png    — Test set confusion matrix
evaluation_results.json — Accuracy comparison (baseline vs fine-tuned)
Copy_of_ai201_project3_takemeter_starter_clean.ipynb — Training notebook (Colab T4)
```

## Setup

```bash
pip install -r requirements.txt
cp .env.example .env   # add GROQ_API_KEY
python collect_and_label.py
```

Open the notebook in Google Colab with a T4 GPU runtime and execute sections 1–6 sequentially.
