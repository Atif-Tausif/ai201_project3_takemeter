# NBA Subreddit Post Classification – Project Plan

## Community

This project focuses on r/nba, one of the largest online communities dedicated to discussing the National Basketball Association (NBA). Members use the subreddit to share breaking news, analyze games and player performances, discuss statistics, debate player rankings and legacies, and engage in basketball-related conversations with other fans.

The community is a strong fit for a classification task because it contains several distinct types of discourse that frequently appear together but serve different purposes. Some users visit the subreddit for timely news and transaction updates, others seek in-depth analysis of games and teams, while many participate in opinion-driven discussions and debates. Automatically distinguishing between these categories could improve content organization, searchability, moderation, and recommendation systems.

---

## Labels

### News & Transactions

Posts reporting factual updates about the NBA, including trades, free-agent signings, injuries, suspensions, contract extensions, coaching changes, league announcements, and other breaking news. The primary goal of these posts is to inform readers about a recent event rather than analyze or debate it.

**Example Posts:**

* "Atlanta Hawks guard CJ McCollum has..." (injury/news report)

  * https://www.reddit.com/r/nba/comments/1ubveg5/charania_atlanta_hawks_guard_cj_mccollum_has/
* "The Lakers remain on the clock when it..." (front office and roster update)

  * https://www.reddit.com/r/nba/comments/1uc2z0z/dan_woike_the_lakers_remain_on_the_clock_when_it/

---

### Game Discussion & Analysis

Posts focused on games, player performances, team performance, statistics, highlights, tactical analysis, season outlooks, playoff discussions, and reactions to recent games. These posts emphasize understanding or evaluating basketball performance rather than simply reporting events.

**Example Posts:**

* Discussion of Shai Gilgeous-Alexander's development and accomplishments.

  * https://www.reddit.com/r/nba/comments/1uc61at/8_years_ago_today_2x_mvp_shai_gilgeousalexander/
* Analysis of draft assets and team-building implications for Oklahoma City.

  * https://www.reddit.com/r/nba/comments/1uc8jn3/postaaron_wiggins_trade_the_okc_now_have_two/

---

### Opinion, Debate & Community Content

Posts centered on subjective discussion, hot takes, rankings, comparisons, hypothetical scenarios, legacy debates, fan opinions, memes, and general community engagement. These posts encourage conversation and disagreement rather than presenting objective information.

**Example Posts:**

* Community discussion regarding league expansion and fan preferences.

  * https://www.reddit.com/r/nba/comments/1ubx8mc/the_only_way_i_would_tolerate_the_aspiration/
* Ranking and comparing NBA Finals series from the current decade.

  * https://www.reddit.com/r/nba/comments/1ubvhhs/rank_this_decades_nba_finals/

---

## Hard Edge Cases

The most challenging examples will be posts that combine multiple categories. For example, a trade announcement may contain extensive analysis of how the move affects championship odds, or a statistical breakdown may be framed as an opinion about a player's legacy.

To handle these situations, each post will be assigned the label that best represents its primary purpose:

* If the post's main goal is to report a new event, it will be labeled **News & Transactions**.
* If the post's main goal is to explain, evaluate, or analyze basketball performance, it will be labeled **Game Discussion & Analysis**.
* If the post's main goal is to spark discussion, present an opinion, or compare players and teams, it will be labeled **Opinion, Debate & Community Content**.

Annotation guidelines and example edge cases will be documented to ensure consistent labeling throughout the dataset.

---

## Data Collection Plan

Data will be collected from public NBA news and analysis RSS feeds using a custom extraction pipeline (`collect_and_label.py`). The original plan to scrape r/nba directly was abandoned after Reddit blocked all unauthenticated API and scraping access in 2023, and restricted app registration behind a policy review that is not available to academic projects.

The pipeline reads article titles and summaries from the following public RSS feeds:

| Source | Natural label type |
|---|---|
| ESPN NBA, CBS Sports, HoopsHype | News & Transactions |
| Google News ("recap stats analysis") | Game Discussion & Analysis |
| Google News ("ranking debate opinion"), Bleacher Report, The Ringer | Opinion, Debate & Community Content |

The feeds were chosen so that all three label types are represented in the raw collection. Groq (LLaMA 3.3 70B) then classifies each article into one of the three labels using the same definitions written above, and the assigned label is stored in both the `label` and `llm_label` columns. All labels must be manually reviewed and corrected before uploading to the notebook.

The initial target dataset size is 300 labeled examples:

* 100 News & Transactions articles
* 100 Game Discussion & Analysis articles
* 100 Opinion, Debate & Community Content articles

The pipeline stops filling a label bucket once it reaches 100 and continues pulling from remaining feeds to fill the others, ensuring a balanced dataset without manual rebalancing in most cases. If a category is still underrepresented after all feeds are exhausted, the Google News search query for that category can be broadened (e.g., adding synonyms) and the script re-run to top off the deficit.

---

## Evaluation Metrics

Accuracy will be reported because it provides an overall measure of how often the classifier predicts the correct label. However, accuracy alone is insufficient because it does not reveal whether performance is balanced across all categories.

Additional evaluation metrics will include:

### Precision

Measures the percentage of predictions for a label that are actually correct. High precision is important because users should be able to trust that posts assigned to a category genuinely belong there.

### Recall

Measures the percentage of posts in a category that are successfully identified. High recall ensures that relevant content is not missed.

### F1 Score

Provides a balanced measure of precision and recall. Since both false positives and false negatives matter for content categorization, F1 is a useful overall metric.

### Macro F1 Score

Calculates the average F1 score across all labels while treating each class equally. This metric is particularly important because it prevents strong performance on one category from masking weak performance on another.

### Confusion Matrix

Shows which categories are most frequently confused. This is especially useful for understanding mistakes between Game Discussion & Analysis and Opinion, Debate & Community Content, which are expected to overlap more often than other categories.

---

## Definition of Success

The classifier should be capable of automatically organizing r/nba content into meaningful categories with minimal manual intervention.

A minimum acceptable level of performance for practical use would be:

* Accuracy ≥ 75%
* Macro F1 ≥ 0.70
* No individual class F1 below 0.65

A strong deployment-ready model would achieve:

* Accuracy ≥ 85%
* Macro F1 ≥ 0.80
* Balanced precision and recall across all three labels

At this level of performance, the classifier would be useful for content filtering, subreddit analytics, recommendation systems, automated tagging, and moderation support tools within the r/nba community.

## AI Tool Plan

### Label Stress-Testing

Before beginning annotation, an LLM will be used to evaluate the quality of the label definitions. The model will be given the definitions for News & Transactions, Game Discussion & Analysis, and Opinion, Debate & Community Content, along with descriptions of known edge cases. It will then be asked to generate 5–10 example r/nba posts that intentionally sit on the boundary between two labels.

Any generated examples that cannot be confidently assigned to a single category will be examined to identify weaknesses in the labeling guidelines. If recurring ambiguities appear, the label definitions will be refined before data collection begins. This process should improve annotation consistency and reduce disagreement during dataset creation.

### Annotation Assistance

An LLM may be used to generate preliminary labels for collected posts before manual review. The model will not serve as the final annotator; instead, all labels will be reviewed and corrected by hand to ensure quality and consistency.

If pre-labeling is used, an additional field such as `llm_label` will be stored alongside the final human-assigned label. This will make it possible to track which examples were initially labeled by AI and provide transparent disclosure of AI assistance in the project's documentation.

### Failure Analysis

After training and evaluating the classifier, all incorrectly classified examples will be collected and analyzed. An LLM will be provided with the post text, true label, and predicted label, and asked to identify common patterns among the mistakes.

Potential patterns to investigate include:

* Confusion between Game Discussion & Analysis and Opinion, Debate & Community Content.
* Posts that contain both factual news and analytical discussion.
* Posts with limited context or highly informal language.
* Posts whose titles suggest one category while the body suggests another.

Any patterns suggested by the AI tool will be manually verified by reviewing the misclassified examples and examining the confusion matrix. Conclusions will only be included in the final evaluation if they are supported by the actual data rather than the AI's interpretation alone.
