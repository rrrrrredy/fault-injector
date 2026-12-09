---
license: cc-by-4.0
language:
- en
configs:
- config_name: sessions_summary
  data_files:
  - split: observed
    path: data/sessions_summary.parquet
- config_name: anonymous_scope_rulings
  data_files:
  - split: observed
    path: data/anonymous_scope_rulings.parquet
- config_name: stage1a_prevalence
  data_files:
  - split: census
    path: data/stage1a_prevalence.parquet
---

# Gain, Harm, and Scope in Coding-Agent Patch Review: Real-World Paired Evidence, Budget Interactions, and Pre-Write Gating Limits

Paired coding-agent patch review with separate ledgers for issue-time gain, protected-behavior harm, and scope expansion. The public dataset contains a screened release subset and accompanying provenance pointers.

[Preprint DOI](https://doi.org/10.5281/zenodo.25003384) · [GitHub repository](https://github.com/rrrrrredy/fault-injector) · [GitHub release](https://github.com/rrrrrredy/fault-injector/releases/tag/paper-v1.0.0)

Author: Song Luo, Independent Researcher. [ORCID](https://orcid.org/0009-0002-1837-4089).

## Files and units

- `sessions_summary` contains one row per public-eligible review session. The model is the requested endpoint alias. Gain and harm use registered item denominators. Scope is a session indicator. `clean_delivery` is scored only in Stage 2B. `active_seconds` is unavailable in the Stage 1B item-grade source. An item count is null when its denominator is zero. Token totals include recorded recovery responses where applicable.
- `anonymous_scope_rulings` contains 151 rulings on distinct public changed trees. The ruling IDs can join to session rows. This table carries neither the condition nor the model label. Stage 0 v3 used individual review rather than a separate scope seal.
- `stage1a_prevalence` contains 14 rows representing 28 registrations. Thirteen rows are public task registrations. The other 15 registrations appear as a single suppressed aggregate with a neutral ID and no per-case metrics or join key.

| Stage | Full sessions | Public session rows | Suppressed sessions |
| --- | ---: | ---: | ---: |
| v3 | 48 | 16 | 32 |
| v4 | 48 | 16 | 32 |
| 1b | 232 | 144 | 88 |
| 2b | 480 | 480 | 0 |

The paper's 760-session formal count includes v4 calibration. The 808-session total also includes v3. The public session subset cannot be used as the denominator for the paper's full-cohort comparisons. CSV mirrors encode null fields as empty cells. The Viewer reads only the canonical Parquet files.

## License and provenance

CC BY 4.0 applies to the original compilation and adjudication observations. Source URLs, public commit IDs and published patch digests identify external evidence under its own terms. Source trees, patches, tests, prompts, raw logs, and private workspaces are excluded. A null source link indicates that no approved public pointer is provided for that field.

<details><summary>中文摘要</summary>

本数据集记录编码代理复查的真收益、保护行为误伤和越界扩写。公开表只含获准释出的观察，私有现场按聚合计数披露。论文的完整实验分母与本数据集的公开分母分别报告。

</details>
