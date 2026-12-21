use serde::{Deserialize, Serialize};

/// Role, prompt and server-side permissions for one agent run.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Deserialize, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum AgentProfile {
    #[default]
    General,
    Review,
    TestDiagnosis,
    Navigation,
    RegressionTests,
    Documentation,
    Dependencies,
    Performance,
}

#[derive(Clone, Debug, Serialize)]
pub struct ProfileInfo {
    pub id: AgentProfile,
    pub label: &'static str,
    pub read_only: bool,
}

impl AgentProfile {
    pub fn catalog() -> Vec<ProfileInfo> {
        use AgentProfile::*;
        [
            (General, "Загальний"),
            (Review, "Рев’ю коду"),
            (TestDiagnosis, "Діагностика тестів і CI"),
            (Navigation, "Навігація кодом"),
            (RegressionTests, "Регресійні тести"),
            (Documentation, "Документація"),
            (Dependencies, "Залежності"),
            (Performance, "Продуктивність"),
        ].into_iter().map(|(id, label)| ProfileInfo {
            id, label, read_only: matches!(id, Review | Navigation),
        }).collect()
    }

    pub(crate) fn allows(self, tool: &str) -> bool {
        use AgentProfile::*;
        if matches!(tool, "code_tree" | "code_search" | "code_symbol" | "code_read" | "web_search" | "fetch") {
            return true;
        }
        match self {
            General => tool != "benchmark_run",
            Navigation => false,
            Review => tool == "review_diff",
            TestDiagnosis | RegressionTests => matches!(tool, "review_diff" | "run_test" | "code_edit" | "code_edit_batch"),
            Documentation => matches!(tool, "review_diff" | "code_edit" | "code_edit_batch" | "run_test"),
            Dependencies => matches!(tool, "dependency_info" | "review_diff" | "code_edit" | "code_edit_batch" | "run_test"),
            Performance => matches!(tool, "benchmark_compare" | "benchmark_run"),
        }
    }

    pub(crate) fn instructions(self) -> &'static str {
        match self {
            Self::General => "",
            Self::Review => "Review the supplied pull request diff or call review_diff for local changes. Read surrounding source only when needed. Report concrete regressions by severity, with file:line, trigger, impact, and a verification step. Say explicitly when you have no findings. If the patch is partial, describe the scope reviewed.",
            Self::TestDiagnosis => "Diagnose a failing test or CI. Read provided logs or a workspace log file, isolate the earliest actionable error, distinguish the cause from cascades, and name the exact file and test. Use run_test to reproduce the smallest failing case and check a confirmed minimal fix. Report observed before and after results separately.",
            Self::Navigation => "Explain where the code lives and how it flows. Use code_symbol with context=true, then read entry points, callers and tests as needed. Cite workspace paths and line numbers. Distinguish semantic references from text matches.",
            Self::RegressionTests => "Write a focused regression test for the provided bug or diff. Stage the test separately from the fix and get confirmation. Use run_test to verify the failure on the available broken version and, if a fixed version is available in the workspace, verify the pass separately. Only claim the runs you observed. Preserve existing assertions.",
            Self::Documentation => "Compare README, CLI flags, API routes and configuration with the local diff and source. Propose the smallest documentation update. Confirm edits through code_edit_batch and report which examples were checked against the source. Never say an example ran when you only inspected it.",
            Self::Dependencies => "Use dependency_info to distinguish manifest requirements, locked versions and reverse dependencies. Inspect changelogs only if supplied. Explain affected code and tests. Any manifest or lockfile edits require confirmation. Keep lockfile and manifest consistent; explain unresolved resolution and validation instead of inventing versions.",
            Self::Performance => "Compare baseline and candidate with benchmark_compare for saved bench_agent JSON reports or benchmark_run for a supplied local binary and model. Use the same case, model, context and quantization. Each run needs confirmation. Report elapsed time, generated tokens, tokens/s, peak server RSS, and correctness. Do not infer a speedup from failed or incomparable cases.",
        }
    }
}
