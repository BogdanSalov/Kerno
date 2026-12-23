use serde::{Deserialize, Serialize};

/// Internal helper that handles one agent run: its prompt, tools and permissions.
/// People never pick one: [`super::dispatch`] does. An API client may still name it explicitly,
/// and then the run is limited to that helper's own tools.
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
    /// Web research with sources.
    Research,
    /// Scientific papers: search and reading.
    Papers,
    /// Questions about the user's files and calculations in tables.
    Documents,
    /// To-do list, reminders and planning.
    Organizer,
}

impl AgentProfile {
    /// Name shown while the helper works.
    pub fn label(self) -> &'static str {
        match self {
            Self::General => "Агент",
            Self::Review => "Рев’ю коду",
            Self::TestDiagnosis => "Діагностика тестів",
            Self::Navigation => "Навігація кодом",
            Self::RegressionTests => "Регресійні тести",
            Self::Documentation => "Документація",
            Self::Dependencies => "Залежності",
            Self::Performance => "Продуктивність",
            Self::Research => "Пошук джерел",
            Self::Papers => "Наукові статті",
            Self::Documents => "Документи",
            Self::Organizer => "Задачі",
        }
    }

    /// Whether the helper works on the project's code rather than on general tasks.
    pub fn is_code(self) -> bool {
        !matches!(self, Self::General | Self::Research | Self::Papers | Self::Documents | Self::Organizer)
    }

    pub(crate) fn allows(self, tool: &str) -> bool {
        use AgentProfile::*;
        match self {
            Research => return matches!(tool, "web_search" | "fetch" | "calc" | "now"),
            Papers => return matches!(tool, "paper_search" | "paper_read" | "doc_search" | "calc"),
            Documents => return tool == "calc" || super::docs::TOOLS.contains(&tool),
            Organizer => return matches!(tool, "task_add" | "task_list" | "task_done" | "task_delete" | "calc" | "now"),
            _ => {}
        }
        if matches!(tool, "code_tree" | "code_search" | "code_symbol" | "code_read" | "web_search" | "fetch" | "paper_search" | "paper_read") {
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
            Research | Papers | Documents | Organizer => false,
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
            Self::Research => "Answer from web sources. Search results may already be given below; if they are not enough, call web_search again with other short keywords or fetch a promising source by its number. State only what the sources say and put the source number after each claim, like [1]. Never write URLs or a list of sources: the program shows them. Say so when sources disagree or when nothing reliable was found.",
            Self::Papers => "Answer from scientific papers. paper_search needs short English keywords, whatever the language of the request. State only what the abstracts or the papers say and put the paper number after each claim, like [1]. Keep numbers, sample sizes and units exact. Say so if the papers disagree or do not answer the question, and add nothing they do not say. Never name a paper, author or DOI that is not in the results. Never write URLs or a list of sources: the program shows them. Call paper_read only if the user needs details that the abstracts lack.",
            Self::Documents => "Answer from the user's documents. Relevant excerpts may already be given below; if they are not enough, use doc_search with other words or doc_read. After each claim give its place exactly as shown in brackets, for example [contract.pdf, с. 3]. If the documents are in another language than the question, search with keywords in their language. Compare papers with doc_compare. Never add up or compare numbers from a table yourself: use table_query. If the documents do not contain the answer, say so.",
            Self::Organizer => "Manage the user's to-do list. Turn the request into short concrete tasks with a deadline when one is given or clearly follows from the request. Check task_list before you change or complete a task, and never invent deadlines. Finish with the list of what was added or changed.",
        }
    }
}
