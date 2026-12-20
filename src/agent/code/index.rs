use std::collections::{BTreeMap, HashMap, HashSet};
use std::fs::{self, Metadata};
use std::path::{Path, PathBuf};
use std::sync::LazyLock;
use std::time::SystemTime;

use ignore::WalkBuilder;
use regex::Regex;

use super::{MAX_SEARCH_FILE, SKIP_DIRS};

const MAX_FILES: usize = 2000;
const MAX_INDEX_BYTES: u64 = 8 * 1024 * 1024;

static IDENTIFIER: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r"[\p{XID_Start}_]\p{XID_Continue}*").unwrap());
static DECLARATION: LazyLock<Regex> = LazyLock::new(|| Regex::new(
    r#"^\s*(?:(?:pub(?:\([^)]*\))?|async|unsafe|extern(?:\s+"[^"]*")?|static|export|default|declare|abstract)\s+)*(?:(?:fn|def|function|class|struct|enum|trait|interface|type|mod|const|static|let|var)\s+|func\s+(?:\([^)]*\)\s*)?)([\p{XID_Start}_]\p{XID_Continue}*)"#,
).unwrap());

/// Always walk from the workspace root so directory scopes inherit parent ignore rules.
pub(super) fn visible_files(root: &Path, scope: &Path) -> impl Iterator<Item = PathBuf> {
    let root = root.to_path_buf();
    let scope = scope.to_path_buf();
    WalkBuilder::new(&root)
        .require_git(false)
        .parents(false)
        .git_global(false)
        .follow_links(false)
        .max_depth(Some(16))
        .sort_by_file_path(|a, b| a.cmp(b))
        .filter_entry({
            let root = root.clone();
            let scope = scope.clone();
            move |entry| entry.path() == root || (
                (entry.path().starts_with(&scope) || scope.starts_with(entry.path()))
                    && !(entry.file_type().is_some_and(|t| t.is_dir())
                        && entry.file_name().to_str().is_some_and(|n| SKIP_DIRS.contains(&n)))
            )
        })
        .build()
        .filter_map(Result::ok)
        .filter(move |entry| entry.path().starts_with(&scope) && entry.file_type().is_some_and(|t| t.is_file()))
        .map(|entry| entry.into_path())
        .take(MAX_FILES)
}

#[derive(Debug, PartialEq, Eq)]
struct Fingerprint {
    modified: Option<SystemTime>,
    len: u64,
    #[cfg(unix)]
    identity: (u64, u64, i64, i64),
}

impl From<&Metadata> for Fingerprint {
    fn from(meta: &Metadata) -> Self {
        #[cfg(unix)]
        use std::os::unix::fs::MetadataExt;

        Self {
            modified: meta.modified().ok(),
            len: meta.len(),
            #[cfg(unix)]
            identity: (meta.dev(), meta.ino(), meta.ctime(), meta.ctime_nsec()),
        }
    }
}

#[derive(Debug, Default)]
pub(super) struct SymbolIndex {
    files: BTreeMap<PathBuf, Source>,
}

#[derive(Debug)]
struct Source {
    stamp: Fingerprint,
    lines: Vec<String>,
    identifiers: HashMap<String, Vec<usize>>,
    definitions: BTreeMap<usize, String>,
}

impl Source {
    fn parse(stamp: Fingerprint, text: &str) -> Self {
        let mut identifiers: HashMap<String, Vec<usize>> = HashMap::new();
        let mut definitions = BTreeMap::new();
        for (i, line) in text.lines().enumerate() {
            let line = line.trim_start();
            if line.starts_with("//") || line.starts_with('#') {
                continue;
            }
            if let Some(definition) = DECLARATION.captures(line) {
                definitions.insert(i, definition[1].to_owned());
            }
            for name in IDENTIFIER.find_iter(line).map(|m| m.as_str()) {
                let hits = identifiers.entry(name.to_owned()).or_default();
                if hits.last() != Some(&i) {
                    hits.push(i);
                }
            }
        }
        Self { stamp, lines: text.lines().map(str::to_owned).collect(), identifiers, definitions }
    }
}

impl SymbolIndex {
    pub(super) fn query(&mut self, root: &Path, scope: &Path, name: &str, context: bool) -> String {
        let mut seen = HashSet::new();
        let mut bytes = 0;
        for path in visible_files(root, scope) {
            if !matches!(path.extension().and_then(|s| s.to_str()),
                Some("rs" | "py" | "js" | "jsx" | "ts" | "tsx" | "go" | "mjs" | "cjs")) {
                continue;
            }
            let Ok(meta) = path.symlink_metadata() else { continue };
            if !meta.is_file() || meta.len() > MAX_SEARCH_FILE {
                continue;
            }
            bytes += meta.len();
            if bytes > MAX_INDEX_BYTES {
                break;
            }
            let stamp = Fingerprint::from(&meta);
            if !self.files.get(&path).is_some_and(|entry| entry.stamp == stamp && stamp.modified.is_some()) {
                let Ok(text) = fs::read_to_string(&path) else { continue };
                self.files.insert(path.clone(), Source::parse(stamp, &text));
            }
            seen.insert(path);
        }
        self.files.retain(|path, _| !path.starts_with(scope) || seen.contains(path));
        if self.files.values().map(|file| file.stamp.len).sum::<u64>() > MAX_INDEX_BYTES {
            self.files.retain(|path, _| path.starts_with(scope));
        }

        let mut definitions = Vec::new();
        let mut references = Vec::new();
        let mut tests = Vec::new();
        for (path, source) in self.files.iter().filter(|(path, _)| path.starts_with(scope)) {
            let Some(hits) = source.identifiers.get(name) else { continue };
            for &line in hits {
                let hit = (path, source, line);
                if source.definitions.get(&line).is_some_and(|decl| decl == name) {
                    definitions.push(hit);
                } else {
                    let test_name = source.definitions.range(..=line).next_back().is_some_and(|(_, name)| {
                        name.starts_with("test_") || name.ends_with("_test")
                            || name.strip_prefix("Test").is_some_and(|s| s.starts_with(char::is_uppercase))
                    });
                    let test_file = path.components().any(|c| c.as_os_str() == "tests")
                        || path.file_stem().and_then(|s| s.to_str()).is_some_and(|s| {
                            s.starts_with("test_") || s.ends_with("_test") || s.ends_with(".test") || s.ends_with(".spec")
                        });
                    if test_name || test_file {
                        tests.push(hit);
                    } else {
                        references.push(hit);
                    }
                }
            }
        }
        if definitions.is_empty() && references.is_empty() && tests.is_empty() {
            return "символ не знайдено; перевірте ім'я або скористайтеся code_search".into();
        }
        let mut out = String::new();
        for (label, hits) in [("Визначення", definitions), ("Згадка", references), ("Можливий тест", tests)] {
            let limit = if context { 1 } else { 6 };
            for (path, source, line) in hits.iter().take(limit).copied() {
                let rel = path.strip_prefix(root).unwrap_or(path).display();
                let snippet: String = source.lines[line].trim().chars().take(100).collect();
                out.push_str(&format!("{label} {rel}:{}: {snippet}\n", line + 1));
                if context {
                    let start = if label == "Визначення" { line } else { line.saturating_sub(2) };
                    let next = source.definitions.range((line + 1)..).next().map_or(source.lines.len(), |(n, _)| *n);
                    let count = if label == "Визначення" { 9 } else { 4 };
                    let end = next.min(start + count).min(source.lines.len());
                    for (offset, text) in source.lines[start..end].iter().enumerate() {
                        let text: String = text.chars().take(72).collect();
                        out.push_str(&format!("{:>5}| {text}\n", start + offset + 1));
                    }
                }
            }
            if hits.len() > limit {
                out.push_str(&format!("{label}: ще {} збігів; звузьте path.\n", hits.len() - limit));
            }
        }
        out.trim_end().to_owned()
    }
}

pub(super) fn valid_name(name: &str) -> bool {
    name.len() <= 128 && IDENTIFIER.find(name).is_some_and(|hit| hit.as_str() == name)
}
