use std::{fs, io::Read, path::Path};

use anyhow::{Context, Result, ensure};
use serde_json::Value;

use super::{code::CodeConfig, tools::clip};

fn read_text(path: &Path) -> Result<String> {
    const LIMIT: usize = 2 * 1024 * 1024;
    ensure!(path.is_file(), "{} — не файл", path.display());
    let mut text = String::new();
    fs::File::open(path)?.take((LIMIT + 1) as u64).read_to_string(&mut text)?;
    ensure!(text.len() <= LIMIT, "файл завеликий");
    Ok(text)
}

pub(super) fn dependencies(code: &CodeConfig, manifest: &str, name: Option<&str>) -> Result<String> {
    let path = code.path(manifest, true)?;
    ensure!(path.ends_with("Cargo.toml"), "вкажіть Cargo.toml");
    let data: toml::Value = toml::from_str(&read_text(&path)?)?;
    let mut out = String::new();
    for (target, sections) in std::iter::once(("", &data))
        .chain(data.get("target").and_then(toml::Value::as_table).into_iter().flatten().map(|(key, value)| (key.as_str(), value)))
        .chain(data.get("workspace").map(|v| ("workspace", v)))
    {
        for section in ["dependencies", "dev-dependencies", "build-dependencies"] {
            if let Some(deps) = sections.get(section).and_then(toml::Value::as_table) {
                for (key, value) in deps {
                    let package = value.get("package").and_then(toml::Value::as_str).unwrap_or(key);
                    if name.is_some_and(|n| n != key && n != package) {
                        continue;
                    }
                    out.push_str(&format!("{target} {section} {key}: {}\n", clip(&value.to_string(), 160)));
                }
            }
        }
    }
    if let Some(name) = name {
        let lock = path.parent().unwrap().ancestors().take_while(|dir| dir.starts_with(&code.root))
            .map(|dir| dir.join("Cargo.lock")).find(|p| p.is_file());
        if let Some(path) = lock {
            let rel = path.strip_prefix(&code.root)?.to_str().context("некоректний шлях Cargo.lock")?;
            let lock: toml::Value = toml::from_str(&read_text(&code.path(rel, true)?)?)?;
            for pkg in lock.get("package").and_then(toml::Value::as_array).into_iter().flatten() {
                let package = pkg.get("name").and_then(toml::Value::as_str).unwrap_or("");
                let version = pkg.get("version").and_then(toml::Value::as_str).unwrap_or("");
                if package == name {
                    out.push_str(&format!("Cargo.lock: {name} {version}\n"));
                }
                if pkg.get("dependencies").and_then(toml::Value::as_array).into_iter().flatten()
                    .any(|v| v.as_str().and_then(|s| s.split_whitespace().next()) == Some(name))
                {
                    out.push_str(&format!("Залежить від {name}: {package} {version}\n"));
                }
            }
        } else {
            out.push_str("Cargo.lock не знайдено. Зафіксовану версію не перевірено.\n");
        }
    }
    if out.is_empty() {
        out.push_str("Відповідних записів немає.");
    }
    Ok(out)
}

pub(super) fn compare(code: &CodeConfig, baseline: &str, candidate: &str) -> Result<String> {
    let load = |path: &str| -> Result<Value> {
        Ok(serde_json::from_str(&read_text(&code.path(path, true)?)?)?)
    };
    compare_results(&load(baseline)?, &load(candidate)?)
}

pub(super) fn compare_results(a: &Value, b: &Value) -> Result<String> {
    for key in ["model", "quant", "context", "threads", "max_steps", "step_tokens", "timeout_s"] {
        ensure!(!a[key].is_null() && a[key] == b[key], "звіти непридатні для порівняння: різний або відсутній параметр {key}");
    }
    let before = a["results"].as_array().context("відсутні results у baseline")?;
    let after = b["results"].as_array().context("відсутні results у candidate")?;
    let mut out = String::new();
    for old in before {
        let case = old["case"].as_str().context("назва сценарію відсутня")?;
        let Some(new) = after.iter().find(|new| new["case"].as_str() == Some(case)) else {
            out.push_str(&format!("{case}: немає сценарію в candidate\n"));
            continue;
        };
        if old["tests_passed"] != true || new["tests_passed"] != true {
            out.push_str(&format!("{case}: перевірки baseline={}, candidate={}; результат швидкодії не зіставляється\n",
                old["tests_passed"], new["tests_passed"]));
            continue;
        }
        let speed = |r: &Value| {
            let seconds = r["agent_s"].as_f64()?;
            (seconds > 0.0).then_some(r["generated_tokens"].as_f64()? / seconds)
        };
        let (old_speed, new_speed) = speed(old).zip(speed(new)).context("відсутні час або токени сценарію")?;
        out.push_str(&format!(
            "{case}: перевірки пройшли. Час агента {} → {} с; загальний час {} → {} с; токени {} → {}; токенів/с агента {old_speed:.2} → {new_speed:.2}; RSS {} → {} КіБ.\n",
            old["agent_s"],new["agent_s"],old["total_s"],new["total_s"],
            old["generated_tokens"],new["generated_tokens"],old["peak_server_rss_kib"],new["peak_server_rss_kib"],
        ));
    }
    ensure!(!out.is_empty(), "порожній список сценаріїв baseline");
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn report_compares_only_matching_successful_runs() {
        let run = |ok, seconds| json!({
            "model": "same", "quant": "int8", "context": 4096, "threads": 4,
            "max_steps": 8, "step_tokens": 512, "timeout_s": 60,
            "results": [{
                "case": "issue", "tests_passed": ok, "agent_s": seconds, "total_s": seconds,
                "generated_tokens": 100, "peak_server_rss_kib": 12345
            }]
        });
        let before = run(true, 5.0);
        assert!(compare_results(&before, &run(true, 4.0)).unwrap().contains("20.00 → 25.00"));
        assert!(compare_results(&before, &run(false, 4.0)).unwrap().contains("не зіставляється"));
        let mut incompatible = run(true, 4.0);
        incompatible["quant"] = json!("int4");
        assert!(compare_results(&before, &incompatible).is_err());
    }

    #[test]
    fn dependency_report_reads_lock_and_reverse_parents() {
        let dir = tempfile::tempdir().unwrap();
        fs::write(dir.path().join("Cargo.toml"), "[dependencies]\nserde = \"1\"\n").unwrap();
        fs::write(dir.path().join("Cargo.lock"), r#"
[[package]]
name = "serde"
version = "1.2.3"
[[package]]
name = "app"
version = "0.1.0"
dependencies = ["serde"]
"#).unwrap();
        let code = CodeConfig::new(dir.path(), &[], std::time::Duration::from_secs(2)).unwrap();
        let report = dependencies(&code, "Cargo.toml", Some("serde")).unwrap();
        assert!(report.contains("dependencies serde"));
        assert!(report.contains("Cargo.lock: serde 1.2.3"));
        assert!(report.contains("Залежить від serde: app"));
        assert!(dependencies(&code, "../Cargo.toml", None).is_err());
    }
}
