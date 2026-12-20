//! Імпорт GitHub issue через наявний профіль GitHub CLI на сервері.
use std::{process::Stdio, time::Duration};

use anyhow::{ensure, Context, Result};
use axum::http::{header, uri::Authority, HeaderMap};
use serde::Deserialize;
use tokio::{io::AsyncReadExt, process::Command};

pub struct IssueLink {
    owner: String,
    repo: String,
    number: u64,
}

impl IssueLink {
    /// URL має бути окремим першим рядком. Наступні рядки — інструкція користувача.
    pub fn from_message(message: &str) -> Result<Option<Self>> {
        let first = message.lines().next().unwrap_or_default().trim();
        if !first.starts_with("https://github.com/") || !first.contains("/issues/") {
            return Ok(None);
        }
        let url = url::Url::parse(first).context("некоректне посилання на GitHub issue")?;
        let parts: Vec<_> = url.path().trim_end_matches('/').split('/').skip(1).collect();
        let valid_name = |s: &str| {
            !s.is_empty() && s.len() <= 100 && s != "." && s != ".."
                && s.bytes().all(|b| b.is_ascii_alphanumeric() || b"-_.".contains(&b))
        };
        ensure!(
            url.host_str() == Some("github.com") && url.username().is_empty()
                && url.password().is_none() && url.port().is_none()
                && parts.len() == 4 && valid_name(parts[0]) && valid_name(parts[1])
                && parts[2] == "issues" && parts[3].bytes().all(|b| b.is_ascii_digit()),
            "очікується https://github.com/owner/repo/issues/123"
        );
        let number = parts[3].parse().context("некоректний номер GitHub issue")?;
        ensure!(number > 0, "номер GitHub issue має бути додатним");
        Ok(Some(Self { owner: parts[0].into(), repo: parts[1].into(), number }))
    }

    pub async fn load(&self) -> Result<String> {
        let endpoint = format!("repos/{}/{}/issues/{}", self.owner, self.repo, self.number);
        let response = tokio::time::timeout(Duration::from_secs(15), async {
            let mut child = Command::new("gh")
                .args(["api", "--hostname", "github.com", "--method", "GET", &endpoint])
                .env("GH_PROMPT_DISABLED", "1")
                .env("GH_NO_UPDATE_NOTIFIER", "1")
                .stdin(Stdio::null())
                .stdout(Stdio::piped())
                .stderr(Stdio::null())
                .kill_on_drop(true)
                .spawn()
                .context("не вдалося запустити GitHub CLI (gh) на сервері")?;
            const MAX_RESPONSE: u64 = 512 * 1024;
            let mut bytes = Vec::new();
            child.stdout.take().context("немає потоку відповіді gh")?
                .take(MAX_RESPONSE + 1).read_to_end(&mut bytes).await?;
            ensure!(bytes.len() as u64 <= MAX_RESPONSE, "відповідь GitHub завелика");
            ensure!(
                child.wait().await?.success(),
                "gh не зміг прочитати issue. Перевірте gh auth status і доступ до репозиторію."
            );
            Ok::<_, anyhow::Error>(bytes)
        }).await.context("GitHub не відповів за 15 секунд")??;

        let issue: Issue = serde_json::from_slice(&response).context("некоректна відповідь GitHub")?;
        ensure!(issue.pull_request.is_none(), "посилання має вказувати на issue, а не pull request");
        let body = issue.body.unwrap_or_default();
        let title: String = issue.title.chars().take(256).collect();
        let excerpt: String = body.chars().take(4000).collect();
        Ok(serde_json::json!({
            "url": format!("https://github.com/{}/{}/issues/{}", self.owner, self.repo, self.number),
            "title": title,
            "body": excerpt,
            "truncated": excerpt.len() < body.len()
        }).to_string())
    }
}

#[derive(Deserialize)]
struct Issue {
    title: String,
    body: Option<String>,
    pull_request: Option<serde_json::Value>,
}

pub fn check_local_request(headers: &HeaderMap) -> Result<()> {
    let host: Authority = headers.get(header::HOST).context("відсутній Host")?
        .to_str()?.parse()?;
    let name = host.host().trim_matches(['[', ']']);
    ensure!(
        name.eq_ignore_ascii_case("localhost")
            || name.parse::<std::net::IpAddr>().is_ok_and(|ip| ip.is_loopback()),
        "імпорт GitHub доступний лише через локальну адресу сервера"
    );
    if let Some(origin) = headers.get(header::ORIGIN) {
        let origin = url::Url::parse(origin.to_str()?)?;
        ensure!(
            origin.scheme() == "http"
                && origin.host_str().is_some_and(|s| s.trim_matches(['[', ']']).eq_ignore_ascii_case(name))
                && origin.port_or_known_default() == Some(host.port_u16().unwrap_or(80)),
            "імпорт GitHub доступний лише з вебчату цього сервера"
        );
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn recognizes_issue_links_and_requires_local_origin() {
        let link = IssueLink::from_message("https://github.com/acme/app/issues/42#issuecomment-1\nПеревір причину").unwrap().unwrap();
        assert_eq!((&*link.owner, &*link.repo, link.number), ("acme", "app", 42));
        assert!(IssueLink::from_message("https://github.com/acme/app/issues/--help").is_err());
        assert!(IssueLink::from_message("https://github.com/acme/app/pull/42").unwrap().is_none());
        let mut headers = HeaderMap::new();
        headers.insert(header::HOST, "127.0.0.1:8080".parse().unwrap());
        headers.insert(header::ORIGIN, "http://127.0.0.1:8080".parse().unwrap());
        assert!(check_local_request(&headers).is_ok());
        headers.insert(header::ORIGIN, "https://example.org".parse().unwrap());
        assert!(check_local_request(&headers).is_err());
        headers.remove(header::ORIGIN);
        headers.insert(header::HOST, "example.org".parse().unwrap());
        assert!(check_local_request(&headers).is_err());
    }
}
