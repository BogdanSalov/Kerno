//! Імпорт GitHub issue, PR diff і невдалих логів CI через профіль GitHub CLI.
use std::{process::Stdio, time::Duration};

use anyhow::{ensure, Context, Result};
use axum::http::{header, uri::Authority, HeaderMap};
use serde::Deserialize;
use tokio::{io::AsyncReadExt, process::Command};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum AttachmentKind {
    Issue,
    PullRequest,
    ActionsRun,
}

pub struct GithubLink {
    pub kind: AttachmentKind,
    owner: String,
    repo: String,
    number: u64,
}

impl GithubLink {
    /// URL має бути окремим першим рядком. Наступні рядки — інструкція користувача.
    pub fn from_message(message: &str) -> Result<Option<Self>> {
        let first = message.lines().next().unwrap_or_default().trim();
        if !first.starts_with("https://github.com/") {
            return Ok(None);
        }
        let url = url::Url::parse(first).context("некоректне посилання GitHub")?;
        let parts: Vec<_> = url.path().trim_end_matches('/').split('/').skip(1).collect();
        let (kind, index) = match parts.as_slice() {
            [_, _, "issues", _] => (AttachmentKind::Issue, 3),
            [_, _, "pull", _] | [_, _, "pull", _, "files" | "commits"] => (AttachmentKind::PullRequest, 3),
            [_, _, "actions", "runs", _] | [_, _, "actions", "runs", _, "job", _] => (AttachmentKind::ActionsRun, 4),
            _ => return Ok(None),
        };
        let valid_name = |s: &str| {
            !s.is_empty() && s.len() <= 100 && s != "." && s != ".."
                && s.bytes().all(|b| b.is_ascii_alphanumeric() || b"-_.".contains(&b))
        };
        ensure!(
            url.host_str() == Some("github.com") && url.username().is_empty()
                && url.password().is_none() && url.port().is_none()
                && valid_name(parts[0]) && valid_name(parts[1])
                && parts[index].bytes().all(|b| b.is_ascii_digit()),
            "некоректний шлях GitHub"
        );
        let number = parts[index].parse().context("некоректний номер GitHub")?;
        ensure!(number > 0, "номер має бути додатним");
        Ok(Some(Self { kind, owner: parts[0].into(), repo: parts[1].into(), number }))
    }

    pub async fn load(&self) -> Result<String> {
        let repo = format!("{}/{}", self.owner, self.repo);
        let part = match self.kind {
            AttachmentKind::Issue => "issues",
            AttachmentKind::PullRequest => "pulls",
            AttachmentKind::ActionsRun => "actions/runs",
        };
        let endpoint = format!("repos/{repo}/{part}/{}", self.number);
        let number = self.number.to_string();
        let repo_url = format!("https://github.com/{repo}");
        let args = match self.kind {
            AttachmentKind::Issue => vec!["api", "--hostname", "github.com", "--method", "GET", &endpoint],
            AttachmentKind::PullRequest => vec!["api", "--hostname", "github.com", "--method", "GET", "--header", "Accept: application/vnd.github.diff", &endpoint],
            AttachmentKind::ActionsRun => vec!["run", "view", &number, "--repo", &repo_url, "--log-failed"],
        };
        let (response, clipped) = tokio::time::timeout(Duration::from_secs(15), async {
            let mut child = Command::new("gh")
                .args(args)
                .env("NO_COLOR", "1")
                .env("GH_PROMPT_DISABLED", "1")
                .env("GH_NO_UPDATE_NOTIFIER", "1")
                .stdin(Stdio::null())
                .stdout(Stdio::piped())
                .stderr(Stdio::null())
                .kill_on_drop(true)
                .spawn()
                .context("не вдалося запустити GitHub CLI (gh) на сервері")?;
            const MAX_RESPONSE: usize = 512 * 1024;
            let mut bytes = std::collections::VecDeque::new();
            let mut clipped = false;
            let mut stream = child.stdout.take().context("немає потоку відповіді gh")?;
            let mut buffer = [0; 8192];
            loop {
                let n = stream.read(&mut buffer).await?;
                if n == 0 {
                    break;
                }
                let extra = (bytes.len() + n).saturating_sub(MAX_RESPONSE);
                clipped |= extra > 0;
                if self.kind == AttachmentKind::ActionsRun && extra > 0 {
                    bytes.drain(..extra);
                    bytes.extend(&buffer[..n]);
                } else {
                    bytes.extend(&buffer[..n - extra]);
                }
            }
            ensure!(self.kind != AttachmentKind::Issue || !clipped, "відповідь GitHub завелика");
            ensure!(
                child.wait().await?.success(),
                "gh не зміг прочитати вкладення. Перевірте gh auth status і доступ до репозиторію."
            );
            Ok::<_, anyhow::Error>((Vec::from(bytes), clipped))
        }).await.context("GitHub не відповів за 15 секунд")??;

        if self.kind != AttachmentKind::Issue {
            let text = String::from_utf8_lossy(&response);
            let limit = 5000;
            if self.kind == AttachmentKind::ActionsRun {
                let tail = text.chars().rev().take(limit).collect::<Vec<_>>().into_iter().rev().collect::<String>();
                let prefix = if clipped || tail.len() < text.len() { "[Остання частина логу]\n" } else { "" };
                return Ok(format!("{prefix}{tail}"));
            }
            return Ok(kerno::agent::tools::clip(&text, limit));
        }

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
        let link = GithubLink::from_message("https://github.com/acme/app/issues/42#issuecomment-1\nПеревір причину").unwrap().unwrap();
        assert_eq!((&*link.owner, &*link.repo, link.number), ("acme", "app", 42));
        assert!(GithubLink::from_message("https://github.com/acme/app/issues/--help").is_err());
        assert_eq!(GithubLink::from_message("https://github.com/acme/app/pull/42").unwrap().unwrap().kind, AttachmentKind::PullRequest);
        assert_eq!(GithubLink::from_message("https://github.com/acme/app/actions/runs/42").unwrap().unwrap().kind, AttachmentKind::ActionsRun);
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
