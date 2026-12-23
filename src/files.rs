//! Документи, які користувач додає в чат. Агент їх читає, але не змінює.

use std::path::{Path, PathBuf};

use axum::body::Bytes;
use axum::extract::{Path as UrlPath, Query, State};
use axum::http::{header, StatusCode};
use axum::response::IntoResponse;
use axum::Json;
use kerno::agent::docs::{self, Library};
use kerno::pipeline::Engine;
use serde::Deserialize;

use super::{AppError, AppState};

const MAX_TOTAL: u64 = 500 * 1024 * 1024;

#[derive(Deserialize)]
pub struct FileQuery {
    #[serde(default)]
    user_id: String,
    #[serde(default)]
    name: String,
}

fn list_in(dir: &Path) -> Vec<serde_json::Value> {
    Library { uploads: dir, project: None }.list().into_iter().map(|(name, size)| serde_json::json!({ "name": name, "size": size })).collect()
}

/// Ім'я без тек і службових символів: воно приходить з браузера.
fn file_name(name: &str) -> anyhow::Result<String> {
    let name: String = name.chars().filter(|c| !c.is_control() && !"/\\:*?\"<>|[]".contains(*c)).collect();
    let name = name.trim().trim_start_matches('.').to_owned();
    anyhow::ensure!(!name.is_empty(), "файл без назви");
    anyhow::ensure!(name.len() <= 200, "задовга назва файлу");
    Ok(name)
}

/// Записує файл; якщо ім'я зайняте, додає номер, а не затирає старий документ.
fn save(dir: &Path, name: &str, body: &[u8]) -> anyhow::Result<String> {
    use std::io::Write;
    let name = file_name(name)?;
    anyhow::ensure!(!body.is_empty(), "файл порожній");
    docs::check(&name, body)?;
    std::fs::create_dir_all(dir)?;
    let used: u64 = std::fs::read_dir(dir)?.flatten().filter_map(|e| e.metadata().ok()).map(|m| m.len()).sum();
    anyhow::ensure!(used + body.len() as u64 <= MAX_TOTAL, "документи займають понад {} МБ: приберіть зайві", MAX_TOTAL / 1024 / 1024);
    let (stem, extension) = name.rfind('.').map_or((name.as_str(), ""), |dot| name.split_at(dot));
    for n in 1..1000 {
        let name = if n == 1 { name.clone() } else { format!("{stem} ({n}){extension}") };
        match std::fs::OpenOptions::new().write(true).create_new(true).open(dir.join(&name)) {
            Ok(mut file) => {
                if let Err(error) = file.write_all(body) {
                    let _ = std::fs::remove_file(dir.join(&name));
                    return Err(error.into());
                }
                return Ok(name);
            }
            Err(error) if error.kind() == std::io::ErrorKind::AlreadyExists => {
                // Той самий файл, доданий удруге, лише зробив би питання про нього неоднозначним.
                let path = dir.join(&name);
                if path.metadata().is_ok_and(|m| m.len() == body.len() as u64) && std::fs::read(&path).is_ok_and(|old| old == body) {
                    return Ok(name);
                }
            }
            Err(error) => return Err(error.into()),
        }
    }
    anyhow::bail!("забагато файлів з однаковою назвою")
}

fn dir(st: &AppState, user: &str) -> PathBuf {
    Engine::documents_dir(&st.models.base.agent.dir, user)
}

pub async fn list(State(st): State<AppState>, Query(q): Query<FileQuery>) -> Result<impl IntoResponse, AppError> {
    let dir = dir(&st, &q.user_id);
    let files = tokio::task::spawn_blocking(move || list_in(&dir)).await?;
    Ok(Json(serde_json::json!({ "files": files })))
}

pub async fn upload(State(st): State<AppState>, Query(q): Query<FileQuery>, body: Bytes) -> Result<impl IntoResponse, AppError> {
    let dir = dir(&st, &q.user_id);
    let name = tokio::task::spawn_blocking(move || save(&dir, &q.name, &body)).await??;
    Ok(Json(serde_json::json!({ "name": name })))
}

pub async fn remove(State(st): State<AppState>, Query(q): Query<FileQuery>) -> Result<impl IntoResponse, AppError> {
    let path = dir(&st, &q.user_id).join(file_name(&q.name)?);
    tokio::task::spawn_blocking(move || std::fs::remove_file(path)).await??;
    Ok(Json(serde_json::json!({ "ok": true })))
}

/// Графік із відповіді чату. Файл ніколи не змінюється, тож клієнт може тримати його в кеші.
pub async fn chart(State(st): State<AppState>, UrlPath((user, name)): UrlPath<(String, String)>) -> Result<impl IntoResponse, StatusCode> {
    let id = name.strip_suffix(".png").filter(|id| id.len() == 32 && id.bytes().all(|b| b.is_ascii_hexdigit()));
    let path = Engine::charts_dir(&st.models.base.agent.dir, &user).join(format!("{}.png", id.ok_or(StatusCode::NOT_FOUND)?));
    let png = tokio::fs::read(path).await.map_err(|_| StatusCode::NOT_FOUND)?;
    Ok(([(header::CONTENT_TYPE, "image/png"), (header::CACHE_CONTROL, "private, max-age=31536000, immutable")], png))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn keeps_uploads_inside_and_never_overwrites() {
        let dir = tempfile::tempdir().unwrap();
        let docs = dir.path().join("docs");
        assert_eq!(save(&docs, "../../Договір.pdf", b"1").unwrap(), "Договір.pdf");
        assert_eq!(save(&docs, "Договір.pdf", b"2").unwrap(), "Договір (2).pdf");
        assert_eq!(save(&docs, "Договір.pdf", b"2").unwrap(), "Договір (2).pdf");
        assert_eq!(std::fs::read(docs.join("Договір.pdf")).unwrap(), b"1");
        assert_eq!(list_in(&docs).len(), 2);
        assert_eq!(save(&docs, "Makefile", b"1").unwrap(), "Makefile");
        assert_eq!(save(&docs, "Makefile", b"2").unwrap(), "Makefile (2)");
        assert!(save(&docs, "../..", b"1").is_err() && save(&docs, "", b"1").is_err());
        assert!(save(&docs, "photo.jpg", b"\xff\xd8\0").is_err());
    }
}
