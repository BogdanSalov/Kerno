//! Optional semantic lookup. Starting the language server requires an explicit source position.
use std::io::{BufRead, BufReader, Write};
use std::path::{Path, PathBuf};
use std::process::{Child, ChildStdin, Command, Stdio};
use std::sync::mpsc::{self, Receiver};
use std::time::{Duration, Instant};

use anyhow::{Context, Result, ensure};
use serde_json::{Value, json};
use url::Url;

/// На повільному комп'ютері перше індексування проєкту триває хвилини.
const TIMEOUT: Duration = Duration::from_secs(600);

#[derive(Debug)]
pub(super) struct Analyzer {
    child: Child,
    stdin: ChildStdin,
    receive: Receiver<Value>,
    id: u64,
    ready: bool,
}

impl Drop for Analyzer {
    fn drop(&mut self) {
        let _ = self.child.kill();
        let _ = self.child.wait();
    }
}

impl Analyzer {
    pub(super) fn start(root: &Path) -> Result<Self> {
        let root_uri = Url::from_directory_path(root).map_err(|_| anyhow::anyhow!("некоректний шлях workspace"))?;
        let mut child = Command::new("rust-analyzer")
            .current_dir(root)
            .env("CARGO_NET_OFFLINE", "true")
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::null())
            .spawn()
            .context("не вдалося запустити rust-analyzer")?;
        let output = child.stdout.take().unwrap();
        let (send, receive) = mpsc::sync_channel(32);
        std::thread::spawn(move || {
            let mut reader = BufReader::new(output);
            while let Ok(message) = read_message(&mut reader) {
                if send.send(message).is_err() {
                    break;
                }
            }
        });
        let mut analyzer = Self { stdin: child.stdin.take().unwrap(), child, receive, id: 0, ready: false };
        analyzer.request("initialize", json!({
            "processId": std::process::id(),
            "rootUri": root_uri.as_str(),
            "workspaceFolders": [{"uri": root_uri.as_str(), "name": "workspace"}],
            "capabilities": {"experimental": {"serverStatusNotification": true}},
            "initializationOptions": {
                "cargo": {"buildScripts": {"enable": false}},
                "procMacro": {"enable": false},
                "checkOnSave": false,
                "files": {"watcher": "server"}
            }
        }))?;
        analyzer.send(json!({"jsonrpc": "2.0", "method": "initialized", "params": {}}))?;
        Ok(analyzer)
    }

    pub(super) fn lookup(&mut self, file: &Path, text: &str, line: usize, column: usize) -> Result<(Vec<Location>, Vec<Location>)> {
        let uri = Url::from_file_path(file).map_err(|_| anyhow::anyhow!("некоректний шлях до Rust-файлу"))?;
        self.send(json!({
            "jsonrpc": "2.0", "method": "textDocument/didOpen",
            "params": {"textDocument": {"uri": uri.as_str(), "languageId": "rust", "version": 1, "text": text}}
        }))?;
        let result = (|| {
            let deadline = Instant::now() + TIMEOUT;
            while !self.ready {
                self.receive(deadline)?;
            }
            let position = json!({"line": line, "character": column});
            let document = json!({"uri": uri.as_str()});
            let definition = self.request("textDocument/definition", json!({
                "textDocument": document, "position": position
            }))?;
            let references = self.request("textDocument/references", json!({
                "textDocument": document, "position": position, "context": {"includeDeclaration": false}
            }))?;
            Ok((locations(&definition), locations(&references)))
        })();
        self.send(json!({
            "jsonrpc": "2.0", "method": "textDocument/didClose",
            "params": {"textDocument": {"uri": uri.as_str()}}
        }))?;
        result
    }

    fn request(&mut self, method: &str, params: Value) -> Result<Value> {
        self.id += 1;
        let id = self.id;
        self.send(json!({"jsonrpc": "2.0", "id": id, "method": method, "params": params}))?;
        let deadline = Instant::now() + TIMEOUT;
        loop {
            let message = self.receive(deadline)?;
            if message["id"].as_u64() != Some(id) || message.get("method").is_some() {
                continue;
            }
            ensure!(message.get("error").is_none(), "rust-analyzer відхилив {method}: {}", message["error"]);
            return Ok(message["result"].clone());
        }
    }

    fn receive(&mut self, deadline: Instant) -> Result<Value> {
        let message = loop {
            crate::progress::check()?;
            let left = deadline.saturating_duration_since(Instant::now());
            match self.receive.recv_timeout(left.min(Duration::from_millis(250))) {
                Err(mpsc::RecvTimeoutError::Timeout) if !left.is_zero() => {}
                message => break message
                    .context("rust-analyzer не відповів: перевірте встановлення, Cargo-проєкт і локальні залежності")?,
            }
        };
        if message["method"] == "experimental/serverStatus" {
            self.ready = message["params"]["quiescent"].as_bool().unwrap_or(false);
        }
        if let Some(method) = message["method"].as_str() {
            if let Some(id) = message.get("id") {
                let response = match method {
                    "workspace/configuration" => {
                        let count = message["params"]["items"].as_array().map_or(0, Vec::len);
                        json!({"result": vec![Value::Null; count]})
                    }
                    "workspace/workspaceFolders" => json!({"result": null}),
                    "window/workDoneProgress/create" => json!({"result": null}),
                    _ => json!({"error": {"code": -32601, "message": "Unsupported client method"}}),
                };
                let mut response = response;
                response["jsonrpc"] = json!("2.0");
                response["id"] = id.clone();
                self.send(response)?;
            }
        }
        Ok(message)
    }

    fn send(&mut self, value: Value) -> Result<()> {
        let data = serde_json::to_vec(&value)?;
        write!(self.stdin, "Content-Length: {}\r\n\r\n", data.len())?;
        self.stdin.write_all(&data)?;
        self.stdin.flush()?;
        Ok(())
    }
}

fn read_message(reader: &mut impl BufRead) -> Result<Value> {
    let mut length = None;
    loop {
        let mut line = String::new();
        ensure!(reader.read_line(&mut line)? > 0, "rust-analyzer завершився");
        if line.trim().is_empty() {
            break;
        }
        if let Some(value) = line.strip_prefix("Content-Length:") {
            length = Some(value.trim().parse::<usize>()?);
        }
    }
    const MAX_MESSAGE: usize = 8 * 1024 * 1024;
    let size = length.filter(|&len| len <= MAX_MESSAGE).context("некоректний розмір повідомлення LSP")?;
    let mut bytes = vec![0; size];
    reader.read_exact(&mut bytes)?;
    Ok(serde_json::from_slice(&bytes)?)
}

pub(super) struct Location {
    pub path: PathBuf,
    pub line: usize,
}

fn locations(result: &Value) -> Vec<Location> {
    result.as_array().map_or(std::slice::from_ref(result), Vec::as_slice)
        .iter().filter_map(|value| {
            let uri = value["uri"].as_str().or_else(|| value["targetUri"].as_str())?;
            let path = Url::parse(uri).ok()?.to_file_path().ok()?;
            let range = value.get("range").unwrap_or(&value["targetSelectionRange"]);
            let line = usize::try_from(range["start"]["line"].as_u64()?).ok()?;
            Some(Location { path, line })
        }).collect()
}
