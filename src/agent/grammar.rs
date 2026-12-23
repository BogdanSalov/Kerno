//! Constrained decoding: граматика JSON, яка перевіряє префікс побайтово.
//!
//! На кожному кроці генерації токени, після яких текст перестає бути префіксом валідного
//! JSON-об'єкта, відкидаються ще до семплінгу. Тому навіть мала чи слабка модель не може
//! зламати формат виклику інструмента: вона обирає лише серед допустимих продовжень.
//!
//! Верхній рівень — завжди один об'єкт `{...}`; коли він закривається, генерація зупиняється.
//! Якщо ліміт токенів вичерпано посеред об'єкта, [`JsonGrammar::closing_suffix`] дописує
//! мінімальне закінчення (закриває рядок, підставляє `null`, закриває дужки).

/// Максимальна вкладеність об'єктів і масивів.
const MAX_DEPTH: usize = 8;
/// Скільки пробільних символів поспіль дозволено поза рядками (захист від зациклення на пробілах).
const MAX_WS_RUN: u8 = 3;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Ctx {
    Obj,
    Arr,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Esc {
    No,
    Backslash,
    /// Скільки hex-цифр \uXXXX ще чекаємо.
    Hex(u8),
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Num {
    Minus,
    Zero,
    Int,
    Dot,
    Frac,
    E,
    ESign,
    Exp,
}

impl Num {
    fn terminal(self) -> bool {
        matches!(self, Num::Zero | Num::Int | Num::Frac | Num::Exp)
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum St {
    /// Початок: чекаємо `{`.
    Start,
    /// Чекаємо значення (після `:`, `[` або `,` у масиві).
    Value,
    /// Одразу після `[`: значення або `]`.
    ValueOrEnd,
    /// Одразу після `{`: ключ або `}`.
    KeyOrEnd,
    /// Після `,` в об'єкті: лише ключ.
    Key,
    Colon,
    /// Після значення всередині контейнера: `,` або закриваюча дужка.
    After,
    Str {
        key: bool,
        esc: Esc,
    },
    Num(Num),
    Lit {
        word: &'static [u8],
        pos: u8,
    },
    FileMarker { tail: &'static [u8], pos: usize },
    Done,
}

#[derive(Clone, Debug)]
pub struct JsonGrammar {
    stack: Vec<Ctx>,
    st: St,
    ws: u8,
    file_blocks: bool,
    one_line: bool,
    key_bytes: [u8; 7],
    key_len: usize,
    file_field: Option<bool>, // true allows the empty old fragment

}

impl Default for JsonGrammar {
    fn default() -> Self {
        Self::new()
    }
}

impl JsonGrammar {
    pub fn new() -> Self {
        JsonGrammar {
            stack: Vec::with_capacity(MAX_DEPTH),
            st: St::Start,
            ws: 0,
            file_blocks: false,
            one_line: false,
            key_bytes: [0; 7],
            key_len: 0,
            file_field: None,
        }
    }

    pub(super) fn with_file_blocks(mut self) -> Self {
        self.file_blocks = true;
        self
    }

    /// Далі JSON лише в один рядок. Розбитий на рядки заголовок обмеження пробілів робить нерівним,
    /// і модель переносить цей відступ на текст файлів та роздільник, якого тоді не видно.
    pub(super) fn on_one_line(mut self) -> Self {
        self.one_line = true;
        self
    }

    /// Об'єкт верхнього рівня закрито.
    pub fn is_done(&self) -> bool {
        self.st == St::Done
    }

    /// Подає байти; false — якщо хоч один із них недопустимий (стан тоді невизначений).
    pub fn feed_all(&mut self, bytes: &[u8]) -> bool {
        bytes.iter().all(|&b| self.feed(b))
    }

    /// Чи лишиться текст валідним префіксом після цих байтів (стан не змінюється).
    pub fn accepts(&self, bytes: &[u8]) -> Option<Self> {
        if bytes.is_empty() {
            return None;
        }
        let mut g = self.clone();
        g.feed_all(bytes).then_some(g)
    }

    fn after_value(&mut self) {
        self.st = if self.stack.is_empty() {
            St::Done
        } else {
            St::After
        };
    }

    fn open(&mut self, c: Ctx) -> bool {
        if self.stack.len() >= MAX_DEPTH {
            return false;
        }
        self.stack.push(c);
        self.st = if c == Ctx::Obj {
            St::KeyOrEnd
        } else {
            St::ValueOrEnd
        };
        true
    }

    fn close(&mut self, b: u8) -> bool {
        let want = match self.stack.last() {
            Some(Ctx::Obj) => b'}',
            Some(Ctx::Arr) => b']',
            None => return false,
        };
        if b != want {
            return false;
        }
        self.stack.pop();
        self.after_value();
        true
    }

    fn start_value(&mut self, b: u8) -> bool {
        match b {
            b'{' => self.open(Ctx::Obj),
            b'[' => self.open(Ctx::Arr),
            b'"' => {
                self.st = St::Str {
                    key: false,
                    esc: Esc::No,
                };
                true
            }
            b'-' => {
                self.st = St::Num(Num::Minus);
                true
            }
            b'0' => {
                self.st = St::Num(Num::Zero);
                true
            }
            b'1'..=b'9' => {
                self.st = St::Num(Num::Int);
                true
            }
            b't' => self.lit(b"true"),
            b'f' => self.lit(b"false"),
            b'n' => self.lit(b"null"),
            _ => false,
        }
    }

    fn lit(&mut self, word: &'static [u8]) -> bool {
        self.st = St::Lit { word, pos: 1 };
        true
    }

    pub fn feed(&mut self, b: u8) -> bool {
        let ws = matches!(b, b' ' | b'\n' | b'\t' | b'\r');
        let in_token = matches!(self.st, St::Str { .. } | St::Lit { .. })
            || matches!(self.st, St::FileMarker { tail, pos } if tail.len() == 1 || (1..=5).contains(&pos))
            || matches!(self.st, St::Num(n) if !n.terminal());
        if ws && !in_token && self.st != St::Done {
            if let St::Num(_) = self.st {
                // пробіл завершує число
                self.after_value();
            }
            self.ws += 1;
            return self.ws <= MAX_WS_RUN && !(self.one_line && matches!(b, b'\n' | b'\r'));
        }
        self.ws = 0;
        match self.st {
            St::Done => false,
            St::Start => b == b'{' && self.open(Ctx::Obj),
            St::Value => match self.file_field.take() {
                None => self.start_value(b),
                Some(old) => {
                    let tail: &[u8] = match b {
                        b'{' => b"\"text\":true}",
                        b'"' if old => b"\"",
                        _ => return false,
                    };
                    self.st = St::FileMarker { tail, pos: 0 };
                    true
                }
            },
            St::FileMarker { tail, pos } => {
                if tail[pos] != b {
                    return false;
                }
                if pos + 1 == tail.len() {
                    self.after_value();
                } else {
                    self.st = St::FileMarker { tail, pos: pos + 1 };
                }
                true
            }
            St::ValueOrEnd => b == b']' && self.close(b) || self.start_value(b),
            St::KeyOrEnd | St::Key => {
                if b == b'"' {
                    self.key_len = 0;
                    self.st = St::Str {
                        key: true,
                        esc: Esc::No,
                    };
                    true
                } else {
                    self.st == St::KeyOrEnd && b == b'}' && self.close(b)
                }
            }
            St::Colon => {
                if b == b':' {
                    self.st = St::Value;
                    true
                } else {
                    false
                }
            }
            St::After => match (b, self.stack.last()) {
                (b',', Some(Ctx::Obj)) => {
                    self.st = St::Key;
                    true
                }
                (b',', Some(Ctx::Arr)) => {
                    self.st = St::Value;
                    true
                }
                (b'}' | b']', _) => self.close(b),
                _ => false,
            },
            St::Str { key, esc } => match esc {
                Esc::No => match b {
                    b'"' => {
                        if key {
                            if self.file_blocks && self.stack.len() >= 2 {
                                self.file_field = match self.key_bytes.get(..self.key_len) {
                                    Some(b"old") => Some(true),
                                    Some(b"new" | b"content") => Some(false),
                                    _ => None,
                                };
                            }
                            self.st = St::Colon;
                        } else {
                            self.after_value();
                        }
                        true
                    }
                    b'\\' => {
                        // Agent protocol keys are literal ASCII identifiers.
                        if key && self.file_blocks {
                            return false;
                        }
                        self.st = St::Str {
                            key,
                            esc: Esc::Backslash,
                        };
                        true
                    }
                    0..=0x1f => false,
                    _ => {
                        if key && self.file_blocks && self.key_len <= self.key_bytes.len() {
                            if let Some(slot) = self.key_bytes.get_mut(self.key_len) {
                                *slot = b;
                            }
                            self.key_len += 1;
                        }
                        true
                    }
                },
                Esc::Backslash => {
                    let next = match b {
                        b'"' | b'\\' | b'/' | b'b' | b'f' | b'n' | b'r' | b't' => Esc::No,
                        b'u' => Esc::Hex(4),
                        _ => return false,
                    };
                    self.st = St::Str { key, esc: next };
                    true
                }
                Esc::Hex(n) => {
                    if !b.is_ascii_hexdigit() {
                        return false;
                    }
                    self.st = St::Str {
                        key,
                        esc: if n == 1 { Esc::No } else { Esc::Hex(n - 1) },
                    };
                    true
                }
            },
            St::Lit { word, pos } => {
                if word.get(pos as usize) != Some(&b) {
                    return false;
                }
                if pos as usize + 1 == word.len() {
                    self.after_value();
                } else {
                    self.st = St::Lit { word, pos: pos + 1 };
                }
                true
            }
            St::Num(n) => {
                let next = match (n, b) {
                    (Num::Minus, b'0') => Some(Num::Zero),
                    (Num::Minus, b'1'..=b'9') => Some(Num::Int),
                    (Num::Int, b'0'..=b'9') => Some(Num::Int),
                    (Num::Zero | Num::Int, b'.') => Some(Num::Dot),
                    (Num::Zero | Num::Int | Num::Frac, b'e' | b'E') => Some(Num::E),
                    (Num::Dot | Num::Frac, b'0'..=b'9') => Some(Num::Frac),
                    (Num::E, b'+' | b'-') => Some(Num::ESign),
                    (Num::E | Num::ESign | Num::Exp, b'0'..=b'9') => Some(Num::Exp),
                    _ => None,
                };
                match next {
                    Some(n) => {
                        self.st = St::Num(n);
                        true
                    }
                    // Число закінчилось: цей байт має бути `,` або дужкою.
                    None if n.terminal() => {
                        self.after_value();
                        self.feed(b)
                    }
                    None => false,
                }
            }
        }
    }

    /// Найкоротше закінчення, яке робить поточний префікс валідним JSON.
    pub fn closing_suffix(&self) -> Vec<u8> {
        let mut g = self.clone();
        let mut out = Vec::new();
        g.ws = 0;
        for _ in 0..256 {
            let b = match g.st {
                St::Done => return out,
                St::Start => b'{',
                St::Value if g.file_field.is_some() => b'{',
                St::Value => b'n',
                St::FileMarker { tail, pos } => tail[pos],
                St::Lit { word, pos } => word[pos as usize],
                St::Colon => b':',
                St::Key => b'"',
                St::Str {
                    esc: Esc::Backslash,
                    ..
                } => b'n',
                St::Str {
                    esc: Esc::Hex(_), ..
                } => b'0',
                St::Str { .. } => b'"',
                St::Num(n) if !n.terminal() => b'0',
                St::KeyOrEnd | St::ValueOrEnd | St::After | St::Num(_) => match g.stack.last() {
                    Some(Ctx::Obj) => b'}',
                    _ => b']',
                },
            };
            if !g.feed(b) {
                break;
            }
            out.push(b);
        }
        out
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn valid(s: &str) -> bool {
        let mut g = JsonGrammar::new();
        g.feed_all(s.as_bytes()) && g.is_done()
    }

    #[test]
    fn agent_headers_require_file_markers_during_sampling() {
        for (name, value, alternative) in [
            ("new", r#"{"text": true}"#, r#""escaped source""#),
            ("content", r#"{"text":true}"#, r#""source""#),
            ("old", r#""""#, r#""old source""#),
        ] {
            let mut grammar = JsonGrammar::new().with_file_blocks();
            let header = format!(r#"{{"tool":"code_edit_batch","args":{{"edits":[{{"path":"a.rs","{name}":"#);
            assert!(grammar.feed_all(header.as_bytes()));
            assert!(grammar.accepts(alternative.as_bytes()).is_none());
            let rest = format!("{value}}}]}}}}");
            assert!(grammar.feed_all(rest.as_bytes()));
            assert!(grammar.is_done());
        }
    }

    #[test]
    fn accepts_valid_objects() {
        for s in [
            r#"{}"#,
            r#"{"a": 1}"#,
            r#"{"thought": "x", "tool": "calc", "args": {"expr": "2*(3+4)"}}"#,
            r#"{"a": [1, -2.5e3, true, false, null, "s\n\u0041", {"b": []}]}"#,
            "{\"answer\": \"Привіт, світе\"}",
            r#"{"n":0,"m":10}"#,
        ] {
            assert!(valid(s), "{s}");
            assert!(serde_json::from_str::<serde_json::Value>(s).is_ok());
        }
    }

    #[test]
    fn rejects_invalid() {
        for s in [
            r#"[1]"#,
            r#"{"a" 1}"#,
            r#"{"a": 01}"#,
            r#"{"a": tru}"#,
            r#"{"a": 1,}"#,
            r#"{a: 1}"#,
            r#"{"a": "x\q"}"#,
            r#"{"a": 1}}"#,
            "{\"a\": \"line\nbreak\"}",
            "{          \"a\": 1}",
        ] {
            let mut g = JsonGrammar::new();
            assert!(!(g.feed_all(s.as_bytes()) && g.is_done()), "{s}");
        }
    }

    #[test]
    fn closing_suffix_completes_any_prefix() {
        let full =
            r#"{"thought": "a\"b", "tool": "calc", "args": {"expr": "1", "x": [1.5, -2e1, tru"#;
        for cut in 0..=full.len() {
            let mut g = JsonGrammar::new();
            if !g.feed_all(&full.as_bytes()[..cut]) {
                continue;
            }
            let mut s = full.as_bytes()[..cut].to_vec();
            s.extend(g.closing_suffix());
            let s = String::from_utf8(s).unwrap();
            assert!(
                serde_json::from_str::<serde_json::Value>(&s).is_ok(),
                "cut {cut}: {s}"
            );
        }
    }
}
