//! Довготривала пам'ять поза вагами.
//!
//! - Запис: після репліки «екстрактор фактів» (тут — правила замість малої моделі)
//!   виділяє твердження про користувача, а [`embed_text`] перетворює їх на вектор.
//! - Перевірка: питання й гіпотетичні фрази не записуються; новий факт із тим самим
//!   ключем (наприклад, ім'я) замінює старий, щоб не було суперечностей.
//! - Читання: косинусна подібність, top-k, з урахуванням «сили» факту. Факт має ділити із запитом
//!   змістовне слово: збіг самих лише прийменників не робить його доречним.
//! - Ієрархія: робоча пам'ять — стан SSM; епізодична — факти останніх сесій;
//!   семантична — підтверджені факти після консолідації («сну»).
//! - Забування: епізодичні факти, до яких не звертались, слабшають і зникають.
//!
//! Сховище зберігається у JSON через serde.

use std::collections::HashSet;
use std::path::Path;
use std::sync::LazyLock;

use regex::Regex;
use serde::{Deserialize, Serialize};

use crate::rank::stems;
use crate::tensor::cosine;

/// Початок ключа фактів, які зберіг агент, а не [`extract_facts`].
pub const AGENT_KEY: &str = "agent:";

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum MemKind {
    Episodic,
    Semantic,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Fact {
    pub id: u64,
    pub text: String,
    pub key: String,
    pub kind: MemKind,
    pub session: u32,
    pub strength: f32,
    pub hits: u32,
    /// Звернення з моменту останньої консолідації.
    pub recent_hits: u32,
    #[serde(skip)]
    pub emb: Vec<f32>,
}

#[derive(Clone, Debug, Serialize)]
pub struct Recalled {
    pub text: String,
    pub score: f32,
    pub kind: MemKind,
}

#[derive(Clone, Debug, Serialize, PartialEq)]
pub enum WriteOutcome {
    Added,
    Replaced { old: String },
    Duplicate,
}

#[derive(Clone, Debug, Default, Serialize)]
pub struct ConsolidationReport {
    pub promoted: usize,
    pub merged: usize,
    pub forgotten: usize,
    pub total: usize,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct MemoryStore {
    pub dim: usize,
    pub facts: Vec<Fact>,
    pub next_id: u64,
    pub session: u32,
}

/// Хешований ембедінг символьних триграм і слів (feature hashing).
/// У продакшні тут буде нейронний енкодер речень; інтерфейс той самий.
pub fn embed_text(text: &str, dim: usize) -> Vec<f32> {
    let norm: String = text
        .to_lowercase()
        .chars()
        .map(|c| {
            if c.is_alphanumeric() || c == '\'' {
                c
            } else {
                ' '
            }
        })
        .collect();
    let mut v = vec![0.0f32; dim];
    let mut add = |s: &str, w: f32| {
        // FNV-1a
        let mut h: u64 = 0xcbf2_9ce4_8422_2325;
        for b in s.bytes() {
            h ^= b as u64;
            h = h.wrapping_mul(0x0100_0000_01b3);
        }
        let sign = if (h >> 63) == 0 { 1.0 } else { -1.0 };
        v[(h % dim as u64) as usize] += sign * w;
    };
    for word in norm.split_whitespace() {
        add(word, 1.0);
        let chars: Vec<char> = format!(" {word} ").chars().collect();
        for tri in chars.windows(3) {
            add(&tri.iter().collect::<String>(), 0.5);
        }
    }
    let n = v.iter().map(|x| x * x).sum::<f32>().sqrt();
    if n > 0.0 {
        v.iter_mut().for_each(|x| *x /= n);
    }
    v
}

/// Шаблони фактів: (фраза, ключ, чи може бути кілька значень).
const PATTERNS: &[(&str, &str, bool)] = &[
    ("мене звати", "name", false),
    ("моє ім'я", "name", false),
    ("my name is", "name", false),
    ("я живу в", "city", false),
    ("я живу у", "city", false),
    ("я з ", "from", false),
    ("я працюю", "job", false),
    ("мені ", "age", false),
    ("я не люблю", "dislikes", true),
    ("я люблю", "likes", true),
    ("мені подобається", "likes", true),
    ("мій улюблений", "favorite", true),
    ("моя улюблена", "favorite", true),
    ("моє улюблене", "favorite", true),
    ("я вивчаю", "learning", true),
    ("у мене є", "has", true),
];

const HYPOTHETICAL: &[&str] = &["якщо", "якби", "можливо", "мабуть", "уяви", "if "];

/// Вік: «мені 30», «мені вже 30 років», але не «напиши мені програму на 10 рядків».
static AGE: LazyLock<Regex> = LazyLock::new(|| {
    let filler = r"(?:(?:вже|уже|зараз|лише|тільки|скоро|майже|буде|є|виповни\p{L}*)\s+)*";
    Regex::new(&format!(
        r"\bмені\s+{filler}\d{{1,3}}\s+(?:рок|рік|літ)|(?:^|[,;:—–-]\s*|\s(?:і|й|та|а)\s+)мені\s+{filler}\d{{1,3}}(?:\s*[,.!;]|\s+(?:і|й|та|а|але)\s|\s*$)"
    ))
    .expect("вираз перевірено тестами")
});

/// Слова про самого користувача: з ними доречний будь-який факт, який він про себе сказав.
const PERSONAL: &[&str] = &["я", "мене", "мені", "мій", "моя", "моє", "мої", "мого", "моєї", "моїх", "i", "me", "my"];

fn is_personal(text: &str) -> bool {
    text.to_lowercase()
        .split(|c: char| !c.is_alphanumeric())
        .any(|w| PERSONAL.contains(&w))
}

/// Фрагмент програми, а не твердження.
pub fn looks_like_code(text: &str) -> bool {
    text.contains("```")
        || text.contains("#include")
        || text.contains(['{', '}'])
        || text.contains("();")
        || text.contains("\n    ")
        || text.contains("\n\t")
}

/// «Мала модель-екстрактор»: виділяє з репліки користувача твердження про нього.
/// Повертає (ключ, текст факту, multi).
pub fn extract_facts(user_text: &str) -> Vec<(String, String, bool)> {
    let mut out = Vec::new();
    for raw in user_text.split_inclusive(['.', '!', '?', '\n']) {
        let s = raw.trim();
        if s.is_empty() || s.ends_with('?') {
            continue; // питання — не факт
        }
        let low = s.to_lowercase();
        if HYPOTHETICAL.iter().any(|h| low.contains(h)) {
            continue; // гіпотетичне — не записуємо
        }
        let mut found: Vec<(usize, &str, bool)> = PATTERNS.iter().filter_map(|&(pat, key, multi)| {
            let pos = if key == "age" {
                // «мені …» — лише якщо далі вік.
                let age = AGE.find(&low)?;
                age.start() + age.as_str().find(pat)?
            } else {
                // Лише з початку слова: у «реалізація з циклом» немає «я з ».
                low.match_indices(pat).map(|(i, _)| i).find(|&i| !low[..i].ends_with(char::is_alphanumeric))?
            };
            Some((pos, key, multi))
        }).collect();
        // «Я живу в Дніпрі, мені 25 років і мене звати Богдан» — три факти: кожен має оновлюватися окремо.
        found.sort_by_key(|f| f.0);
        if low.len() != s.len() {
            found.truncate(1); // позиції в малих літерах не збігаються з оригіналом
        }
        for (i, &(pos, key, multi)) in found.iter().enumerate() {
            let start = if i == 0 { 0 } else { pos };
            let end = found.get(i + 1).map_or(s.len(), |next| next.0);
            let mut text = s[start..end].trim_end_matches(['.', '!', ',', ';', ' ']);
            if end < s.len() {
                for joint in [" і", " й", " та", " а", " а також", " and"] {
                    text = text.strip_suffix(joint).unwrap_or(text).trim_end_matches([',', ' ']);
                }
            }
            out.push((key.to_string(), text.to_string(), multi));
        }
    }
    out
}

/// Факти з прохання «запам'ятай, що…»: відомі види окремо, а решта тексту (None) — як є.
pub fn facts_to_keep(text: &str) -> Vec<(Option<(String, bool)>, String)> {
    let known = extract_facts(text);
    let mut rest = text.to_owned();
    for (_, fact, _) in &known {
        rest = rest.replacen(fact.as_str(), "", 1);
    }
    let rest = if known.is_empty() { text } else { rest.trim_matches(|c: char| !c.is_alphanumeric()) };
    let mut out: Vec<_> = known.into_iter().map(|(key, fact, multi)| (Some((key, multi)), fact)).collect();
    if out.is_empty() || rest.split_whitespace().count() >= 3 {
        out.push((None, rest.to_owned()));
    }
    out
}

impl MemoryStore {
    pub fn new(dim: usize) -> Self {
        MemoryStore {
            dim,
            facts: Vec::new(),
            next_id: 1,
            session: 1,
        }
    }

    pub fn write(&mut self, key: &str, text: &str, multi: bool) -> WriteOutcome {
        let emb = embed_text(text, self.dim);
        if let Some(f) = self
            .facts
            .iter_mut()
            .find(|f| f.text.eq_ignore_ascii_case(text) || cosine(&f.emb, &emb) > 0.95)
        {
            f.strength = (f.strength + 0.2).min(1.0);
            return WriteOutcome::Duplicate;
        }
        let mut outcome = WriteOutcome::Added;
        if !multi {
            if let Some(i) = self.facts.iter().position(|f| f.key == key) {
                outcome = WriteOutcome::Replaced {
                    old: self.facts.remove(i).text,
                };
            }
        }
        self.facts.push(Fact {
            id: self.next_id,
            text: text.to_string(),
            key: key.to_string(),
            kind: MemKind::Episodic,
            session: self.session,
            strength: 1.0,
            hits: 0,
            recent_hits: 0,
            emb,
        });
        self.next_id += 1;
        outcome
    }

    pub fn retrieve(&mut self, query: &str, k: usize) -> Vec<Recalled> {
        let q = embed_text(query, self.dim);
        let asked: HashSet<String> = stems(query).into_iter().collect();
        let personal = is_personal(query);
        let mut scored: Vec<(f32, usize)> = self
            .facts
            .iter()
            .enumerate()
            .filter(|(_, f)| {
                (personal && !f.key.starts_with(AGENT_KEY)) || stems(&f.text).iter().any(|s| asked.contains(s))
            })
            .map(|(i, f)| {
                let boost = if f.kind == MemKind::Semantic {
                    1.1
                } else {
                    1.0
                };
                (cosine(&q, &f.emb) * (0.5 + 0.5 * f.strength) * boost, i)
            })
            .filter(|(s, _)| *s > 0.12)
            .collect();
        scored.sort_by(|a, b| b.0.total_cmp(&a.0));
        scored.truncate(k);
        scored
            .into_iter()
            .map(|(s, i)| {
                let f = &mut self.facts[i];
                f.hits += 1;
                f.recent_hits += 1;
                Recalled {
                    text: f.text.clone(),
                    score: s,
                    kind: f.kind,
                }
            })
            .collect()
    }

    /// «Сон»: підсилює використані факти, переводить підтверджені в семантичну пам'ять,
    /// зливає дублікати й забуває слабкі епізодичні факти.
    pub fn consolidate(&mut self) -> ConsolidationReport {
        let mut rep = ConsolidationReport::default();
        for f in self.facts.iter_mut() {
            if f.recent_hits > 0 {
                f.strength = (f.strength + 0.2 * f.recent_hits as f32).min(1.0);
                if f.kind == MemKind::Episodic {
                    f.kind = MemKind::Semantic;
                    rep.promoted += 1;
                }
            } else if f.kind == MemKind::Episodic {
                f.strength *= 0.6;
            } else {
                f.strength *= 0.95;
            }
            f.recent_hits = 0;
        }
        // Злиття близьких фактів (залишаємо новіший).
        let mut i = 0;
        while i < self.facts.len() {
            let dup = (i + 1..self.facts.len())
                .any(|j| cosine(&self.facts[i].emb, &self.facts[j].emb) > 0.9);
            if dup {
                self.facts.remove(i);
                rep.merged += 1;
            } else {
                i += 1;
            }
        }
        let before = self.facts.len();
        self.facts.retain(|f| f.strength >= 0.25);
        rep.forgotten = before - self.facts.len();
        rep.total = self.facts.len();
        self.session += 1;
        rep
    }

    pub fn save(&self, path: &Path) -> anyhow::Result<()> {
        crate::storage::save_json(path, self)
    }

    pub fn load_or_new(path: &Path, dim: usize) -> Self {
        let mut m: MemoryStore = crate::storage::load_json(path)
            .unwrap_or_else(|| MemoryStore::new(dim));
        // Давніші версії записували як факти прохання («напиши мені … на 10 елементів») і код.
        m.facts.retain(|f| {
            let valid = if f.key.starts_with(AGENT_KEY) {
                !looks_like_code(&f.text)
            } else {
                extract_facts(&f.text).iter().any(|(key, ..)| *key == f.key)
            };
            if !valid {
                tracing::info!("прибираю з пам'яті те, що не є фактом про користувача: {}", f.text);
            }
            valid
        });
        for f in m.facts.iter_mut() {
            f.emb = embed_text(&f.text, m.dim);
        }
        m
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn write_all(m: &mut MemoryStore, text: &str) {
        for (k, t, multi) in extract_facts(text) {
            m.write(&k, &t, multi);
        }
    }

    #[test]
    fn extracts_writes_and_recalls() {
        let mut m = MemoryStore::new(256);
        write_all(
            &mut m,
            "Привіт! Мене звати Богдан. Я живу в Києві. Я люблю Rust. Як справи?",
        );
        assert_eq!(m.facts.len(), 3);
        let r = m.retrieve("Як мене звати?", 1);
        assert!(r[0].text.contains("Богдан"), "{r:?}");
        let r = m.retrieve("Де я живу?", 1);
        assert!(r[0].text.contains("Києві"), "{r:?}");
    }

    #[test]
    fn one_sentence_may_hold_several_facts() {
        let mut m = MemoryStore::new(256);
        write_all(&mut m, "я живу в Дніпрі мені 25 років і мене звати Богдан");
        let facts: Vec<_> = m.facts.iter().map(|f| (f.key.as_str(), f.text.as_str())).collect();
        assert_eq!(facts, [("city", "я живу в Дніпрі"), ("age", "мені 25 років"), ("name", "мене звати Богдан")]);
        write_all(&mut m, "Я живу у Києві.");
        assert_eq!(m.facts.len(), 3, "нове місто замінює лише старе місто");
        assert!(m.facts.iter().all(|f| !f.text.contains("Дніпрі")));
        assert_eq!(extract_facts("Мені подобається Rust 2021")[0].0, "likes");

        let kept = facts_to_keep("мене звати Богдан. Пароль від Wi-Fi на холодильнику");
        assert_eq!(kept[1], (None, "Пароль від Wi-Fi на холодильнику".into()));
        assert_eq!(facts_to_keep("код 10.5 від дверей"), [(None, "код 10.5 від дверей".into())]);
    }

    #[test]
    fn newer_fact_replaces_conflicting_one() {
        let mut m = MemoryStore::new(256);
        write_all(&mut m, "Я живу в Києві.");
        let out = m.write("city", "Я живу у Львові", false);
        assert!(matches!(out, WriteOutcome::Replaced { .. }));
        assert_eq!(m.facts.len(), 1);
        // Гіпотетичне й питання не записуються.
        assert!(extract_facts("Якби мене звати Іван...").is_empty());
        assert!(extract_facts("Мене звати Іван?").is_empty());
    }

    #[test]
    fn requests_are_not_facts() {
        for text in [
            "напиши мені сортування бульбашкою в c++ на 10 елементів",
            "Дай мені 5 прикладів",
            "Потрібна реалізація з циклом",
        ] {
            assert!(extract_facts(text).is_empty(), "{text}");
        }
        for text in ["Мені 30", "Привіт, мені 30 років!", "Мені вже 30, і я люблю каву", "Зараз мені 30 років"] {
            assert_eq!(extract_facts(text)[0].0, "age", "{text}");
        }
    }

    #[test]
    fn recall_needs_a_shared_topic() {
        let mut m = MemoryStore::new(256);
        write_all(&mut m, "Мене звати Богдан. Я живу в Києві. Мені 30 років.");
        m.write("agent:1", "Код сортування бульбашкою в C++ збережено в sort.cpp", true);
        assert!(m.retrieve("як думаєш в чому причина війни в Україні", 3).is_empty());
        for (query, fact) in [
            ("Як мене звуть?", "Богдан"),
            ("Де я живу?", "Києві"),
            ("Яка погода в Києві?", "Києві"),
            ("Скільки мені років?", "30"),
            ("Де код сортування?", "sort.cpp"),
        ] {
            assert!(m.retrieve(query, 1).iter().any(|r| r.text.contains(fact)), "{query}");
        }
    }

    #[test]
    fn loading_drops_old_requests_and_code() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("m.json");
        let mut m = MemoryStore::new(256);
        write_all(&mut m, "Мене звати Богдан. Я люблю Rust.");
        m.write("age", "напиши мені сортування бульбашкою в c++ на 10 елементів", false);
        m.write("agent:1", "void bubbleSort(int a[], int n) { }", true);
        m.write("agent:2", "Користувач п'є чай без цукру", true);
        m.save(&path).unwrap();
        let left: Vec<String> = MemoryStore::load_or_new(&path, 256).facts.into_iter().map(|f| f.text).collect();
        assert_eq!(left, ["Мене звати Богдан", "Я люблю Rust", "Користувач п'є чай без цукру"]);
    }

    #[test]
    fn consolidation_promotes_and_forgets() {
        let mut m = MemoryStore::new(256);
        write_all(&mut m, "Мене звати Богдан. Я вивчаю японську.");
        m.retrieve("як мене звати", 1);
        m.consolidate();
        let name = m.facts.iter().find(|f| f.key == "name").unwrap();
        assert_eq!(name.kind, MemKind::Semantic);
        m.consolidate();
        m.consolidate();
        assert!(
            m.facts.iter().all(|f| f.key != "learning"),
            "невикористаний факт має забутися"
        );
        assert!(m.facts.iter().any(|f| f.key == "name"));
    }
}
