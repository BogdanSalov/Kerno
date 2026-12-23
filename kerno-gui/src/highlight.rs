//! Підсвітка коду: ділить текст на ключові слова, рядки, коментарі, числа й виклики.
//!
//! Це не розбір мови, а лише поділ на лексеми, тож він працює і з недописаним кодом.
//! Те саме для телефона робить `Highlight.kt`: змінюючи одне, оновіть і друге.

#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Kind {
    Plain,
    Keyword,
    Str,
    Comment,
    Number,
    /// Ім'я функції, яку викликають або оголошують; у JSON — ключ.
    Name,
}

#[derive(Default)]
struct Lang {
    keywords: &'static str,
    /// Початок коментаря до кінця рядка.
    line: &'static str,
    block: Option<(&'static str, &'static str)>,
    quotes: &'static str,
    /// Рядки в лапках можуть тягнутися на кілька рядків тексту.
    multiline: bool,
}

const C_BLOCK: Option<(&str, &str)> = Some(("/*", "*/"));

fn lang(name: &str) -> Option<Lang> {
    let base = Lang { line: "//", block: C_BLOCK, quotes: "\"'", ..Default::default() };
    Some(match name {
        "rust" | "rs" => Lang { keywords: "as async await break const continue crate dyn else enum extern false fn for if impl in let loop match mod move mut pub ref return self Self static struct super trait true type unsafe use where while", ..base },
        "c" | "h" | "cpp" | "c++" | "cc" | "cxx" | "hpp" | "arduino" | "ino" => Lang { keywords: "auto bool break case catch char class const constexpr continue default delete do double else enum explicit extern false final float for friend if inline int long namespace new noexcept nullptr operator override private protected public return short signed sizeof static struct switch template this throw true try typedef typename union unsigned using virtual void volatile while", ..base },
        "java" | "cs" | "csharp" | "c#" => Lang { keywords: "abstract as async await base bool boolean break byte case catch char class const continue decimal default do double else enum extends false final finally float for foreach get if implements import in instanceof int interface internal is long namespace new null out override package private protected public readonly record ref return sealed set short static string super switch synchronized this throw throws true try using var virtual void volatile while yield", ..base },
        "kotlin" | "kt" | "kts" | "swift" | "scala" | "dart" | "groovy" | "gradle" => Lang { keywords: "abstract as async await break by case catch class companion const constructor continue data def default defer do else enum extends extension false final finally for fun func get guard if implements import in init inline interface internal is late lateinit lazy let match mixin nil null object open operator override package private protected protocol public required return sealed self set static struct super suspend switch this throw throws trait true try typealias val var void when where while with yield", ..base },
        "javascript" | "js" | "jsx" | "mjs" | "typescript" | "ts" | "tsx" | "php" => Lang { keywords: "abstract any as async await boolean break case catch class const continue debugger declare default delete do echo else enum export extends false finally fn for foreach from function get if implements import in instanceof interface keyof let namespace new null number of private protected public readonly return set static string super switch this throw true try type typeof undefined use var void while yield", quotes: "\"'`", ..base },
        "go" | "golang" => Lang { keywords: "break case chan const continue default defer else error fallthrough false for func go goto if import interface iota map nil package range return select string struct switch true type var int bool byte rune float64", quotes: "\"'`", ..base },
        "python" | "py" | "python3" => Lang { keywords: "and as assert async await break case class continue def del elif else except False finally for from global if import in is lambda match None nonlocal not or pass raise return self True try while with yield", line: "#", quotes: "\"'", ..Default::default() },
        "bash" | "sh" | "shell" | "zsh" | "console" | "dockerfile" | "docker" | "makefile" | "make" => Lang { keywords: "case cd do done echo elif else esac exit export fi for function if in local read return set shift source sudo then unset until while ADD ARG CMD COPY ENTRYPOINT ENV EXPOSE FROM RUN USER VOLUME WORKDIR", line: "#", quotes: "\"'", multiline: true, ..Default::default() },
        "ruby" | "rb" | "perl" | "r" => Lang { keywords: "alias and begin break case class def do else elsif end ensure false for function if in library module my next nil not or raise redo rescue return self sub super then true undef unless until when while yield FALSE NULL TRUE", line: "#", quotes: "\"'", ..Default::default() },
        "yaml" | "yml" | "toml" | "ini" | "conf" | "properties" => Lang { keywords: "true false null yes no on off", line: "#", quotes: "\"'", ..Default::default() },
        "json" | "jsonc" | "json5" => Lang { keywords: "true false null", ..base },
        "sql" | "sqlite" | "postgresql" | "mysql" => Lang { keywords: "add all alter and as asc between by case check column constraint create cross default delete desc distinct drop else end exists foreign from full group having if in index inner insert into is join key left like limit not null offset on or order outer primary references returning right select set table then union unique update values view when where with int integer text varchar boolean", line: "--", block: C_BLOCK, quotes: "\"'", multiline: true },
        "lua" => Lang { keywords: "and break do else elseif end false for function goto if in local nil not or repeat return then true until while", line: "--", quotes: "\"'", ..Default::default() },
        "css" | "scss" | "less" => Lang { block: C_BLOCK, quotes: "\"'", ..Default::default() },
        "html" | "xml" | "svg" | "vue" => Lang { block: Some(("<!--", "-->")), quotes: "\"", multiline: true, ..Default::default() },
        _ => return None,
    })
}

/// Лексеми за порядком; разом вони складають увесь `code`. Незнайома мова лишається без кольорів.
pub fn highlight<'a>(code: &'a str, name: &str) -> Vec<(Kind, &'a str)> {
    // «python:main.py», «rust,ignore»
    let name = name.split([' ', ',', ':', '{']).next().unwrap_or_default().to_lowercase();
    let Some(lang) = lang(&name) else { return vec![(Kind::Plain, code)] };
    let (markup, json, sql) = (matches!(name.as_str(), "html" | "xml" | "svg" | "vue"), name.starts_with("json"), lang.line == "--" && lang.block.is_some());
    let keywords: std::collections::HashSet<&str> = lang.keywords.split(' ').collect();
    let bytes = code.as_bytes();
    // Літери поза ASCII теж частина слова, тож межі лексем завжди припадають на межі символів.
    let word = |b: u8| b.is_ascii_alphanumeric() || b == b'_' || b >= 0x80;
    let find = |from: usize, what: &str| code[from..].find(what).map(|n| from + n);
    let mut out: Vec<(Kind, &str)> = Vec::new();
    let (mut at, mut plain) = (0, 0);
    while at < bytes.len() {
        let (rest, b) = (&code[at..], bytes[at]);
        let (kind, end) = if !lang.line.is_empty() && rest.starts_with(lang.line) && (b != b'#' || at == 0 || bytes[at - 1].is_ascii_whitespace()) {
            (Kind::Comment, find(at, "\n").unwrap_or(code.len()))
        } else if let Some((open, close)) = lang.block.filter(|(open, _)| rest.starts_with(open)) {
            (Kind::Comment, find(at + open.len(), close).map_or(code.len(), |n| n + close.len()))
        } else if let Some(triple) = ["\"\"\"", "'''"].into_iter().find(|q| lang.quotes.contains(&q[..1]) && rest.starts_with(q)) {
            (Kind::Str, find(at + 3, triple).map_or(code.len(), |n| n + 3))
        } else if lang.quotes.as_bytes().contains(&b) {
            let end = quoted(bytes, at, lang.multiline || b == b'`');
            // У Rust одинарна лапка ще й починає час життя: `&'a str`.
            if b == b'\'' && matches!(name.as_str(), "rust" | "rs") && !(rest[1..].starts_with('\\') || rest.chars().nth(2) == Some('\'')) {
                (Kind::Plain, at + 1)
            } else if json && code[end..].trim_start().starts_with(':') {
                (Kind::Name, end)
            } else {
                (Kind::Str, end)
            }
        } else if b.is_ascii_digit() {
            let mut end = at + 1;
            while end < bytes.len() && (word(bytes[end]) || bytes[end] == b'.' && bytes.get(end + 1).is_some_and(u8::is_ascii_digit)) {
                end += 1;
            }
            (Kind::Number, end)
        } else if word(b) {
            let end = at + bytes[at..].iter().position(|&b| !word(b)).unwrap_or(bytes.len() - at);
            let text = &code[at..end];
            let tag = markup && (code[..at].ends_with('<') || code[..at].ends_with("</"));
            let known = keywords.contains(text) || sql && keywords.contains(text.to_lowercase().as_str());
            (if tag || known { Kind::Keyword } else if bytes.get(end) == Some(&b'(') { Kind::Name } else { Kind::Plain }, end)
        } else {
            (Kind::Plain, at + 1)
        };
        if kind != Kind::Plain {
            if plain < at {
                out.push((Kind::Plain, &code[plain..at]));
            }
            out.push((kind, &code[at..end]));
            plain = end;
        }
        at = end;
    }
    if plain < code.len() {
        out.push((Kind::Plain, &code[plain..]));
    }
    out
}

/// Кінець рядка в лапках, що починається з `at`; незакритий закінчується разом із рядком тексту.
fn quoted(bytes: &[u8], at: usize, multiline: bool) -> usize {
    let mut end = at + 1;
    while end < bytes.len() {
        match bytes[end] {
            b'\\' => end += 1,
            b if b == bytes[at] => return end + 1,
            b'\n' if !multiline => return end,
            _ => {}
        }
        end += 1;
    }
    bytes.len()
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Лексеми, крім звичайного тексту.
    fn tokens<'a>(code: &'a str, lang: &str) -> Vec<(Kind, &'a str)> {
        let all = highlight(code, lang);
        assert_eq!(all.iter().map(|t| t.1).collect::<String>(), code, "текст не змінюється");
        all.into_iter().filter(|t| t.0 != Kind::Plain).collect()
    }

    #[test]
    fn colors_common_languages() {
        use Kind::*;
        assert_eq!(
            tokens("def привіт(x):\n    return f\"Це {x}\"  # коментар\nn = 1.5", "Python"),
            [(Keyword, "def"), (Name, "привіт"), (Keyword, "return"), (Str, "\"Це {x}\""), (Comment, "# коментар"), (Number, "1.5")]
        );
        assert_eq!(
            tokens("fn f<'a>(s: &'a str) { g('\\n', 'ї', 0..5) } /* а\nб */", "rust,ignore"),
            [(Keyword, "fn"), (Name, "g"), (Str, "'\\n'"), (Str, "'ї'"), (Number, "0"), (Number, "5"), (Comment, "/* а\nб */")]
        );
        assert_eq!(tokens("{\"a\": \"b\", \"c\" : true}", "json"), [(Name, "\"a\""), (Str, "\"b\""), (Name, "\"c\""), (Keyword, "true")]);
        assert_eq!(tokens("SELECT 1 -- один", "sql"), [(Keyword, "SELECT"), (Number, "1"), (Comment, "-- один")]);
        assert_eq!(tokens("echo $# # усе", "bash"), [(Keyword, "echo"), (Comment, "# усе")]);
        assert_eq!(tokens("<p class=\"a\">if</p>", "html"), [(Keyword, "p"), (Str, "\"a\""), (Keyword, "p")]);
    }

    #[test]
    fn unfinished_code_and_unknown_language_are_safe() {
        assert_eq!(tokens("x = \"незакрито\ny = 'б\\", "py"), [(Kind::Str, "\"незакрито"), (Kind::Str, "'б\\")]);
        assert_eq!(tokens("'''док\nдалі", "py"), [(Kind::Str, "'''док\nдалі")]);
        assert_eq!(tokens("/* ще", "c"), [(Kind::Comment, "/* ще")]);
        assert_eq!(tokens("s = \"\\ї", "js"), [(Kind::Str, "\"\\ї")]);
        assert!(tokens("if це не код: комп'ютер", "").is_empty());
    }
}
