package ua.kerno.app

enum class Kind { KEYWORD, STR, COMMENT, NUMBER, /** Ім'я функції, яку викликають або оголошують; у JSON — ключ. */ NAME }

data class Token(val kind: Kind, val start: Int, val end: Int)

private class Lang(
    keywords: String,
    /** Початок коментаря до кінця рядка. */
    val line: String = "//",
    val block: Pair<String, String>? = "/*" to "*/",
    val quotes: String = "\"'",
    /** Рядки в лапках можуть тягнутися на кілька рядків тексту. */
    val multiline: Boolean = false,
) {
    val keywords = keywords.split(' ').toSet()
}

private fun lang(name: String): Lang? = when (name) {
    "rust", "rs" -> Lang("as async await break const continue crate dyn else enum extern false fn for if impl in let loop match mod move mut pub ref return self Self static struct super trait true type unsafe use where while")
    "c", "h", "cpp", "c++", "cc", "cxx", "hpp", "arduino", "ino" -> Lang("auto bool break case catch char class const constexpr continue default delete do double else enum explicit extern false final float for friend if inline int long namespace new noexcept nullptr operator override private protected public return short signed sizeof static struct switch template this throw true try typedef typename union unsigned using virtual void volatile while")
    "java", "cs", "csharp", "c#" -> Lang("abstract as async await base bool boolean break byte case catch char class const continue decimal default do double else enum extends false final finally float for foreach get if implements import in instanceof int interface internal is long namespace new null out override package private protected public readonly record ref return sealed set short static string super switch synchronized this throw throws true try using var virtual void volatile while yield")
    "kotlin", "kt", "kts", "swift", "scala", "dart", "groovy", "gradle" -> Lang("abstract as async await break by case catch class companion const constructor continue data def default defer do else enum extends extension false final finally for fun func get guard if implements import in init inline interface internal is late lateinit lazy let match mixin nil null object open operator override package private protected protocol public required return sealed self set static struct super suspend switch this throw throws trait true try typealias val var void when where while with yield")
    "javascript", "js", "jsx", "mjs", "typescript", "ts", "tsx", "php" -> Lang("abstract any as async await boolean break case catch class const continue debugger declare default delete do echo else enum export extends false finally fn for foreach from function get if implements import in instanceof interface keyof let namespace new null number of private protected public readonly return set static string super switch this throw true try type typeof undefined use var void while yield", quotes = "\"'`")
    "go", "golang" -> Lang("break case chan const continue default defer else error fallthrough false for func go goto if import interface iota map nil package range return select string struct switch true type var int bool byte rune float64", quotes = "\"'`")
    "python", "py", "python3" -> Lang("and as assert async await break case class continue def del elif else except False finally for from global if import in is lambda match None nonlocal not or pass raise return self True try while with yield", line = "#", block = null)
    "bash", "sh", "shell", "zsh", "console", "dockerfile", "docker", "makefile", "make" -> Lang("case cd do done echo elif else esac exit export fi for function if in local read return set shift source sudo then unset until while ADD ARG CMD COPY ENTRYPOINT ENV EXPOSE FROM RUN USER VOLUME WORKDIR", line = "#", block = null, multiline = true)
    "ruby", "rb", "perl", "r" -> Lang("alias and begin break case class def do else elsif end ensure false for function if in library module my next nil not or raise redo rescue return self sub super then true undef unless until when while yield FALSE NULL TRUE", line = "#", block = null)
    "yaml", "yml", "toml", "ini", "conf", "properties" -> Lang("true false null yes no on off", line = "#", block = null)
    "json", "jsonc", "json5" -> Lang("true false null")
    "sql", "sqlite", "postgresql", "mysql" -> Lang("add all alter and as asc between by case check column constraint create cross default delete desc distinct drop else end exists foreign from full group having if in index inner insert into is join key left like limit not null offset on or order outer primary references returning right select set table then union unique update values view when where with int integer text varchar boolean", line = "--", multiline = true)
    "lua" -> Lang("and break do else elseif end false for function goto if in local nil not or repeat return then true until while", line = "--", block = null)
    "css", "scss", "less" -> Lang("", line = "")
    "html", "xml", "svg", "vue" -> Lang("", line = "", block = "<!--" to "-->", quotes = "\"", multiline = true)
    else -> null
}

/**
 * Підсвітка коду: місця ключових слів, рядків, коментарів, чисел і викликів. Це не розбір мови, а лише поділ
 * на лексеми, тож він працює і з недописаним кодом. Незнайома мова лишається без кольорів.
 * Те саме для програми на ПК робить `highlight.rs`: змінюючи одне, оновіть і друге.
 */
fun highlight(code: String, info: String): List<Token> {
    // «python:main.py», «rust,ignore»
    val name = info.split(' ', ',', ':', '{').first().lowercase()
    val lang = lang(name) ?: return emptyList()
    val markup = name in listOf("html", "xml", "svg", "vue")
    val json = name.startsWith("json")
    val sql = lang.line == "--" && lang.block != null
    fun word(c: Char) = c in 'a'..'z' || c in 'A'..'Z' || c in '0'..'9' || c == '_' || c.code >= 0x80
    fun after(from: Int, what: String) = code.indexOf(what, from).let { if (it < 0) code.length else it + what.length }
    val out = mutableListOf<Token>()
    var at = 0
    while (at < code.length) {
        val c = code[at]
        val block = lang.block?.takeIf { code.startsWith(it.first, at) }
        val triple = listOf("\"\"\"", "'''").firstOrNull { it[0] in lang.quotes && code.startsWith(it, at) }
        var kind: Kind? = null
        var end = at + 1
        if (lang.line.isNotEmpty() && code.startsWith(lang.line, at) && (c != '#' || at == 0 || code[at - 1].isWhitespace())) {
            kind = Kind.COMMENT
            end = code.indexOf('\n', at).let { if (it < 0) code.length else it }
        } else if (block != null) {
            kind = Kind.COMMENT
            end = after(at + block.first.length, block.second)
        } else if (triple != null) {
            kind = Kind.STR
            end = after(at + 3, triple)
        } else if (c in lang.quotes) {
            // У Rust одинарна лапка ще й починає час життя: `&'a str`.
            val lifetime = c == '\'' && name in listOf("rust", "rs") && code.getOrNull(at + 1) != '\\' && code.getOrNull(at + 2) != '\''
            if (!lifetime) {
                end = quoted(code, at, lang.multiline || c == '`')
                kind = if (json && code.substring(end).trimStart().startsWith(':')) Kind.NAME else Kind.STR
            }
        } else if (c in '0'..'9') {
            kind = Kind.NUMBER
            while (end < code.length && (word(code[end]) || code[end] == '.' && code.getOrNull(end + 1) in '0'..'9')) end++
        } else if (word(c)) {
            while (end < code.length && word(code[end])) end++
            val text = code.substring(at, end)
            val tag = markup && (code.startsWith("<", at - 1) || code.startsWith("</", at - 2))
            if (tag || text in lang.keywords || sql && text.lowercase() in lang.keywords) kind = Kind.KEYWORD
            else if (code.getOrNull(end) == '(') kind = Kind.NAME
        }
        if (kind != null) out += Token(kind, at, end)
        at = end
    }
    return out
}

/** Кінець рядка в лапках, що починається з `at`; незакритий закінчується разом із рядком тексту. */
private fun quoted(code: String, at: Int, multiline: Boolean): Int {
    var end = at + 1
    while (end < code.length) {
        when {
            code[end] == '\\' -> end++
            code[end] == code[at] -> return end + 1
            code[end] == '\n' && !multiline -> return end
        }
        end++
    }
    return code.length
}
