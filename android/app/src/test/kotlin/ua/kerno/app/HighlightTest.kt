package ua.kerno.app

import org.junit.Assert.assertEquals
import org.junit.Test
import ua.kerno.app.Kind.*

/** Ті самі приклади, що й у тестах `highlight.rs`. */
class HighlightTest {
    private fun tokens(code: String, lang: String) = highlight(code, lang).map { it.kind to code.substring(it.start, it.end) }

    @Test
    fun colorsCommonLanguages() {
        assertEquals(
            listOf(KEYWORD to "def", NAME to "привіт", KEYWORD to "return", STR to "\"Це {x}\"", COMMENT to "# коментар", NUMBER to "1.5"),
            tokens("def привіт(x):\n    return f\"Це {x}\"  # коментар\nn = 1.5", "Python"),
        )
        assertEquals(
            listOf(KEYWORD to "fn", NAME to "g", STR to "'\\n'", STR to "'ї'", NUMBER to "0", NUMBER to "5", COMMENT to "/* а\nб */"),
            tokens("fn f<'a>(s: &'a str) { g('\\n', 'ї', 0..5) } /* а\nб */", "rust,ignore"),
        )
        assertEquals(listOf(NAME to "\"a\"", STR to "\"b\"", NAME to "\"c\"", KEYWORD to "true"), tokens("{\"a\": \"b\", \"c\" : true}", "json"))
        assertEquals(listOf(KEYWORD to "SELECT", NUMBER to "1", COMMENT to "-- один"), tokens("SELECT 1 -- один", "sql"))
        assertEquals(listOf(KEYWORD to "echo", COMMENT to "# усе"), tokens("echo $# # усе", "bash"))
        assertEquals(listOf(KEYWORD to "p", STR to "\"a\"", KEYWORD to "p"), tokens("<p class=\"a\">if</p>", "html"))
    }

    @Test
    fun unfinishedCodeAndUnknownLanguageAreSafe() {
        assertEquals(listOf(STR to "\"незакрито", STR to "'б\\"), tokens("x = \"незакрито\ny = 'б\\", "py"))
        assertEquals(listOf(STR to "'''док\nдалі"), tokens("'''док\nдалі", "py"))
        assertEquals(listOf(COMMENT to "/* ще"), tokens("/* ще", "c"))
        assertEquals(listOf(STR to "\"\\ї"), tokens("s = \"\\ї", "js"))
        assertEquals(emptyList<Any>(), tokens("if це не код: комп'ютер", ""))
    }
}
