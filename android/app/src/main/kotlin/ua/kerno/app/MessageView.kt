package ua.kerno.app

import android.content.Intent
import android.graphics.Typeface
import android.net.Uri
import android.text.SpannableStringBuilder
import android.text.Spanned
import android.text.style.ForegroundColorSpan
import android.text.style.StyleSpan
import android.text.style.TypefaceSpan
import android.view.Gravity
import android.view.View
import android.widget.HorizontalScrollView
import android.widget.LinearLayout
import org.json.JSONObject

/** Шматок відповіді: звичайний текст або блок коду між ``` (`lang` — мова з першого рядка). */
data class Block(val text: String, val code: Boolean, val lang: String = "")

fun blocks(text: String): List<Block> {
    val out = mutableListOf<Block>()
    val lines = mutableListOf<String>()
    var code = false
    var lang = ""
    fun flush() {
        val body = lines.joinToString("\n").let { if (code) it.trimEnd() else it.trim() }
        if (body.isNotEmpty()) out += Block(body, code, if (code) lang else "")
        lines.clear()
    }
    for (line in text.lines()) {
        if (line.trimStart().startsWith("```")) {
            flush()
            code = !code
            lang = line.trim().trim('`').trim()
        } else lines += line
    }
    flush()
    return out
}

class MessageView(
    private val activity: MainActivity, private val chat: Chat, val message: Message, private val last: Boolean, private val edit: (Message) -> Unit,
) {
    private val hub = activity.hub
    private val stage = activity.label("", 14, R.color.muted)
    private val answer = activity.label("", 16)
    private val speed = activity.label("", 12, R.color.muted)
    private val steps = activity.column()
    private var stepsShown = -1
    private var stepsOpen = message.live || message.pending != null

    val view: View = if (message.mine) question() else reply()

    private fun question() = activity.row {
        gravity = Gravity.END or Gravity.TOP
        put(context.iconButton(R.drawable.ic_edit, "Виправити повідомлення", R.color.muted) { edit(message) }.apply {
            // Поки Kerno відповідає, місце лишається, щоб текст не стрибав.
            visibility = if (chat.busy) View.INVISIBLE else View.VISIBLE
        }, context.dp(48), context.dp(48))
        put(context.label((message.photos.map { "📷 $it" } + message.text).joinToString("\n"), 16).apply {
            setPadding(context.dp(14), context.dp(10), context.dp(14), context.dp(10))
            background = context.shape(R.color.user_bubble, 16)
            setTextIsSelectable(true)
        }, WRAP)
    }

    private fun reply(): LinearLayout = activity.column {
        setPadding(context.dp(14), context.dp(12), context.dp(14), context.dp(12))
        background = context.shape(R.color.surface, 16, R.color.line)
        if (message.live) {
            put(stage)
            put(answer, top = 4)
            put(speed, top = 4)
            put(steps)
            progress()
            return@column
        }
        val status = STATUS[message.status]
        blocks(message.text).forEachIndexed { i, block -> put(if (block.code) code(colored(block)) else prose(block.text), top = if (i == 0) 0 else 8) }
        if (message.text.isEmpty() && message.error == null && status == null && message.pending == null) {
            put(context.label("(порожня відповідь)", 16, R.color.muted))
        }
        message.error?.let { put(context.label(it, 15, R.color.error), top = if (message.text.isEmpty()) 0 else 8) }
        message.note?.let { put(context.label("✓ $it", 14, R.color.muted), top = 6) }
        message.warning?.let { put(context.label("⚠ $it", 14, R.color.warn), top = 6) }
        status?.let { put(context.label("Зупинка: $it", 14, R.color.warn), top = 6) }
        if (message.undone) put(context.label("Зміни скасовано: файли такі, як були до завдання", 14, R.color.muted), top = 6)
        if (last) message.pending?.let { put(confirmation(it), top = 10) }
        if (message.agent && message.steps.length() > 0) {
            put(steps, top = 6)
            renderSteps()
        }
        message.web?.objects()?.takeIf { it.isNotEmpty() }?.let { put(sources(it), top = 8) }
        if (last) actions()?.let { put(it, top = 10) }
        if (message.changed.length() > 0 && message.pending == null) put(context.button("Скасувати зміни", click = { askUndo() }), top = 10)
        if (message.turnId != null) put(footer(), top = 4)
    }

    fun progress() {
        stage.text = message.stage
        answer.text = message.text
        answer.visibility = if (message.text.isEmpty() || message.agent) View.GONE else View.VISIBLE
        stage.visibility = if (message.agent || message.stage.isNotEmpty()) View.VISIBLE else View.GONE
        speed.text = message.speedLine()
        speed.visibility = if (message.speed > 0) View.VISIBLE else View.GONE
        if (message.agent) renderSteps()
    }

    private fun prose(text: String) = activity.label(inline(text), 16).apply { setTextIsSelectable(true) }

    /** **жирний**, `код` і заголовки #; решта Markdown лишається текстом. */
    private fun inline(text: String): CharSequence {
        val out = SpannableStringBuilder()
        text.lines().forEachIndexed { i, raw ->
            if (i > 0) out.append('\n')
            val heading = Regex("^#{1,4} +").find(raw)
            val line = if (heading != null) raw.drop(heading.value.length) else raw
            val start = out.length
            var from = 0
            for (m in Regex("`([^`]+)`|\\*\\*(.+?)\\*\\*").findAll(line)) {
                out.append(line, from, m.range.first)
                val isCode = m.groupValues[1].isNotEmpty()
                val at = out.length
                out.append(if (isCode) m.groupValues[1] else m.groupValues[2].replace("`", ""))
                out.setSpan(if (isCode) TypefaceSpan("monospace") else StyleSpan(Typeface.BOLD), at, out.length, Spanned.SPAN_EXCLUSIVE_EXCLUSIVE)
                from = m.range.last + 1
            }
            out.append(line, from, line.length)
            if (heading != null) out.setSpan(StyleSpan(Typeface.BOLD), start, out.length, Spanned.SPAN_EXCLUSIVE_EXCLUSIVE)
        }
        return out
    }

    private fun code(text: CharSequence, copy: Boolean = true) = activity.column {
        background = context.shape(R.color.raised, 10)
        put(HorizontalScrollView(context).apply {
            addView(context.label(text, 13, mono = true).apply {
                setPadding(context.dp(12), context.dp(10), context.dp(12), context.dp(10))
                setTextIsSelectable(true)
            })
        })
        if (copy) put(link("Копіювати") { context.copy(text.toString()) })
    }

    private fun link(text: String, click: () -> Unit) = activity.label(text, 14, R.color.accent, bold = true).apply {
        minHeight = context.dp(44)
        gravity = Gravity.CENTER_VERTICAL
        setPadding(context.dp(12), 0, context.dp(12), 0)
        background = context.pressable(android.graphics.drawable.ColorDrawable(0), 8)
        asButton()
        setOnClickListener { click() }
    }

    private fun colored(block: Block): CharSequence {
        if (block.lang == "diff") return diff(block.text)
        val out = SpannableStringBuilder(block.text)
        for (token in highlight(block.text, block.lang)) {
            val color = when (token.kind) {
                Kind.KEYWORD -> R.color.keyword
                Kind.STR -> R.color.ok
                Kind.COMMENT -> R.color.muted
                Kind.NUMBER -> R.color.warn
                Kind.NAME -> R.color.accent
            }
            out.setSpan(ForegroundColorSpan(activity.getColor(color)), token.start, token.end, Spanned.SPAN_EXCLUSIVE_EXCLUSIVE)
        }
        return out
    }

    /** Рядки diff: додане зеленим, видалене червоним. */
    private fun diff(text: String): CharSequence {
        val out = SpannableStringBuilder(text)
        var at = 0
        for (line in text.lines()) {
            val color = when {
                line.startsWith("+") -> R.color.ok
                line.startsWith("-") -> R.color.error
                else -> null
            }
            if (color != null) out.setSpan(ForegroundColorSpan(activity.getColor(color)), at, at + line.length, Spanned.SPAN_EXCLUSIVE_EXCLUSIVE)
            at += line.length + 1
        }
        return out
    }

    private fun confirmation(p: JSONObject) = activity.column {
        setPadding(context.dp(12), context.dp(12), context.dp(12), context.dp(12))
        background = context.shape(R.color.warn_bg, 12, R.color.warn)
        put(context.label("Дозволити цю дію?", 16, bold = true))
        // lines() ділить і за \r\n, тож зсуви в diff рахуються вже за нормалізованим текстом.
        put(code(diff(p.optString("description").replace("\r\n", "\n")), copy = false), top = 8)
        put(context.row {
            put(context.button("Дозволити", primary = true) { hub.confirm(chat, message, true) }, 0, weight = 1f)
            put(context.button("Відхилити") { hub.confirm(chat, message, false) }, 0, weight = 1f, start = 8)
        }, top = 10)
    }

    private fun askUndo() {
        val files = (0 until message.changed.length()).joinToString("\n") { message.changed.optString(it) }
        activity.dialog("Скасувати зміни агента?", activity.label("Файли стануть такими, як були до цього завдання:\n$files", 15, R.color.muted), "Повернути") {
            hub.undo(chat, message, activity::toast)
        }
    }

    private fun actions(): View? = when {
        message.detached -> activity.button("Підключитися знову", primary = true) { hub.reattach(chat, message) }
        message.resumable -> activity.button("Продовжити", primary = true) { hub.resume(chat, message) }
        message.error != null && message.steps.length() == 0 -> activity.button("Повторити") { hub.retry(chat) }
        // Агент міг уже щось змінити, тож заново виконується лише звичайна відповідь.
        !message.agent && message.turnId != null -> link("Відповісти інакше") { hub.again(chat) }.apply { setPadding(0, 0, 0, 0) }
        else -> null
    }

    private fun footer() = activity.row {
        val facts = listOfNotNull(message.model, message.speedLine().ifEmpty { null })
        put(context.label(facts.joinToString("\n"), 12, R.color.muted), 0, weight = 1f)
        for ((emoji, value, name) in listOf(Triple("👍", 1, "Добра відповідь"), Triple("👎", -1, "Погана відповідь"))) {
            put(context.label(emoji, 17).apply {
                gravity = Gravity.CENTER
                contentDescription = name
                isSelected = message.rating == value
                alpha = if (message.rating == value) 1f else 0.45f
                background = context.pressable(context.shape(if (message.rating == value) R.color.raised else R.color.surface, 22), 22)
                asButton()
                setOnClickListener { hub.rate(chat, message, value, context::toast) }
            }, context.dp(44), context.dp(44))
        }
    }

    private fun sources(hits: List<JSONObject>) = activity.column {
        put(context.label("Джерела", 14, R.color.muted, bold = true))
        // Номер джерела — це номер [n] у відповіді.
        for ((i, hit) in hits.withIndex()) {
            val url = hit.optString("url")
            if (!url.startsWith("https://") && !url.startsWith("http://")) continue
            put(link("${i + 1}. " + hit.optString("title").ifEmpty { url }) {
                runCatching { activity.startActivity(Intent(Intent.ACTION_VIEW, Uri.parse(url))) }
                    .onFailure { activity.toast("Немає програми, яка відкриває посилання") }
            }.apply { setPadding(0, 0, 0, 0) })
        }
    }

    // ---------- Кроки агента ----------

    private fun renderSteps() {
        val all = message.steps.objects()
        // Під час роботи екран оновлюється часто, а кроки змінюються рідко.
        val version = all.sumOf { it.optString("observation").length + 1 } * 2 + (if (stepsOpen) 1 else 0)
        if (version == stepsShown) return
        stepsShown = version
        steps.removeAllViews()
        if (all.isEmpty()) return
        val plan = message.plan()
        if (plan.isNotEmpty()) {
            steps.put(activity.label("План: виконано ${plan.count { it.second }} з ${plan.size}", 14, R.color.muted, bold = true), top = 6)
            plan.forEachIndexed { i, (text, done) ->
                steps.put(activity.label("${i + 1}. $text", 14, if (done) R.color.ok else R.color.text), top = 2)
            }
        }
        steps.put(link("${if (stepsOpen) "▾" else "▸"} Кроки агента: ${all.size}") {
            stepsOpen = !stepsOpen
            renderSteps()
        }.apply { setPadding(0, 0, 0, 0) })
        if (stepsOpen) all.forEach { steps.put(step(it), top = 6) }
    }

    private fun step(s: JSONObject) = activity.column {
        val tool = s.text("tool")
        s.text("thought")?.let { put(context.label("${s.optInt("n")}. $it", 14)) }
        val seen = s.text("observation")
        if (tool != null) {
            val args = s.optJSONObject("args")
            val target = listOf("path", "query", "name", "cmd", "command").firstNotNullOfOrNull { args?.optString(it)?.ifEmpty { null } }
            val failed = seen != null && !s.optBoolean("ok")
            val name = when (tool) {
                "plan" -> "план"
                "plan_step" -> "крок плану ${args?.optInt("done")} з ${args?.optInt("of")}"
                "verify" -> "перевірка змін:"
                else -> tool
            }
            put(context.label(name + (target?.let { "  $it" } ?: "") + if (failed) "  (помилка)" else "", 13, if (failed) R.color.error else R.color.muted, mono = true), top = 2)
        }
        val log = s.text("full_log") ?: seen
        if (log != null) {
            val box = context.column()
            lateinit var toggle: View
            toggle = link("Показати результат") {
                val open = box.childCount == 0
                box.removeAllViews()
                if (open) box.put(code(diff(log.replace("\r\n", "\n").take(20_000))))
                (toggle as android.widget.TextView).text = if (open) "Сховати результат" else "Показати результат"
            }.apply { setPadding(0, 0, 0, 0) }
            put(toggle)
            put(box)
        }
    }

    companion object {
        val STATUS = mapOf("StepLimit" to "ліміт кроків", "TimeLimit" to "ліміт часу", "Error" to "помилка", "Stopped" to "за вашим запитом", "ChecksFailed" to "тести не проходять")
    }
}
