package ua.kerno.app

import org.json.JSONArray
import org.json.JSONObject
import java.util.Locale

/** Репліка чату. Поля агента повторюють відповідь сервера (`AgentReply`). */
class Message(val mine: Boolean, var text: String = "") {
    var agent = false
    /** Запит виконується: у файлі це означає, що до нього треба приєднатися знову. */
    var live = false
    /** Відстеження припинено, але сервер може працювати далі. */
    var detached = false
    var error: String? = null
    var requestId: String? = null
    var runId: String? = null
    var turnId: String? = null
    var status = ""
    var steps = JSONArray()
    var pending: JSONObject? = null
    var resumable = false
    /** Файли, які агент змінив і які можна повернути. */
    var changed = JSONArray()
    var undone = false
    var rating = 0
    var model: String? = null
    var web: JSONArray? = null
    /** Попередження сервера: відповідь обірвано або запит не вмістився в контекст. */
    var warning: String? = null
    /** Підсумок перевірки коду у відповіді. */
    var note: String? = null
    var tokens = 0
    var millis = 0L
    /** Токенів за секунду; 0 — модель ще не писала або сервер старіший і не повідомляє. */
    var speed = 0.0
    /** Фото, про які це повідомлення: їхні імена на сервері. */
    var photos = listOf<String>()
    /** Повідомлення, які замінює цей запит, доки сервер не підтвердив, що забув їх. */
    var replaces = listOf<String>()

    /** Що відбувається просто зараз; не зберігається. */
    var stage = ""

    /** Подія `text`, `stage` або `thought`. Швидкість є лише в тих, що надходять, поки модель пише. */
    fun live(event: JSONObject) {
        if (event.optString("kind") == "text") {
            // Модель уже відповідає, отже, сервер забув замінене.
            replaces = emptyList()
            text = event.optString("text")
            if (!agent) stage = ""
        } else stage = event.optString("text")
        tokens = event.optInt("tokens")
        speed = event.optDouble("tokens_per_second", 0.0)
        millis = 0
    }

    /** «3,0 ток/с · 80 токенів · 27 с»; час містить і читання запиту. */
    fun speedLine(): String = listOfNotNull(
        speed.takeIf { it > 0 }?.let { String.format(UK, if (it < 100) "%.1f ток/с" else "%.0f ток/с", it) },
        tokens.takeIf { it > 0 }?.let { "$it ${plural(it, "токен", "токени", "токенів")}" },
        millis.takeIf { it > 0 }?.let(::duration),
    ).joinToString(" · ")

    fun step(step: JSONObject) {
        replaces = emptyList()
        for (i in 0 until steps.length()) {
            if (steps.getJSONObject(i).optInt("n") == step.optInt("n")) {
                steps.put(i, step)
                return
            }
        }
        steps.put(step)
    }

    /** Відповідь `/api/agent*`. */
    fun agentReply(r: JSONObject) {
        text = r.optString("answer")
        status = r.optString("status")
        steps = r.optJSONArray("steps") ?: JSONArray()
        pending = r.optJSONObject("pending")
        resumable = r.optBoolean("resumable")
        runId = r.text("run_id")
        changed = r.optJSONArray("changed_files") ?: JSONArray()
        undone = r.optBoolean("undone")
        common(r)
    }

    /** Правки скасовано: продовжувати це завдання вже не можна. */
    fun undone() {
        undone = true
        changed = JSONArray()
        pending = null
        resumable = false
    }

    /** План великого завдання: пункт і чи його виконано. */
    fun plan(): List<Pair<String, Boolean>> {
        val all = steps.objects()
        val items = all.firstOrNull { it.optString("tool") == "plan" }?.optJSONObject("args")?.optJSONArray("steps") ?: return emptyList()
        if (items.length() < 2) return emptyList()
        val done = if (status == "Answered" && !live) items.length() else all.count { it.optString("tool") == "plan_step" }
        return (0 until items.length()).map { items.optString(it) to (it < done) }
    }

    /** Відповідь `/api/chat`. */
    fun chatReply(r: JSONObject) {
        text = r.optString("reply")
        warning = lines(r.optJSONArray("warnings"))
        note = lines(r.optJSONArray("notes"))
        common(r)
    }

    private fun lines(list: JSONArray?): String? =
        (0 until (list?.length() ?: 0)).joinToString("\n") { list!!.getString(it) }.ifEmpty { null }

    private fun common(r: JSONObject) {
        replaces = emptyList()
        turnId = r.text("turn_id")
        model = r.text("model")
        web = r.optJSONObject("web")?.optJSONArray("hits")
        val stats = r.optJSONObject("stats") ?: r
        tokens = stats.optInt("generated_tokens")
        millis = stats.optLong("millis")
        speed = stats.optDouble("tokens_per_second", 0.0)
    }

    fun toJson(): JSONObject = JSONObject()
        .put("mine", mine).put("text", text).put("agent", agent).put("live", live).put("detached", detached).put("warning", warning).put("note", note)
        .put("error", error).put("request_id", requestId).put("run_id", runId).put("turn_id", turnId)
        .put("status", status).put("steps", steps).put("pending", pending).put("resumable", resumable)
        .put("rating", rating).put("model", model).put("web", web).put("tokens", tokens).put("millis", millis).put("speed", speed)
        .put("changed", changed).put("undone", undone).put("replaces", JSONArray(replaces))
        .put("photos", JSONArray(photos))

    companion object {
        private fun strings(list: JSONArray?) = list?.let { a -> List(a.length()) { a.getString(it) } }.orEmpty()

        fun fromJson(j: JSONObject) = Message(j.optBoolean("mine"), j.optString("text")).apply {
            agent = j.optBoolean("agent")
            live = j.optBoolean("live")
            detached = j.optBoolean("detached")
            error = j.text("error")
            warning = j.text("warning")
            note = j.text("note")
            requestId = j.text("request_id")
            runId = j.text("run_id")
            turnId = j.text("turn_id")
            status = j.optString("status")
            steps = j.optJSONArray("steps") ?: JSONArray()
            pending = j.optJSONObject("pending")
            resumable = j.optBoolean("resumable")
            rating = j.optInt("rating")
            model = j.text("model")
            web = j.optJSONArray("web")
            tokens = j.optInt("tokens")
            millis = j.optLong("millis")
            speed = j.optDouble("speed", 0.0)
            changed = j.optJSONArray("changed") ?: JSONArray()
            undone = j.optBoolean("undone")
            replaces = strings(j.optJSONArray("replaces"))
            photos = strings(j.optJSONArray("photos"))
        }
    }
}

/** Чат належить одному серверу (за іменем комп'ютера, бо IP у точці доступу змінюється). */
class Chat(val id: String, val server: String) {
    var title = NEW
    var web = false
    var model = "auto"
    /** Проєкт: назва або, для старих чатів, шлях на комп'ютері. */
    var workspace = ""
    val project get() = workspace.trimEnd('/').substringAfterLast('/')
    var draft = ""
    var updated = System.currentTimeMillis()
    val messages = mutableListOf<Message>()

    val busy get() = messages.lastOrNull()?.live == true

    /** Прибирає репліки від `from` до кінця й повертає тексти, які має забути сервер, найдавніший першим. */
    fun cut(from: Int): List<String> {
        val removed = messages.subList(from, messages.size)
        val texts = mutableListOf<String>()
        for (message in removed) {
            if (message.mine) {
                texts += message.text
                continue
            }
            // Помилкового запиту в історії сервера немає, а попередню заміну він міг ще й не отримати.
            val asked = texts.removeLastOrNull().takeIf { message.error == null || message.detached }
            texts += message.replaces
            asked?.let { texts += it }
        }
        removed.clear()
        return texts
    }

    fun titleFrom(text: String) {
        if (title != NEW) return
        val line = text.lineSequence().first().trim()
        title = if (line.length > 40) line.take(40).trimEnd() + "…" else line
    }

    fun toJson(): JSONObject = JSONObject()
        .put("id", id).put("server", server).put("title", title).put("web", web)
        .put("model", model).put("workspace", workspace).put("draft", draft)
        .put("updated", updated)
        .put("messages", JSONArray().also { a -> messages.forEach { a.put(it.toJson()) } })

    companion object {
        const val NEW = "Новий чат"

        fun fromJson(j: JSONObject) = Chat(j.getString("id"), j.optString("server")).apply {
            title = j.optString("title", NEW)
            web = j.optBoolean("web")
            model = j.optString("model", "auto")
            workspace = j.optString("workspace")
            draft = j.optString("draft")
            updated = j.optLong("updated")
            j.optJSONArray("messages")?.objects()?.forEach { messages += Message.fromJson(it) }
        }
    }
}

private val UK: Locale = Locale.forLanguageTag("uk")

fun plural(n: Int, one: String, few: String, many: String) = when {
    n % 100 in 11..14 -> many
    n % 10 == 1 -> one
    n % 10 in 2..4 -> few
    else -> many
}

private fun duration(millis: Long): String {
    val seconds = (millis + 500) / 1000
    return when {
        seconds < 10 -> String.format(UK, "%.1f с", millis / 1000.0)
        seconds < 60 -> "$seconds с"
        else -> "${seconds / 60} хв ${seconds % 60} с"
    }
}

fun JSONArray.objects(): List<JSONObject> = (0 until length()).mapNotNull { optJSONObject(it) }

/** Рядок або null: `optString` перетворює JSON null на текст "null". */
fun JSONObject.text(key: String): String? = if (isNull(key)) null else optString(key).ifEmpty { null }
