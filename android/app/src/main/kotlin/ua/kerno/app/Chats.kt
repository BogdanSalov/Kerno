package ua.kerno.app

import org.json.JSONArray
import org.json.JSONObject

/** Репліка чату. Поля агента повторюють відповідь сервера (`AgentReply`). */
class Message(val mine: Boolean, var text: String = "") {
    var agent = false
    /** Запит виконується: у файлі це означає, що до завдання треба приєднатися знову. */
    var live = false
    /** Відстеження припинено, але завдання може тривати на сервері. */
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
    var tokens = 0
    var millis = 0L

    /** Що відбувається просто зараз; не зберігається. */
    var stage = ""

    fun step(step: JSONObject) {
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
        val list = r.optJSONArray("warnings")
        warning = (0 until (list?.length() ?: 0)).joinToString("\n") { list!!.getString(it) }.ifEmpty { null }
        common(r)
    }

    private fun common(r: JSONObject) {
        turnId = r.text("turn_id")
        model = r.text("model")
        web = r.optJSONObject("web")?.optJSONArray("hits")
        val stats = r.optJSONObject("stats") ?: r
        tokens = stats.optInt("generated_tokens")
        millis = stats.optLong("millis")
    }

    fun toJson(): JSONObject = JSONObject()
        .put("mine", mine).put("text", text).put("agent", agent).put("live", live).put("detached", detached).put("warning", warning)
        .put("error", error).put("request_id", requestId).put("run_id", runId).put("turn_id", turnId)
        .put("status", status).put("steps", steps).put("pending", pending).put("resumable", resumable)
        .put("rating", rating).put("model", model).put("web", web).put("tokens", tokens).put("millis", millis)
        .put("changed", changed).put("undone", undone)

    companion object {
        fun fromJson(j: JSONObject) = Message(j.optBoolean("mine"), j.optString("text")).apply {
            agent = j.optBoolean("agent")
            live = j.optBoolean("live")
            detached = j.optBoolean("detached")
            error = j.text("error")
            warning = j.text("warning")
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
            changed = j.optJSONArray("changed") ?: JSONArray()
            undone = j.optBoolean("undone")
        }
    }
}

/** Чат належить одному серверу (за іменем комп'ютера, бо IP у точці доступу змінюється). */
class Chat(val id: String, val server: String) {
    var title = NEW
    var agent = false
    var web = false
    var model = "auto"
    var profile = "general"
    var workspace = ""
    var draft = ""
    var updated = System.currentTimeMillis()
    val messages = mutableListOf<Message>()

    val busy get() = messages.lastOrNull()?.live == true

    fun titleFrom(text: String) {
        if (title != NEW) return
        val line = text.lineSequence().first().trim()
        title = if (line.length > 40) line.take(40).trimEnd() + "…" else line
    }

    fun toJson(): JSONObject = JSONObject()
        .put("id", id).put("server", server).put("title", title).put("agent", agent).put("web", web)
        .put("model", model).put("profile", profile).put("workspace", workspace).put("draft", draft)
        .put("updated", updated)
        .put("messages", JSONArray().also { a -> messages.forEach { a.put(it.toJson()) } })

    companion object {
        const val NEW = "Новий чат"

        fun fromJson(j: JSONObject) = Chat(j.getString("id"), j.optString("server")).apply {
            title = j.optString("title", NEW)
            agent = j.optBoolean("agent")
            web = j.optBoolean("web")
            model = j.optString("model", "auto")
            profile = j.optString("profile", "general")
            workspace = j.optString("workspace")
            draft = j.optString("draft")
            updated = j.optLong("updated")
            j.optJSONArray("messages")?.objects()?.forEach { messages += Message.fromJson(it) }
        }
    }
}

fun JSONArray.objects(): List<JSONObject> = (0 until length()).mapNotNull { optJSONObject(it) }

/** Рядок або null: `optString` перетворює JSON null на текст "null". */
fun JSONObject.text(key: String): String? = if (isNull(key)) null else optString(key).ifEmpty { null }
