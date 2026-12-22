package ua.kerno.app

import android.os.Handler
import android.os.Looper
import android.view.View
import android.widget.LinearLayout
import android.widget.ScrollView
import org.json.JSONArray
import org.json.JSONObject
import java.util.Locale

/** Стан сервера й дії з ним. Налаштування та резервні копії є на сторінці `/admin` у браузері. */
class ServerScreen(activity: MainActivity) : Screen(activity) {
    private val state = activity.label("Підключаюся…", 14, R.color.muted).apply { accessibilityLiveRegion = View.ACCESSIBILITY_LIVE_REGION_POLITE }
    private val content: LinearLayout = activity.column { setPadding(context.dp(16), context.dp(4), context.dp(16), context.dp(24)) }
    private val main = Handler(Looper.getMainLooper())
    private var visible = false
    private var loading = false
    private val tick = object : Runnable {
        override fun run() {
            load()
            main.postDelayed(this, 5_000)
        }
    }

    override val back = { activity.show(ChatsScreen(activity)) }

    override val view: View = activity.column {
        put(context.topBar(context.column {
            put(context.label("Сервер", 20, bold = true))
            put(state)
        }, back))
        put(ScrollView(context).apply { addView(content) }, height = 0, weight = 1f)
    }

    override fun shown() {
        if (visible) return
        visible = true
        tick.run()
    }

    override fun hidden() {
        visible = false
        main.removeCallbacks(tick)
    }

    private fun load() {
        val server = hub.server ?: return
        if (loading) return
        loading = true
        val client = hub.client(server)
        hub.background({ client.get("/api/admin/status") }) { result ->
            loading = false
            if (!visible) return@background
            result.onSuccess(::render).onFailure { e ->
                if (e is ServerError) {
                    main.removeCallbacks(tick)
                    state.text = ""
                    content.removeAllViews()
                    content.put(activity.label(if (e.code == 404) "Оновіть Kerno на комп'ютері, щоб керувати ним із телефона." else e.message.orEmpty(), 16), top = 16)
                } else state.text = "Немає зв'язку. Пробую знову…"
            }
        }
    }

    private fun render(s: JSONObject) {
        val system = s.getJSONObject("system")
        val update = s.getJSONObject("update")
        state.text = if (s.optBoolean("restarting")) "Перезапускається…" else "Працює ${duration(s.optLong("uptime"))}"
        content.removeAllViews()
        s.optJSONArray("warnings")?.strings()?.takeIf { it.isNotEmpty() }?.let { warnings ->
            content.put(activity.column {
                setPadding(context.dp(16), context.dp(12), context.dp(16), context.dp(12))
                background = context.shape(R.color.warn_bg, 14)
                warnings.forEachIndexed { i, text -> put(context.label(text, 15, R.color.warn), top = if (i == 0) 0 else 8) }
            }, top = 8)
        }
        content.put(activity.column {
            setPadding(context.dp(16), context.dp(4), context.dp(16), context.dp(12))
            background = context.shape(R.color.surface, 14, R.color.line)
            for ((name, value) in facts(s, system)) put(context.row {
                put(context.label(name, 15, R.color.muted), 0, weight = 1f)
                put(context.label(value, 15, bold = true).apply { textAlignment = View.TEXT_ALIGNMENT_VIEW_END }, 0, weight = 1.4f, start = 12)
            }, top = 8)
        }, top = 8)

        content.put(activity.heading("Зараз виконується"), top = 20)
        val jobs = s.optJSONArray("jobs")?.objects().orEmpty()
        if (jobs.isEmpty()) content.put(activity.label("Нічого. Kerno чекає на запит.", 15, R.color.muted), top = 4)
        for (job in jobs) content.put(activity.row {
            put(context.column {
                put(context.label(job.optString("task"), 15).apply { maxLines = 2 })
                put(context.label((if (job.optBoolean("chat")) "Відповідь · " else "Агент · ") + duration(job.optLong("seconds")), 13, R.color.muted))
            }, 0, weight = 1f)
            put(context.button("Зупинити") { send("/api/agent/stop", JSONObject().put("user_id", job.optString("user_id")), "Зупиняю…") }, WRAP, start = 8)
        }, top = 8)

        content.put(activity.heading("Дії"), top = 20)
        update.optString("text").takeIf { it.isNotEmpty() }?.let {
            content.put(activity.label(it, 15, if (update.optBoolean("failed")) R.color.error else R.color.muted), top = 4)
        }
        if (!update.optBoolean("running")) {
            content.put(activity.button("Оновити Kerno") {
                confirm("Оновити Kerno?", "Нова версія збереться на сервері, а Kerno тим часом працюватиме. Якщо вона не запуститься, повернеться попередня.", "Оновити") {
                    send("/api/admin/update", JSONObject(), "Оновлення почалося")
                }
            }, top = 8)
            content.put(activity.button("Перезапустити Kerno") {
                confirm("Перезапустити Kerno?", "Модель завантажиться заново, це триває до кількох хвилин.", "Перезапустити") { power("restart", false) }
            }, top = 8)
            content.put(activity.button("Перезавантажити комп'ютер") {
                confirm("Перезавантажити комп'ютер?", "Сервер повернеться за кілька хвилин. Якщо диск зашифровано, комп'ютер чекатиме пароля на місці.", "Перезавантажити") { power("reboot", false) }
            }, top = 8)
        }
        content.put(activity.button("Журнал") { showLog() }, top = 8)
        content.put(activity.label("Графіки, налаштування й резервні копії: відкрийте в браузері ${hub.server?.base}/admin", 14, R.color.muted).apply { setTextIsSelectable(true) }, top = 16)
    }

    private fun confirm(title: String, text: String, ok: String, action: () -> Unit) {
        activity.dialog(title, activity.label(text, 15, R.color.muted), ok, action = action)
    }

    private fun send(path: String, body: JSONObject, done: String) {
        val client = hub.client(hub.server ?: return)
        hub.background({ client.post(path, body) }) { result ->
            activity.toast(result.exceptionOrNull()?.message ?: done)
            load()
        }
    }

    private fun power(action: String, force: Boolean) {
        val client = hub.client(hub.server ?: return)
        hub.background({ client.post("/api/admin/$action", JSONObject().put("force", force)) }) { result ->
            val e = result.exceptionOrNull()
            if (e is ServerError && e.code == 409) {
                if (!activity.isFinishing) confirm("Kerno зайнятий", "${e.message} Якщо продовжити, цю роботу буде перервано.", "Перервати") { power(action, true) }
            } else activity.toast(e?.message ?: "Сервер перезапускається")
            load()
        }
    }

    private fun showLog() {
        val client = hub.client(hub.server ?: return)
        hub.background({ client.get("/api/admin/log").getJSONArray("lines").strings().takeLast(200).joinToString("\n") }) { result ->
            if (activity.isFinishing) return@background
            val text = result.getOrNull() ?: return@background activity.toast(result.exceptionOrNull()?.message.orEmpty())
            val scroll = ScrollView(activity).apply { addView(activity.label(text, 12, mono = true).apply { setTextIsSelectable(true) }) }
            activity.dialog("Журнал", scroll, "Скопіювати") { activity.copy(text) }
            scroll.post { scroll.fullScroll(View.FOCUS_DOWN) }
        }
    }

    companion object {
        fun duration(seconds: Long): String {
            val (minutes, hours, days) = Triple(seconds / 60, seconds / 3600, seconds / 86_400)
            return when {
                days > 0 -> "$days дн ${hours % 24} год"
                hours > 0 -> "$hours год ${minutes % 60} хв"
                minutes > 0 -> "$minutes хв"
                else -> "$seconds с"
            }
        }

        private fun gb(bytes: Long) = String.format(Locale.forLanguageTag("uk"), "%.1f ГБ", bytes / (1024.0 * 1024 * 1024))

        /** Рядки «назва — значення»; чого сервер не знає, того немає. */
        fun facts(s: JSONObject, system: JSONObject): List<Pair<String, String>> = buildList {
            add("Модель" to if (s.optBoolean("loading")) "завантажується…" else s.optString("model"))
            s.optJSONObject("replies")?.optDouble("speed")?.takeIf { !it.isNaN() }?.let {
                add("Швидкість" to String.format(Locale.forLanguageTag("uk"), "%.1f ток/с", it))
            }
            system.optDouble("cpu").takeIf { !it.isNaN() }?.let { add("Процесор" to "${Math.round(it)}%") }
            system.optDouble("temp").takeIf { !it.isNaN() }?.let { add("Температура" to "${Math.round(it)} °C") }
            val total = system.optLong("mem_total")
            if (total > 0) add("Пам'ять" to "${gb(total - system.optLong("mem_available"))} з ${gb(total)}")
            if (system.optLong("disk_total") > 0) add("Вільно на диску" to gb(system.optLong("disk_free")))
            system.optJSONObject("battery")?.let {
                add("Батарея" to "${it.optInt("percent")}%" + if (it.optBoolean("on_battery")) ", живлення немає" else "")
            }
            add("Комп'ютер увімкнено" to duration(system.optLong("uptime")))
        }
    }
}

private fun JSONArray.strings(): List<String> = (0 until length()).map { optString(it) }
