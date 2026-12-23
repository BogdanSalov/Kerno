package ua.kerno.app

import org.json.JSONArray
import org.json.JSONObject
import java.io.ByteArrayInputStream
import java.io.ByteArrayOutputStream
import java.io.IOException
import java.io.InputStream
import java.io.OutputStream
import java.net.HttpURLConnection
import java.net.URL
import java.util.concurrent.ConcurrentHashMap

/**
 * Демо без комп'ютера: заготовлені відповіді у форматі сервера Kerno. Запити не виходять у мережу,
 * але проходять через той самий [Client], тож екран поводиться як зі справжнім сервером.
 */
object Demo {
    /** Домен .invalid зарезервовано, тож справжнього комп'ютера з таким ім'ям не буває. */
    private const val HOST = "demo.invalid"
    const val BASE = "http://$HOST"
    const val NAME = "Демо"

    /** Пауза між подіями; у тестах нуль. */
    @Volatile
    var pace = 1L

    /** Скільки кроків уже зроблено в чаті й чи просили зупинитися. */
    private class Task { @Volatile var done = 0; @Volatile var stopped = false }

    private val tasks = ConcurrentHashMap<String, Task>()
    private val asked = ConcurrentHashMap<String, Int>()
    private val projects = java.util.concurrent.CopyOnWriteArrayList(listOf("Крамниця"))

    fun handles(url: URL) = url.host == HOST

    fun open(url: URL): HttpURLConnection = Connection(url)

    private fun obj(vararg pairs: Pair<String, Any?>) = JSONObject().also { j -> pairs.forEach { (k, v) -> j.put(k, v ?: JSONObject.NULL) } }

    private const val DIFF = "-     price + price * percent / 100\n+     price - price * percent / 100"

    private fun step(n: Int, thought: String, tool: String, path: String, seen: String?, ok: Boolean = true, log: String? = null) =
        obj("n" to n, "thought" to thought, "tool" to tool, "args" to obj("path" to path), "observation" to seen, "full_log" to log, "ok" to ok)

    private val steps = listOf(
        step(1, "Запущу тест, щоб побачити помилку", "run_test", "src/lib.rs", "discount_reduces_price: FAILED\nleft: 110, right: 90", ok = false),
        step(2, "Знайду функцію, яку перевіряє тест", "code_read", "src/lib.rs",
            "1| pub fn discount(price: u32, percent: u32) -> u32 {\n2|     price + price * percent / 100\n3| }"),
        step(3, "Знижку додають, а треба відняти", "code_edit", "src/lib.rs", null, ok = false),
    )
    private val edited = step(3, "Знижку додають, а треба відняти", "code_edit", "src/lib.rs", "Записано src/lib.rs", log = DIFF)
    private val refused = step(3, "Знижку додають, а треба відняти", "code_edit", "src/lib.rs", "Користувач відхилив дію", ok = false)
    private val tested = step(4, "Перевірю, чи тест проходить", "run_test", "src/lib.rs", "discount_reduces_price: ok\n1 passed; 0 failed")

    private fun reply(status: String, answer: String, steps: List<JSONObject>, pending: JSONObject? = null) = obj(
        "run_id" to "demo", "status" to status, "answer" to answer, "steps" to JSONArray(steps), "pending" to pending,
        "resumable" to (status == "Stopped"), "turn_id" to if (status == "Answered") "demo" else null, "model" to "демо",
    )

    private fun result(value: JSONObject) = obj("kind" to "result", "result" to value)

    private fun stage(text: String) = Client.stage(text)

    /** Кроки до підтвердження, починаючи з першого незробленого. */
    private fun work(task: Task, request: String, pause: (Long) -> Unit) = sequence {
        yield(obj("kind" to "job", "request_id" to request))
        for (i in 0 until task.done) yield(obj("kind" to "step", "step" to steps[i]))
        while (task.done < steps.size) {
            yield(stage(steps[task.done].getString("thought") + "…"))
            repeat(8) { if (!task.stopped) pause(250) }
            if (task.stopped) {
                yield(result(reply("Stopped", "", steps.take(task.done))))
                return@sequence
            }
            yield(obj("kind" to "step", "step" to steps[task.done]))
            task.done++
        }
        yield(result(waiting()))
    }

    private fun waiting() = reply("NeedsConfirmation", "", steps, obj(
        "run_id" to "demo", "tool" to "code_edit", "description" to "/home/demo/shop/src/lib.rs\nЗмінити src/lib.rs, рядок 2:\n$DIFF",
    ))

    private fun decide(approve: Boolean, task: Task, request: String, pause: (Long) -> Unit) = sequence {
        yield(obj("kind" to "job", "request_id" to request))
        val before = steps.take(2)
        if (!approve) {
            pause(1_000)
            yield(result(reply("Answered", "Добре, файл не змінюю. Помилка в `discount`: знижка додається до ціни, а має відніматися.", before + refused)))
            return@sequence
        }
        yield(obj("kind" to "step", "step" to edited))
        yield(stage("Перевірю, чи тест проходить…"))
        repeat(8) { if (!task.stopped) pause(250) }
        yield(result(reply("Answered",
            "Виправив **discount**: знижка тепер віднімається, тест проходить.\n\n```rust\npub fn discount(price: u32, percent: u32) -> u32 {\n    price - price * percent / 100\n}\n```\n\n" +
                "Це приклад: у демо жоден файл не змінено.", before + edited + tested)))
    }

    private val answers = listOf(
        "Це демо, тому відповідь заготовлена і від вашого запитання не залежить. Після підключення до комп'ютера тут відповідатиме модель Kerno.\n\n" +
            "Напишіть «виправ тест»: Kerno сам візьметься за роботу, і ви побачите кроки, зміну у файлі та запит дозволу.",
        "Так виглядає відповідь із кодом:\n\n```python\ndef greet(name):\n    return f\"Привіт, {name}!\"\n\nprint(greet(\"Kerno\"))\n```\n\nКнопка «Копіювати» працює, а довгі рядки прокручуються вбік.",
        "А так виглядає довша відповідь:\n\n# Як підключити комп'ютер\n1. Увімкніть на телефоні точку доступу.\n2. Підключіть до неї комп'ютер.\n3. Запустіть `kerno --lan`.\n4. У меню списку чатів виберіть «Підключити комп'ютер».",
    )

    private const val PHOTO = "Це демо, тож фото лишилося на телефоні. Справжній Kerno прочитає на ньому текст, а якщо цього замало, " +
        "на саме зображення подивиться модель із зором на вашому комп'ютері."

    private fun chat(body: JSONObject, pause: (Long) -> Unit) = sequence {
        val text = if ((body.optJSONArray("photos")?.length() ?: 0) > 0) PHOTO else answers[(asked.merge(body.optString("user_id"), 1, Int::plus)!! - 1) % answers.size]
        for (progress in listOf("…", " · 35%", " · 70%")) {
            yield(stage("Читаю запит$progress"))
            pause(300)
        }
        var end = 0
        while (end < text.length) {
            end = text.indexOf(' ', end + 1).takeIf { it > 0 } ?: text.length
            yield(obj("kind" to "text", "text" to text.take(end)))
            pause(60)
        }
        val hits = JSONArray().put(obj("title" to "Приклад джерела", "url" to "https://example.com/"))
        yield(result(obj("reply" to text, "turn_id" to "demo", "model" to "демо",
            "web" to if (body.optBoolean("web_search")) obj("hits" to hits) else null)))
    }

    private fun param(url: URL, name: String) = url.query.orEmpty().split('&').firstOrNull { it.startsWith("$name=") }
        ?.let { java.net.URLDecoder.decode(it.substringAfter('='), "UTF-8") }.orEmpty()

    /** Назва й розмір доданих файлів: сам вміст у демо нікуди не йде. */
    private val files = ConcurrentHashMap<String, Long>()

    private fun files(method: String, name: String, size: Long) = when (method) {
        "POST" -> obj("name" to name).also { files[name] = size }
        "DELETE" -> obj("ok" to true).also { files -= name }
        else -> obj("files" to JSONArray(files.toSortedMap().map { (name, size) -> obj("name" to name, "size" to size) }))
    }

    private fun answer(url: URL, method: String, body: JSONObject, size: Long, pause: (Long) -> Unit): Any? {
        val user = body.optString("user_id")
        val request = body.optString("request_id")
        return when (url.path) {
            "/api/hello" -> obj("app" to "kerno", "name" to NAME, "auth" to false)
            "/api/info" -> obj("web_available" to true, "agent" to obj("available" to true))
            // Прохання щось зробити показує роботу агента, решта — звичайну відповідь.
            "/api/dispatch" -> listOf("виправ", "зроби", "додай", "тест", "знайди")
                .any { it in body.optString("message").lowercase() && (body.optJSONArray("photos")?.length() ?: 0) == 0 }
                .let { work -> obj("agent" to work, "helper" to if (work) "test_diagnosis" else null) }
            "/api/models" -> obj("models" to JSONArray())
            "/api/projects" -> body.text("name")?.trim()?.removeSuffix("/")?.substringAfterLast('/')?.let { name ->
                projects += name
                obj("name" to name, "workspace" to name)
            } ?: obj("projects" to JSONArray(projects.map { obj("name" to it, "workspace" to it) }))
            "/api/feedback" -> obj("ok" to true)
            "/api/files" -> files(method, param(url, "name"), size)
            "/api/session/end" -> obj("consolidation" to obj("total" to 0))
            "/api/chat" -> chat(body, pause)
            "/api/agent" -> work(Task().also { tasks[user] = it }, request, pause)
            "/api/agent/resume" -> work(tasks.getOrPut(user) { Task() }.also { it.stopped = false }, request, pause)
            "/api/agent/confirm" -> decide(body.optBoolean("approve"), tasks.getOrPut(user) { Task() }.also { it.stopped = false }, request, pause)
            "/api/agent/stop" -> obj("stopped" to (tasks[user]?.also { it.stopped = true } != null))
            // Після виходу з демо посеред завдання: показати зроблене й дати продовжити.
            "/api/agent/job" -> obj("state" to "saved", "result" to (tasks[param(url, "user_id")]?.done ?: 0).let { done ->
                if (done == steps.size) waiting() else reply("Stopped", "", steps.take(done))
            })
            else -> null
        }
    }

    private class Connection(url: URL) : HttpURLConnection(url) {
        private val body = ByteArrayOutputStream()
        private var size = 0L
        private val counter = object : OutputStream() {
            override fun write(b: Int) { size++ }
            override fun write(b: ByteArray, off: Int, len: Int) { size += len }
        }
        @Volatile private var closed = false
        private var input: InputStream? = null

        private fun pause(millis: Long) {
            Thread.sleep(millis * pace)
            if (closed) throw IOException("closed")
        }

        override fun connect() { connected = true }
        override fun disconnect() { closed = true }
        override fun usingProxy() = false
        override fun getOutputStream(): OutputStream = if (url.path == "/api/files") counter else body

        override fun getResponseCode(): Int {
            if (input == null) {
                val sent = body.toString("UTF-8")
                val reply = answer(url, method, if (sent.isEmpty()) JSONObject() else JSONObject(sent), size, ::pause)
                responseCode = if (reply == null) 404 else 200
                @Suppress("UNCHECKED_CAST")
                input = if (reply is Sequence<*>) Events((reply as Sequence<JSONObject>).iterator())
                else ByteArrayInputStream(reply?.toString().orEmpty().toByteArray())
            }
            return responseCode
        }

        override fun getContentType() = if (input is Events) Client.STREAM else "application/json"
        override fun getInputStream(): InputStream = getResponseCode().let { input!! }
        override fun getErrorStream(): InputStream? = input
    }

    /** Віддає кожну подію окремим читанням, щойно вона з'явиться. */
    private class Events(private val events: Iterator<JSONObject>) : InputStream() {
        private var line = ByteArrayInputStream(ByteArray(0))

        override fun read(): Int = ByteArray(1).let { if (read(it, 0, 1) < 0) -1 else it[0].toInt() and 0xff }

        override fun read(b: ByteArray, off: Int, len: Int): Int {
            if (len == 0) return 0
            if (line.available() == 0) {
                if (!events.hasNext()) return -1
                line = ByteArrayInputStream("${events.next()}\n".toByteArray())
            }
            return line.read(b, off, len)
        }

        // Інакше буферизований читач чекав би на наступну подію, щоб заповнити буфер.
        override fun available() = line.available()
    }
}
