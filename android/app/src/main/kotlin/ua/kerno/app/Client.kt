package ua.kerno.app

import org.json.JSONException
import org.json.JSONObject
import java.io.IOException
import java.io.InputStream
import java.io.OutputStream
import java.net.HttpURLConnection
import java.net.URL
import java.net.URLEncoder

/** Сервер відповів помилкою. */
class ServerError(message: String, val code: Int = 0) : IOException(message)

/** З'єднання не встановилося: запит до сервера не дійшов. */
class Unreachable(message: String) : IOException(message)

/** Зв'язок обірвався посеред запиту; сервер від цього роботу не зупиняє. */
class ConnectionLost(message: String) : IOException(message)

class Cancelled : IOException("Зупинено")

/** Ручка для скасування запиту з іншого потоку. */
class Call {
    private val lock = Object()
    private var connection: HttpURLConnection? = null
    private var wake = false

    @Volatile
    var cancelled = false
        private set

    /** Сервер знає цей запит за ключем: з'єднання можна закрити й приєднатися знову. */
    @Volatile
    var joined = false

    /** Коли востаннє щось надійшло (мс Unix: на відміну від nanoTime, цей час іде й уві сні телефона). */
    @Volatile
    var heard = System.currentTimeMillis()

    /** Коли сервер востаннє озвався; на відміну від [heard], нова спроба підключитися цього не змінює. */
    @Volatile
    var alive = System.currentTimeMillis()

    fun attach(c: HttpURLConnection) = synchronized(lock) {
        if (cancelled) throw Cancelled()
        connection = c
        heard = System.currentTimeMillis()
    }

    /** Закриває з'єднання, тож викликати не з головного потоку. */
    fun cancel() {
        val c = synchronized(lock) {
            cancelled = true
            lock.notifyAll()
            connection
        }
        c?.disconnect()
    }

    /**
     * Підключитися зараз, не чекаючи паузи (додаток знову на екрані). З'єднання, яке мовчить, хоча сервер
     * озивається щосекунди, вже мертве: закриваємо його. Тому викликати не з головного потоку.
     */
    fun retryNow() {
        val dead = synchronized(lock) {
            wake = true
            lock.notifyAll()
            connection.takeIf { joined && System.currentTimeMillis() - heard > SILENCE }
        }
        dead?.disconnect()
    }

    fun pause(millis: Long) = synchronized(lock) {
        val until = System.nanoTime() + millis * 1_000_000
        wake = false
        while (!cancelled && !wake) {
            val left = (until - System.nanoTime()) / 1_000_000
            if (left <= 0) break
            lock.wait(left)
        }
        if (cancelled) throw Cancelled()
    }

    private companion object {
        const val SILENCE = 5_000L
    }
}

data class Hello(val base: String, val name: String, val auth: Boolean)

/** Проєкт на комп'ютері. `github` — завантажено з GitHub, тож його можна оновити. */
data class Project(val workspace: String, val name: String, val github: Boolean = false)

/** Кому сервер віддає повідомлення: помічникові агента, звичайній відповіді (усе null) або спершу відкрити репозиторій `repo`. */
class Route(val helper: String?, val repo: String? = null, val task: String? = null)

/** HTTP-клієнт Kerno. Усі виклики блокуючі. `open` обирає мережу, через яку видно сервер. */
class Client(
    base: String,
    private val token: String?,
    private val open: (URL) -> HttpURLConnection,
) {
    @Volatile
    var base = base
        private set

    /** Адреса того самого сервера в інтернеті: сюди переходимо, коли локальна мережа лишилася позаду. */
    var fallback: String? = null
    var switched: (String) -> Unit = {}

    /** З'єднання не встановилося, тож запит ще не надіслано і його можна безпечно спрямувати на іншу адресу. */
    private fun connect(
        method: String, path: String, body: JSONObject?, stream: Boolean, call: Call?,
        connectMs: Int = 10_000, readMs: Int = 60_000, file: ((OutputStream) -> Unit)? = null,
    ): HttpURLConnection = try {
        connectOnce(method, path, body, stream, call, connectMs, readMs, file)
    } catch (e: Unreachable) {
        val other = fallback
        if (other == null || other == base) throw e
        val c = connectOnce(method, path, body, stream, call, connectMs, readMs, file, other)
        base = other
        switched(other)
        c
    }

    private fun connectOnce(
        method: String, path: String, body: JSONObject?, stream: Boolean, call: Call?,
        connectMs: Int, readMs: Int, file: ((OutputStream) -> Unit)?, base: String = this.base,
    ): HttpURLConnection {
        val c = open(URL(base + path))
        call?.attach(c)
        c.requestMethod = method
        c.connectTimeout = connectMs
        c.readTimeout = readMs
        c.useCaches = false
        c.instanceFollowRedirects = false
        c.setRequestProperty("Accept", if (stream) STREAM else "application/json")
        // Нове з'єднання на кожен запит: після зміни мережі старі сокети мертві.
        c.setRequestProperty("Connection", "close")
        if (!token.isNullOrBlank()) c.setRequestProperty("Authorization", "Bearer $token")
        val bytes = body?.toString()?.toByteArray()
        if (bytes != null) {
            c.doOutput = true
            c.setRequestProperty("Content-Type", "application/json")
            // Фіксована довжина не дає HttpURLConnection мовчки повторити POST.
            c.setFixedLengthStreamingMode(bytes.size)
        } else if (file != null) {
            c.doOutput = true
            c.setRequestProperty("Content-Type", "application/octet-stream")
            // Частинами, щоб великий файл не займав пам'ять телефона, а його розмір можна було не знати наперед.
            c.setChunkedStreamingMode(0)
        }
        try {
            c.connect()
        } catch (e: IOException) {
            c.disconnect()
            if (call?.cancelled == true) throw Cancelled()
            throw Unreachable("Немає з'єднання з $base")
        }
        try {
            lossy(call) {
                bytes?.let { b -> c.outputStream.use { it.write(b) } }
                file?.let { write ->
                    val out = c.outputStream
                    write(out)
                    // Лише після повного файлу: закритий раніше потік сервер прийняв би за цілий, але коротший файл.
                    out.close()
                }
                c.responseCode
            }
        } catch (e: IOException) {
            c.disconnect()
            throw e
        }
        return c
    }

    private inline fun <T> lossy(call: Call?, block: () -> T): T = try {
        block()
    } catch (e: ServerError) {
        throw e
    } catch (e: Exception) {
        if (e !is IOException && e !is JSONException && e !is IllegalStateException && e !is NullPointerException) throw e
        if (call?.cancelled == true) throw Cancelled()
        throw ConnectionLost("Зв'язок із сервером обірвався")
    }

    private fun check(c: HttpURLConnection, call: Call?) {
        val code = lossy(call) { c.responseCode }
        if (code in 200..299) return
        val text = runCatching { c.errorStream?.use { it.readBytes().decodeToString() } }.getOrNull().orEmpty()
        val error = runCatching { JSONObject(text).optString("error") }.getOrNull().orEmpty()
        throw ServerError(error.ifBlank { text.trim().take(300).ifBlank { "Сервер відповів кодом $code" } }, code)
    }

    private fun text(
        method: String, path: String, body: JSONObject? = null, call: Call? = null,
        connectMs: Int = 10_000, readMs: Int = 60_000, file: ((OutputStream) -> Unit)? = null,
    ): String {
        val c = connect(method, path, body, false, call, connectMs, readMs, file)
        try {
            check(c, call)
            return lossy(call) { c.inputStream.use { it.readBytes().decodeToString() } }
        } finally {
            c.disconnect()
        }
    }

    fun route(body: JSONObject): Route = try {
        post("/api/dispatch", body).let {
            val repo = it.optJSONObject("repo")
            Route(if (it.optBoolean("agent")) it.text("helper") else null, repo?.text("url"), repo?.text("task"))
        }
    } catch (e: ServerError) {
        // Старіший Kerno на комп'ютері ще не вміє розподіляти повідомлення.
        if (e.code == 404) Route(null) else throw e
    }

    fun projects(): List<Project> = try {
        val list = get("/api/projects").getJSONArray("projects")
        (0 until list.length()).map { list.getJSONObject(it) }.map { Project(it.getString("workspace"), it.getString("name"), it.text("repo") != null) }
    } catch (e: ServerError) {
        throw if (e.code == 404) ServerError("Оновіть Kerno на комп'ютері, щоб вибирати проєкти", 404) else e
    }

    /** Створює проєкт за назвою або відкриває репозиторій GitHub за посиланням. Відповідь: `workspace` і, для репозиторію, `message`. */
    fun createProject(name: String, call: Call = Call(), update: (String) -> Unit = {}): JSONObject =
        followProject("/api/projects", JSONObject().put("name", name), call, update)

    /** Завантажує нові коміти проєкту з GitHub і повертає, що змінилося. */
    fun updateProject(workspace: String): String =
        followProject("/api/projects/update", JSONObject().put("workspace", workspace), Call()) {}.optString("message")

    /**
     * Завантаження може тривати хвилини, тож сервер щосекунди повідомляє, скільки готово. Воно належить серверу:
     * після обриву зв'язку той самий запит приєднується до нього.
     */
    private fun followProject(path: String, body: JSONObject, call: Call, update: (String) -> Unit): JSONObject {
        var lost = 0
        while (true) {
            try {
                val answer = json(text("POST", path, body.put("progress", true), call))
                call.alive = System.currentTimeMillis()
                if (!answer.optBoolean("pending")) return answer
                lost = 0
                update(answer.optString("message"))
            } catch (e: IOException) {
                if (e !is ConnectionLost && e !is Unreachable || ++lost > 10) throw e
                call.pause(2_000)
            }
        }
    }

    /** Файл із сервера, наприклад графік. */
    fun bytes(path: String): ByteArray {
        val c = connect("GET", path, null, false, null)
        try {
            check(c, null)
            return lossy(null) { c.inputStream.use { it.readBytes() } }
        } finally {
            c.disconnect()
        }
    }

    fun get(path: String, call: Call? = null): JSONObject = json(text("GET", path, call = call))

    fun post(path: String, body: JSONObject): JSONObject = json(text("POST", path, body))

    /**
     * Обмінює код доступу на ключ цього телефона, який на сервері можна відкликати окремо.
     * Старіший Kerno такого не вміє, а Kerno лише для свого комп'ютера цього не потребує: там лишається сам код.
     */
    fun register(device: String): String? = try {
        post("/api/devices", JSONObject().put("name", device)).getString("token")
    } catch (e: ServerError) {
        if (e.code == 401 || e.code == 429) throw e
        token
    }

    /** Адреса сервера в інтернеті, якщо її ввімкнено. */
    fun remoteUrl(): String? = get("/api/devices").text("remote_url")?.takeIf { it.startsWith("https://") }

    fun files(user: String): List<JSONObject> =
        get("/api/files?user_id=" + encode(user)).optJSONArray("files")?.objects().orEmpty()

    fun removeFile(user: String, name: String): JSONObject =
        json(text("DELETE", "/api/files?user_id=${encode(user)}&name=${encode(name)}"))

    /** Надсилає файл і повертає ім'я, під яким його збережено. `sent` отримує кількість надісланих байтів. */
    fun upload(user: String, name: String, input: InputStream, call: Call, sent: (Long) -> Unit): String {
        val saved = json(text("POST", "/api/files?user_id=${encode(user)}&name=${encode(name)}", call = call) { out ->
            val buffer = ByteArray(64 * 1024)
            var total = 0L
            while (true) {
                val n = try {
                    input.read(buffer)
                } catch (e: IOException) {
                    throw ServerError("Файл не читається на телефоні")
                }
                if (n < 0) break
                total += n
                if (total > MAX_FILE) throw ServerError(TOO_BIG)
                out.write(buffer, 0, n)
                sent(total)
            }
        })
        return saved.text("name") ?: name
    }

    private fun json(text: String) = try {
        JSONObject(text)
    } catch (e: JSONException) {
        throw ServerError("Сервер надіслав незрозумілу відповідь")
    }

    /** Чи є за цією адресою Kerno. Код доступу тут не потрібен і не надсилається. */
    fun hello(connectMs: Int = 5_000, readMs: Int = 5_000): Hello {
        val open = Client(base, null, open)
        try {
            val h = json(open.text("GET", "/api/hello", connectMs = connectMs, readMs = readMs))
            if (h.optString("app") != "kerno") throw ServerError("За цією адресою працює не Kerno")
            return Hello(base, h.optString("name").ifBlank { base.substringAfter("://") }, h.optBoolean("auth"))
        } catch (e: ServerError) {
            // Сервери, старші за /api/hello: пошук не має знаходити чужі програми на цьому порту.
            if (e.code != 404) throw e
            if (open.text("GET", "/health", connectMs = connectMs, readMs = readMs).trim() != "ok" ||
                !open.get("/api/info").has("target_precision")
            ) throw ServerError("За цією адресою працює не Kerno")
            return Hello(base, base.substringAfter("://"), false)
        }
    }

    /** Потік подій NDJSON; без `body` — GET, щоб приєднатися до завдання, яке вже виконується. */
    fun stream(path: String, body: JSONObject?, call: Call, update: (JSONObject) -> Unit): JSONObject {
        // Сервер надсилає heartbeat щосекунди, тож 30 с тиші означають обрив.
        val c = connect(if (body == null) "GET" else "POST", path, body, true, call, readMs = 30_000)
        try {
            check(c, call)
            lossy(call) {
                c.inputStream.bufferedReader().use { reader ->
                    if (c.contentType != STREAM) return JSONObject(reader.readText())
                    while (true) {
                        val line = reader.readLine() ?: break
                        call.heard = System.currentTimeMillis()
                        call.alive = call.heard
                        if (line.isBlank()) continue
                        val event = JSONObject(line)
                        when (event.optString("kind")) {
                            "heartbeat" -> {}
                            "result" -> return event.getJSONObject("result")
                            "error" -> throw ServerError(event.optString("text", "Помилка сервера"))
                            else -> update(event)
                        }
                    }
                }
            }
            if (call.cancelled) throw Cancelled()
            throw ConnectionLost("З'єднання завершилося до отримання відповіді")
        } finally {
            c.disconnect()
        }
    }

    /**
     * Запускає завдання агента чи відповідь чату (`path` і `body`) або приєднується до вже запущеного (`path == null`).
     * Після обриву зв'язку підключається знову, бо сервер працює далі.
     */
    fun runJob(
        user: String, requestId: String, agent: Boolean, path: String?, body: JSONObject?, call: Call, update: (JSONObject) -> Unit,
    ): JSONObject {
        var started = path == null
        var lost: IOException? = null
        if (path != null) {
            try {
                return stream(path, JSONObject(body.toString()).put("request_id", requestId), call) {
                    if (it.optString("kind") == "job") {
                        started = true
                        call.joined = true
                    }
                    update(it)
                }
            } catch (e: ConnectionLost) {
                lost = e
            }
        }
        val job = "/api/agent/job?user_id=" + encode(user)
        var delay = 1_000L
        while (true) {
            if (lost != null) {
                update(stage(if (agent) "Зв'язок втрачено, завдання триває на сервері. Підключаюся знову…" else "Зв'язок втрачено. Підключаюся знову, щоб забрати відповідь…"))
                call.pause(delay)
                delay = (delay * 2).coerceAtMost(15_000)
            }
            try {
                val state = get(job, call)
                if (agent && state.optString("state") == "saved" && started) return state.getJSONObject("result")
                if (state.optString("request_id") != requestId) {
                    throw ServerError(lost?.message ?: if (agent) "Завдання більше немає на сервері" else "Цієї відповіді вже немає на сервері")
                }
                when (state.optString("state")) {
                    "done" -> return state.getJSONObject("result")
                    "error" -> throw ServerError(state.optString("error", "Помилка сервера"))
                }
                delay = 1_000
                call.joined = true
                return stream(job, null, call, update)
            } catch (e: ConnectionLost) {
                lost = e
            } catch (e: Unreachable) {
                lost = e
            }
        }
    }

    companion object {
        /** Ключ пристрою довший за будь-який код доступу. */
        fun isCode(token: String): Boolean = token.count { it.isLetterOrDigit() } < 32

        const val STREAM = "application/x-ndjson"

        /** Стільки приймає сервер. */
        const val MAX_FILE = 50L * 1024 * 1024
        const val TOO_BIG = "Файл більший за 50 МБ"

        fun encode(s: String): String = URLEncoder.encode(s, "UTF-8")

        fun stage(text: String): JSONObject = JSONObject().put("kind", "stage").put("text", text)
    }
}
