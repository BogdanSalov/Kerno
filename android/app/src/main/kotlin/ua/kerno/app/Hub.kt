package ua.kerno.app

import android.content.Context
import android.net.Uri
import android.os.Build
import android.os.Handler
import android.os.Looper
import android.util.AtomicFile
import android.util.Log
import org.json.JSONArray
import org.json.JSONObject
import java.io.File
import java.util.concurrent.Executors

/** `remote` — адреса того самого сервера в інтернеті, якщо вона є. */
data class Server(val name: String, val base: String, val token: String?, val remote: String? = null)

/**
 * Стан додатка: сервер, чати й запити, що виконуються. Живе довше за екран.
 * Поля читає і змінює лише головний потік.
 */
class Hub(private val context: Context) {
    interface Listener {
        /** Змінився список чатів або репліки цього чату. */
        fun chatChanged(chat: Chat)

        /** Нові дані в репліці, яка ще виконується (до ~12 разів на секунду). */
        fun progress(chat: Chat, message: Message)
        fun infoChanged()

        /** Змінився стан надсилання файлів. */
        fun uploadsChanged()

        /** Сервер більше не приймає збережений код доступу. */
        fun codeRejected(error: String)
    }

    val lan = Lan(context)
    val notices = Notices(context)
    private val main = Handler(Looper.getMainLooper())
    private val network = Executors.newCachedThreadPool()
    private val disk = Executors.newSingleThreadExecutor()
    private val file = AtomicFile(File(context.filesDir, "chats.json"))
    private val prefs = context.getSharedPreferences("kerno", Context.MODE_PRIVATE)
    private val calls = HashMap<Message, Call>()
    private val resolver = context.contentResolver

    /** Файли надсилаються по одному, у порядку вибору. */
    private val uploader = Executors.newSingleThreadExecutor()
    val uploads = mutableListOf<Upload>()

    /** Вибрані, поки додаток ще не підключився: система могла закрити його під вікном вибору. */
    private val waiting = mutableListOf<() -> Picked>()

    /** Текст із «Поділитися», який ще не показано в чаті; порожній, якщо поділилися лише файлами. */
    var shared: String? = null

    /** Відповіді, які просили зупинити, але сервер був недоступний. */
    private val unstopped = HashSet<Call>()

    var listener: Listener? = null
    private var hiddenAt: Long? = null
    val chats = mutableListOf<Chat>()
    var server: Server? = null
        private set

    /** Відповіді /api/info та /api/models поточного сервера. */
    var info: JSONObject? = null
        private set
    var models: JSONObject? = null
        private set

    var user: String
        get() = prefs.getString("user", null) ?: "default"
        set(value) = prefs.edit().putString("user", value.filter { it in 'a'..'z' || it in 'A'..'Z' || it in '0'..'9' || it in "-_" }.ifEmpty { "default" }).apply()

    var notificationsAsked: Boolean
        get() = prefs.getBoolean("notifications_asked", false)
        set(value) = prefs.edit().putBoolean("notifications_asked", value).apply()

    /** Згода надсилати звук службі розпізнавання мови, коли телефон не вміє розпізнавати сам. */
    var speechOnline: Boolean
        get() = prefs.getBoolean("speech_online", false)
        set(value) = prefs.edit().putBoolean("speech_online", value).apply()

    /** Останній сервер: до нього підключаємося під час запуску. */
    val last: Server?
        get() = prefs.getString("last", null)?.let(::saved)

    init {
        runCatching { JSONArray(file.readFully().decodeToString()).objects().forEach { chats += Chat.fromJson(it) } }
            .onFailure { if (file.baseFile.exists()) Log.w("Kerno", "chats.json", it) }
    }

    private fun saved(name: String): Server? = prefs.getString("server:$name", null)?.let {
        val j = JSONObject(it)
        Server(name, j.getString("base"), j.text("token"), j.text("remote"))
    }

    fun client(server: Server) = Client(server.base, server.token, ::open).apply {
        fallback = server.remote
        switched = { base ->
            main.post { this@Hub.server?.let { if (it.name == server.name) this@Hub.server = it.copy(base = base) } }
        }
    }

    private fun open(url: java.net.URL) = if (Demo.handles(url)) Demo.open(url) else lan.open(url)

    val demo get() = server?.base == Demo.BASE

    private fun current(): Client = client(checkNotNull(server))

    /** Виконує `work` у фоні, а `done` — на головному потоці. */
    fun <T> background(work: () -> T, done: (Result<T>) -> Unit) {
        network.execute {
            val result = runCatching(work)
            main.post { done(result) }
        }
    }

    // ---------- Підключення ----------

    /**
     * Перевіряє адресу й код. ServerError з кодом 401 означає, що потрібен (інший) код.
     * `remote` — запасна адреса в інтернеті, якщо за `base` сервера немає.
     */
    fun connect(base: String, code: String?, remote: String? = null, done: (Result<Server>) -> Unit) = background({
        val hello = try {
            Client(base, null, ::open).hello()
        } catch (e: java.io.IOException) {
            // У чужій мережі за тією ж локальною адресою може відповісти й чужий пристрій.
            if (remote == null || remote == base) throw e
            Client(remote, null, ::open).hello()
        }
        val known = saved(hello.name)
        var token = code?.trim()?.ifEmpty { null } ?: known?.token
        if (hello.auth && token == null) throw ServerError("", 401)
        if (hello.auth && token != null && Client.isCode(token)) {
            token = Client(hello.base, token, ::open).register(listOf(Build.MANUFACTURER, Build.MODEL).joinToString(" "))
        }
        val direct = Client(hello.base, token, ::open)
        val online = runCatching { direct.remoteUrl() }
        // Старіший сервер цього не знає; збій зв'язку теж не привід забувати адресу.
        val next = Server(hello.name, hello.base, token, if (online.isSuccess) online.getOrNull() else known?.remote)
        val client = client(next)
        next to (client.get("/api/info") to runCatching { client.get("/api/models") }.getOrNull())
    }) { result ->
        result.onSuccess { (next, data) ->
            // Демо не запам'ятовується: наступний запуск знову шукає комп'ютер.
            // Локальна адреса лишається першою: удома вона швидша й працює без інтернету.
            if (base != Demo.BASE) prefs.edit()
                .putString("server:${next.name}", JSONObject()
                    .put("base", if (next.base == next.remote) saved(next.name)?.base ?: next.base else next.base)
                    .put("token", next.token).put("remote", next.remote).toString())
                .putString("last", next.name)
                .apply()
            server = next
            info = data.first
            models = data.second
            resumeAll()
            upload(waiting.toList().also { waiting.clear() })
        }
        done(result.map { it.first })
    }

    fun disconnect() {
        // Сервер працює далі; після повернення додаток приєднається до цих запитів знову.
        val open = calls.values.toList()
        calls.clear()
        network.execute { open.forEach(Call::cancel) }
        uploads.toList().forEach(::dismiss)
        if (!demo) prefs.edit().remove("last").apply()
        server = null
        info = null
        models = null
        ReplyService.sync(context, this)
    }

    fun refresh() {
        val asked = server ?: return
        background({
            val client = client(asked)
            client.get("/api/info") to client.get("/api/models")
        }) { result ->
            if (server?.name != asked.name) return@background
            result.onSuccess {
                info = it.first
                models = it.second
                listener?.infoChanged()
            }.onFailure(::noticeCode)
        }
    }

    private fun noticeCode(error: Throwable) {
        if ((error as? ServerError)?.code == 401) listener?.codeRejected(error.message.orEmpty())
    }

    // ---------- Чати ----------

    fun serverChats(): List<Chat> = chats.filter { it.server == server?.name }.sortedByDescending { it.updated }

    fun newChat(): Chat {
        // Порожній чат уже є — нового не треба.
        serverChats().firstOrNull { it.messages.isEmpty() && it.title == Chat.NEW }?.let { return it }
        val previous = serverChats().firstOrNull()
        val chat = Chat("m" + java.lang.Long.toHexString(System.currentTimeMillis()), checkNotNull(server).name)
        if (previous != null) {
            chat.web = previous.web
            chat.model = previous.model
            chat.workspace = previous.workspace
        }
        chats += chat
        save()
        return chat
    }

    fun delete(chat: Chat) {
        chat.messages.lastOrNull()?.let { stop(chat, it) {} }
        chats -= chat
        notices.hide(chat)
        save()
    }

    fun save() {
        val snapshot = JSONArray().also { a -> chats.forEach { a.put(it.toJson()) } }.toString()
        disk.execute {
            var out: java.io.FileOutputStream? = null
            try {
                out = file.startWrite()
                out.write(snapshot.toByteArray())
                file.finishWrite(out)
            } catch (e: java.io.IOException) {
                Log.w("Kerno", "chats.json", e)
                file.failWrite(out)
            }
        }
    }

    private fun changed(chat: Chat) {
        save()
        listener?.chatChanged(chat)
        ReplyService.sync(context, this)
    }

    // ---------- Згорнутий додаток ----------

    /** Чати, на відповідь у яких додаток зараз чекає. */
    fun busyChats(): List<Chat> = chats.filter { chat -> chat.messages.lastOrNull() in calls }

    /** Екран знову видно або щойно дозволено сповіщення. */
    fun visible() {
        retryNow()
        hiddenAt = null
        ReplyService.sync(context, this)
    }

    fun hidden() { hiddenAt = System.currentTimeMillis() }

    /** Сервер давно мовчить (комп'ютер вимкнено чи телефон пішов з мережі): не витрачати батарею на нові спроби. */
    fun lostInBackground(): Boolean {
        val since = hiddenAt ?: return false
        val now = System.currentTimeMillis()
        return calls.isNotEmpty() && calls.values.all { now - maxOf(it.alive, since) > GIVE_UP }
    }

    private fun finished(chat: Chat, message: Message) {
        if (listener == null && chat in chats) notice(message)?.let { notices.show(chat, it) }
    }

    private fun userId(chat: Chat) = "$user~${chat.id}"

    // ---------- Запити ----------

    /** Чи вистачить звичайної відповіді, чи потрібен агент, вирішує сервер. */
    fun send(chat: Chat, text: String, photos: List<String> = emptyList(), replaces: List<String> = emptyList(), again: Boolean = false) {
        if (chat.busy) return
        uploads.removeAll { !it.running && it.photo == null }
        listener?.uploadsChanged()
        val reply = Message(false)
        // Попередня заміна могла не дійти до сервера.
        reply.replaces = chat.messages.lastOrNull()?.replaces.orEmpty() + replaces
        chat.messages.lastOrNull()?.replaces = emptyList()
        chat.messages += Message(true, text).also { it.photos = photos }
        chat.messages += reply
        chat.titleFrom(text)
        chat.draft = ""
        chat.updated = System.currentTimeMillis()
        val body = JSONObject().put("user_id", userId(chat)).put("message", text).put("model", chat.model)
            .put("web_search", chat.web && webAvailable).put("workspace", chat.workspace)
            .put("replaces", JSONArray(reply.replaces)).put("photos", JSONArray(photos))
        val client = current()
        val call = Call()
        reply.live = true
        reply.stage = "Kerno думає…"
        calls[reply] = call
        changed(chat)
        val update = { status: String ->
            main.post {
                if (calls[reply] === call) {
                    reply.stage = status
                    listener?.progress(chat, reply)
                }
            }
            Unit
        }
        background({
            val route = if (again) Route(null) else client.route(body)
            route to route.repo?.let { client.createProject(it, call, update) }
        }) { result ->
            // Поки сервер вирішував, повідомлення зупинили або чат видалили.
            if (calls[reply] !== call) return@background
            calls -= reply
            reply.live = false
            result.onSuccess { (route, project) ->
                if (project != null) {
                    chat.workspace = project.optString("workspace")
                    chat.updated = System.currentTimeMillis()
                    reply.stage = ""
                    reply.text = project.optString("message")
                    val task = route.task
                    if (task != null) {
                        // Те, що просили зробити з репозиторієм, виконується вже в новому проєкті. Без changed() між
                        // запитами: ReplyService зупинилася б, а у згорнутому додатку її не можна запустити знову.
                        send(chat, task)
                    } else {
                        changed(chat)
                        finished(chat, reply)
                    }
                    listener?.infoChanged()
                    return@background
                }
                val helper = route.helper
                reply.agent = helper != null
                if (helper != null) body.put("helper", helper)
                run(chat, reply, if (helper != null) "/api/agent" else "/api/chat", body)
            }.onFailure { error ->
                reply.stage = ""
                reply.error = error.message ?: error.toString()
                noticeCode(error)
                changed(chat)
                finished(chat, reply)
            }
        }
    }

    fun confirm(chat: Chat, message: Message, approve: Boolean) {
        val action = message.pending ?: return
        run(chat, message, "/api/agent/confirm", JSONObject().put("user_id", userId(chat))
            .put("run_id", action.optString("run_id")).put("approve", approve))
    }

    fun resume(chat: Chat, message: Message) =
        run(chat, message, "/api/agent/resume", JSONObject().put("user_id", userId(chat)).put("run_id", message.runId))

    /** Повертає файли до стану перед завданням. */
    fun undo(chat: Chat, message: Message, failed: (String) -> Unit) {
        val client = current()
        val body = JSONObject().put("user_id", userId(chat)).put("run_id", message.runId)
        background({ client.post("/api/agent/undo", body) }) { result ->
            result.onSuccess {
                message.undone()
                changed(chat)
            }.onFailure { failed(it.message.orEmpty()) }
        }
    }

    /** Надіслати останнє повідомлення ще раз, коли воно завершилося помилкою. */
    fun retry(chat: Chat) {
        val question = chat.messages.dropLast(1).lastOrNull()?.takeIf { it.mine && !chat.busy } ?: return
        send(chat, question.text, question.photos, chat.cut(chat.messages.size - 2))
    }

    /** Замінює повідомлення виправленим; розмова після нього починається заново. */
    fun edit(chat: Chat, message: Message, text: String) {
        val at = chat.messages.indexOf(message)
        if (at < 0 || chat.busy) return
        send(chat, text, message.photos + takePhotos(MAX_PHOTOS - message.photos.size), chat.cut(at))
    }

    /** Просить іншу відповідь на останнє запитання. */
    fun again(chat: Chat) {
        val question = chat.messages.dropLast(1).lastOrNull()?.takeIf { it.mine && !chat.busy } ?: return
        send(chat, question.text, question.photos, chat.cut(chat.messages.size - 2), again = true)
    }

    /** Знову стежити за запитом, відстеження якого припинили. */
    fun reattach(chat: Chat, message: Message) = run(chat, message, null, null)

    /** Після запуску додатка: приєднатися до того, що сервер робив без нього. */
    private fun resumeAll() {
        for (chat in serverChats()) {
            val message = chat.messages.lastOrNull()?.takeIf { it.live && it !in calls } ?: continue
            if (message.requestId != null) {
                run(chat, message, null, null)
            } else {
                // Додаток закрили, поки сервер вирішував, хто відповість: модель ще не починала.
                message.live = false
                message.error = "Повідомлення не надіслано"
            }
        }
        save()
    }

    private fun run(chat: Chat, message: Message, path: String?, body: JSONObject?) {
        if (chat.messages.any { it in calls }) return
        val client = current()
        val call = Call()
        val user = userId(chat)
        // Якщо підтвердження чи продовження не дійде до сервера, кнопки мають повернутися.
        val before = if (path == null) null else message.toJson()
        if (path != null) message.requestId = java.util.UUID.randomUUID().toString()
        val request = message.requestId.orEmpty()
        message.live = true
        message.detached = false
        message.error = null
        message.speed = 0.0
        message.stage = if (message.agent) "Агент працює…" else "Kerno думає…"
        calls[message] = call
        changed(chat)

        val update = { event: JSONObject ->
            main.post {
                if (calls[message] === call) {
                    when (event.optString("kind")) {
                        "text", "stage", "thought" -> message.live(event)
                        "step" -> event.optJSONObject("step")?.let(message::step)
                    }
                    listener?.progress(chat, message)
                }
            }
            Unit
        }
        background({
            client.runJob(user, request, message.agent, path, body, call, update)
        }) { result ->
            if (calls[message] !== call) return@background
            calls -= message
            val unstopped = unstopped.remove(call)
            message.live = false
            message.stage = ""
            chat.updated = System.currentTimeMillis()
            result.onSuccess { if (message.agent) message.agentReply(it) else message.chatReply(it) }
                .onFailure { error ->
                    when {
                        error !is Cancelled -> message.error = error.message ?: error.toString()
                        message.agent || unstopped -> {
                            message.detached = true
                            message.error = "Немає зв'язку з комп'ютером. Робота може тривати там далі"
                        }
                        message.text.isEmpty() -> message.error = "Зупинено"
                    }
                    if (before != null && message.agent && error !is Cancelled) {
                        message.pending = before.optJSONObject("pending")
                        message.resumable = before.optBoolean("resumable")
                    }
                    noticeCode(error)
                }
            changed(chat)
            finished(chat, message)
        }
    }

    /** Зупиняє сервер. Кроки агента збережуться, а написаний текст відповіді лишається на екрані. */
    fun stop(chat: Chat, message: Message, failed: (String) -> Unit) {
        val call = calls[message] ?: return
        if (!message.agent && message.requestId == null) {
            // Запит ще не почався: сервер лише вирішує, хто його виконає.
            calls -= message
            message.live = false
            message.stage = ""
            message.error = "Зупинено"
            changed(chat)
            network.execute(call::cancel)
            return
        }
        val client = current()
        val body = JSONObject().put("user_id", userId(chat))
        background({ client.post("/api/agent/stop", body) }) { result ->
            result.onSuccess {
                // Підсумок агента ще надійде, а чекати на останній токен відповіді немає сенсу.
                // Старіший сервер і зупиняється лише від закритого з'єднання.
                if (!message.agent) network.execute(call::cancel)
                else {
                    message.stage = "Зупиняється…"
                    listener?.progress(chat, message)
                }
            }.onFailure {
                if (it is ServerError) failed(it.message.orEmpty())
                else {
                    if (calls[message] === call) unstopped += call
                    network.execute(call::cancel)
                }
            }
        }
    }

    /** Додаток знову на екрані або мережа змінилася: не чекати наступної спроби. */
    fun retryNow() {
        val open = calls.values.toList()
        network.execute { open.forEach(Call::retryNow) }
    }

    fun rate(chat: Chat, message: Message, rating: Int, failed: (String) -> Unit) {
        val turn = message.turnId ?: return
        val old = message.rating
        message.rating = rating
        changed(chat)
        val client = current()
        val body = JSONObject().put("user_id", userId(chat)).put("turn_id", turn).put("rating", rating)
        background({ client.post("/api/feedback", body) }) { result ->
            result.onFailure {
                message.rating = old
                changed(chat)
                failed(it.message.orEmpty())
            }
        }
    }

    fun endSession(chat: Chat, done: (Result<JSONObject>) -> Unit) {
        val client = current()
        val body = JSONObject().put("user_id", userId(chat))
        background({ client.post("/api/session/end", body) }, done)
    }

    // ---------- Файли: копії лежать на комп'ютері, спільні для всіх чатів ----------

    fun sendFiles(uris: List<Uri>) = upload(uris.map { uri -> { picked(resolver, uri) } })

    /** Фото ще надсилається: повідомлення про нього було б завчасним. */
    val photosOnTheWay get() = uploads.any { it.running && it.image }

    val hasPhotos get() = uploads.any { it.photo != null }

    /** Забирає додані фото в повідомлення. Зайві лишаються для наступного. */
    fun takePhotos(limit: Int = MAX_PHOTOS): List<String> {
        val taken = uploads.filter { it.photo != null }.take(limit)
        uploads -= taken.toSet()
        listener?.uploadsChanged()
        return taken.mapNotNull { it.photo }
    }

    /** Приймає те, чим поділилися. Задовгий для повідомлення текст стає файлом. */
    fun receive(what: Shared) {
        sendFiles(what.files)
        val long = what.text.length > MAX_MESSAGE
        if (long) {
            val bytes = what.text.toByteArray()
            upload(listOf { Picked(textFileName(what.text), bytes.size.toLong()) { bytes.inputStream() } })
        }
        shared = listOfNotNull(shared?.ifEmpty { null }, what.text.takeIf { it.isNotEmpty() && !long }).joinToString("\n\n")
    }

    private fun upload(files: List<() -> Picked>) {
        if (files.isEmpty()) return
        val asked = server ?: run {
            waiting += files
            return
        }
        val client = client(asked)
        val user = user
        for (file in files) {
            val upload = Upload()
            uploads += upload
            uploader.execute { send(client, user, file, upload) }
        }
        listener?.uploadsChanged()
    }

    private fun send(client: Client, user: String, open: () -> Picked, upload: Upload) {
        fun show(change: Upload.() -> Unit) = main.post {
            if (upload in uploads) {
                upload.change()
                listener?.uploadsChanged()
            }
        }
        if (upload.call.cancelled) return
        val file = open()
        show {
            image = isPhoto(file.name)
            text = "Надсилаю «${file.name}»…"
        }
        val result = runCatching {
            if ((file.size ?: 0) > Client.MAX_FILE) throw ServerError(Client.TOO_BIG)
            var shown = -1L
            file.open().use { input ->
                client.upload(user, file.name, input, upload.call) { sent ->
                    val percent = file.size?.takeIf { it > 0 }?.let { (sent * 100 / it).coerceAtMost(100) }
                    val step = percent ?: (sent / (1024 * 1024))
                    if (step != shown) {
                        shown = step
                        show { text = "Надсилаю «${file.name}»: " + (percent?.let { "$it%" } ?: fileSize(sent)) }
                    }
                }
            }
        }
        show {
            running = false
            result.onSuccess {
                if (isPhoto(it)) photo = it
                text = if (photo != null) "📷 $it піде з наступним повідомленням" else "Додано файл «$it». Запитайте про нього, назвавши файл."
            }.onFailure {
                error = true
                val why = if (it is ServerError || it is ConnectionLost || it is Unreachable) it.message else "файл не відкривається"
                text = "Не вдалося додати «${file.name}»: $why"
                noticeCode(it)
            }
        }
    }

    /** Прибирає рядок про файл; якщо файл ще надсилається, зупиняє це. */
    fun dismiss(upload: Upload) {
        uploads -= upload
        network.execute(upload.call::cancel)
        listener?.uploadsChanged()
    }

    fun files(done: (Result<List<JSONObject>>) -> Unit) {
        val client = current()
        val user = user
        background({ client.files(user) }, done)
    }

    fun removeFile(name: String, done: (Result<JSONObject>) -> Unit) {
        val client = current()
        val user = user
        background({ client.removeFile(user, name) }, done)
    }

    // ---------- Можливості сервера ----------

    val webAvailable get() = info?.optBoolean("web_available") == true

    /** id → назва для списку вибору. */
    fun modelNames(): List<Pair<String, String>> {
        val roles = models?.optJSONObject("roles")
        val names = models?.optJSONArray("models")?.objects().orEmpty()
            .filter { it.optString("kind") == "hf" }.map { it.optString("name") } +
            listOfNotNull(roles?.text("chat"), roles?.text("code"))
        return listOf("auto" to "Авто", BUILTIN to "Гібрид Kerno") +
            names.filter { it != BUILTIN }.distinct().map { it to it }
    }

    companion object {
        const val BUILTIN = "(вбудована)"
        /** Стільки фото сервер приймає в одному повідомленні. */
        const val MAX_PHOTOS = 4
        private const val GIVE_UP = 10 * 60_000L

        /** Стільки символів сервер приймає в одному повідомленні. */
        const val MAX_MESSAGE = 4000
    }
}
