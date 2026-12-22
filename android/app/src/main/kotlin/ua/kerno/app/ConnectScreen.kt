package ua.kerno.app

import android.text.InputType
import android.view.View
import android.view.inputmethod.EditorInfo
import android.widget.LinearLayout
import android.widget.ProgressBar
import android.widget.ScrollView

/** Пошук комп'ютера з Kerno в мережі телефона або підключення за адресою. */
class ConnectScreen(activity: MainActivity, private val auto: Boolean = false) : Screen(activity) {
    private val list: LinearLayout = activity.column()
    private val state = activity.label("", 15, R.color.muted)
    private val spinner = ProgressBar(activity).apply { visibility = View.GONE }
    private val refresh = activity.iconButton(R.drawable.ic_refresh, "Шукати знову") { scan() }
    private val address = activity.field("192.168.43.10:8080").apply {
        inputType = InputType.TYPE_CLASS_TEXT or InputType.TYPE_TEXT_VARIATION_URI
        imeOptions = EditorInfo.IME_ACTION_GO
        setOnEditorActionListener { _, _, _ -> connectTyped(); true }
        contentDescription = "Адреса комп'ютера"
    }
    private val error = activity.label("", 14, R.color.error).apply { visibility = View.GONE }
    private val connect = activity.button("Підключитися", primary = true) { connectTyped() }
    private val found = LinkedHashMap<String, Hello>()
    private var scanning = 0
    private var started = false
    private var busy = false
    /** Підмережі, які вже обійдено; про ввімкнену точку доступу система додаткам не повідомляє. */
    private var scanned = emptySet<String>()
    private val watch = object : Runnable {
        override fun run() {
            if (!busy && refresh.isEnabled && hub.lan.networks() != scanned) scan()
            view.postDelayed(this, 3_000)
        }
    }

    override val view: View = ScrollView(activity).apply {
        isFillViewport = true
        addView(activity.column {
            val pad = context.dp(20)
            setPadding(pad, context.dp(28), pad, pad)
            put(context.label("Kerno", 30, bold = true))
            put(context.label("Підключіть телефон до Kerno на комп'ютері в тій самій мережі або на сервері в інтернеті.", 16, R.color.muted), top = 4)

            put(context.row {
                put(context.heading("Комп'ютери поруч"), 0, weight = 1f)
                put(spinner, context.dp(24), context.dp(24))
                put(refresh, context.dp(48), context.dp(48), start = 4)
            }, top = 24)
            put(state)
            put(list, top = 4)

            put(context.heading("За адресою"), top = 28)
            put(context.label("У локальній мережі або сервер в інтернеті, наприклад kerno.example.com.", 15, R.color.muted), top = 6)
            put(address, top = 10)
            put(error, top = 6)
            put(connect, top = 10)

            put(context.heading("Комп'ютера немає поруч?"), top = 32)
            put(context.label("Подивіться чат і агента на заготовлених відповідях.", 15, R.color.muted), top = 6)
            put(context.button("Відкрити демо") { connectTo(Demo.BASE, Demo.NAME, null) }, top = 10)

            put(context.heading("Якщо телефон роздає інтернет"), top = 32)
            put(context.label(
                "1. Увімкніть на телефоні точку доступу.\n" +
                    "2. Підключіть до неї комп'ютер.\n" +
                    "3. Запустіть на комп'ютері Kerno з доступом із мережі:", 15, R.color.muted), top = 6)
            put(context.label("kerno --lan", 15, mono = true).apply {
                setPadding(context.dp(14), context.dp(12), context.dp(14), context.dp(12))
                background = context.shape(R.color.raised, 10)
                setTextIsSelectable(true)
            }, top = 8)
            put(context.label("Kerno покаже адресу й код доступу. Комп'ютер з'явиться у списку вгорі.", 15, R.color.muted), top = 8)
        })
    }

    override fun shown() {
        view.postDelayed(watch, 3_000)
        if (started) {
            if (!busy) scan()
            return
        }
        started = true
        hub.last?.let { address.setText(it.base.removePrefix("http://")) }
        val last = hub.last
        if (auto && last != null) {
            state.text = "Підключаюся до ${last.name}…"
            setBusy(true)
            hub.connect(last.base, null, last.remote) { result ->
                setBusy(false)
                result.onSuccess { opened() }.onFailure { e ->
                    if (needsCode(e)) activity.askCode(last.base, last.name, e.message) { opened() }
                    // IP комп'ютера міг змінитися, тож шукаємо його за іменем.
                    scan("Комп'ютер «${last.name}» не відповідає за старою адресою. ")
                }
            }
        } else {
            scan()
        }
    }

    override fun hidden() {
        scanning++
        view.removeCallbacks(watch)
    }

    private fun needsCode(e: Throwable) = e is ServerError && (e.code == 401 || e.code == 429)

    private fun opened() {
        if (!activity.openShared()) activity.show(ChatsScreen(activity))
    }

    private fun setBusy(value: Boolean) {
        busy = value
        connect.isEnabled = !value
        connect.alpha = if (value) 0.5f else 1f
        spinner.visibility = if (value) View.VISIBLE else View.GONE
    }

    private fun scan(prefix: String = "") {
        scanned = hub.lan.networks()
        if (scanned.isEmpty()) {
            list.removeAllViews()
            state.text = prefix + "Телефон не в локальній мережі. Підключіться до Wi-Fi або увімкніть точку доступу."
            return
        }
        val id = ++scanning
        found.clear()
        list.removeAllViews()
        refresh.isEnabled = false
        spinner.visibility = View.VISIBLE
        state.text = prefix + "Шукаю в мережі телефона…"
        val ports = setOfNotNull(DEFAULT_PORT, hub.last?.base?.takeIf { it.startsWith("http://") }?.let { java.net.URL(it).port.takeIf { p -> p > 0 } })
        hub.background({
            hub.lan.scan(ports) { hello -> activity.runOnUiThread { if (id == scanning) add(hello) } }
        }) {
            refresh.isEnabled = true
            if (id == scanning) {
                if (!busy) spinner.visibility = View.GONE
                state.text = if (found.isEmpty()) {
                    prefix + "Kerno не знайдено. Перевірте, що комп'ютер у цій мережі, а сервер запущено з --lan."
                } else ""
            }
        }
    }

    private fun add(hello: Hello) {
        if (found.put(hello.base, hello) != null) return
        val context = activity
        list.put(context.row {
            setPadding(context.dp(16), context.dp(12), context.dp(16), context.dp(12))
            minimumHeight = context.dp(64)
            background = context.pressable(context.shape(R.color.surface, 14, R.color.line), 14)
            put(android.widget.ImageView(context).apply {
                setImageResource(R.drawable.ic_computer)
                imageTintList = android.content.res.ColorStateList.valueOf(context.getColor(R.color.accent))
            }, context.dp(28), context.dp(28))
            put(context.column {
                put(context.label(hello.name, 17, bold = true))
                put(context.label(hello.base.removePrefix("http://"), 14, R.color.muted))
            }, 0, weight = 1f, start = 14)
            asButton()
            setOnClickListener { connectTo(hello.base, hello.name, null) }
        }, top = 8)
    }

    private fun connectTyped() {
        val parsed = runCatching { Address.parse(address.text.toString()) }
            .onFailure { showError(it.message) }.getOrNull() ?: return
        connectTo(parsed.base, parsed.base.substringAfter("://"), parsed.token)
    }

    private fun connectTo(base: String, name: String, code: String?) {
        if (busy) return
        showError(null)
        setBusy(true)
        hub.connect(base, code) { result ->
            setBusy(false)
            result.onSuccess { opened() }.onFailure { e ->
                if (needsCode(e)) activity.askCode(base, name, e.message) { opened() } else showError(e.message)
            }
        }
    }

    private fun showError(text: String?) {
        error.text = text.orEmpty()
        error.visibility = if (text == null) View.GONE else View.VISIBLE
    }
}
