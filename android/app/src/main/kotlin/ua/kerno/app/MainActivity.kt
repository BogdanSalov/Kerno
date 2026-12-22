package ua.kerno.app

import android.annotation.SuppressLint
import android.app.Activity
import android.content.ActivityNotFoundException
import android.content.Intent
import android.content.pm.PackageManager
import android.graphics.Insets
import android.net.ConnectivityManager
import android.net.Network
import android.os.Build
import android.os.Bundle
import android.view.View
import android.view.WindowInsets
import android.view.WindowInsetsController
import android.view.inputmethod.InputMethodManager
import android.widget.FrameLayout
import android.window.OnBackInvokedCallback
import android.window.OnBackInvokedDispatcher

/** Екран додатка: підключення, список чатів або чат. */
abstract class Screen(val activity: MainActivity) {
    val hub: Hub get() = activity.hub
    abstract val view: View

    /** Куди веде «Назад»; null — вийти з додатка. */
    open val back: (() -> Unit)? = null
    open fun chatChanged(chat: Chat) {}
    open fun progress(chat: Chat, message: Message) {}
    open fun infoChanged() {}
    open fun uploadsChanged() {}
    open fun shown() {}
    open fun hidden() {}
}

class MainActivity : Activity(), Hub.Listener {
    val hub: Hub get() = (application as App).hub
    private lateinit var root: FrameLayout
    private var screen: Screen? = null
    private var backCallback: OnBackInvokedCallback? = null
    private var codeDialog = false

    private val networkCallback = object : ConnectivityManager.NetworkCallback() {
        override fun onAvailable(network: Network) = runOnUiThread { hub.retryNow() }
    }

    override fun onCreate(state: Bundle?) {
        super.onCreate(state)
        root = FrameLayout(this)
        root.setBackgroundColor(getColor(R.color.bg))
        // Починаючи з targetSdk 35 вікно займає весь екран, тож відступи від панелей і клавіатури задає додаток.
        root.setOnApplyWindowInsetsListener { view, insets ->
            if (Build.VERSION.SDK_INT >= 30) {
                val i: Insets = insets.getInsets(
                    WindowInsets.Type.systemBars() or WindowInsets.Type.displayCutout() or WindowInsets.Type.ime()
                )
                view.setPadding(i.left, i.top, i.right, i.bottom)
                WindowInsets.CONSUMED
            } else {
                @Suppress("DEPRECATION")
                view.setPadding(
                    insets.systemWindowInsetLeft, insets.systemWindowInsetTop,
                    insets.systemWindowInsetRight, insets.systemWindowInsetBottom,
                )
                @Suppress("DEPRECATION")
                insets.consumeSystemWindowInsets()
            }
        }
        setContentView(root)
        if (Build.VERSION.SDK_INT >= 30) {
            val light = WindowInsetsController.APPEARANCE_LIGHT_STATUS_BARS or WindowInsetsController.APPEARANCE_LIGHT_NAVIGATION_BARS
            window.insetsController?.setSystemBarsAppearance(if (resources.getBoolean(R.bool.light)) light else 0, light)
        }
        val chat = state?.getString("chat")?.let { id -> hub.chats.firstOrNull { it.id == id } }
        when {
            hub.server == null -> show(ConnectScreen(this, auto = true))
            chat != null -> show(ChatScreen(this, chat))
            else -> show(ChatsScreen(this))
        }
        if (state == null) receive(intent)
    }

    override fun onNewIntent(intent: Intent) {
        super.onNewIntent(intent)
        receive(intent)
    }

    private fun receive(intent: Intent) {
        hub.receive(shared(intent) ?: return)
        if (!openShared()) toast("Додам у чат, щойно Kerno підключиться до комп'ютера")
    }

    /** Показує отримане через «Поділитися» у відкритому чаті або в новому. Надсилає запит сам користувач. */
    fun openShared(): Boolean {
        if (hub.server == null) return false
        val text = hub.shared ?: return false
        hub.shared = null
        val chat = screen as? ChatScreen ?: ChatScreen(this, hub.newChat()).also(::show)
        chat.add(text)
        return true
    }

    override fun onSaveInstanceState(out: Bundle) {
        super.onSaveInstanceState(out)
        (screen as? ChatScreen)?.let { out.putString("chat", it.chat.id) }
    }

    override fun onStart() {
        super.onStart()
        hub.listener = this
        hub.retryNow()
        hub.refresh()
        getSystemService(ConnectivityManager::class.java).registerDefaultNetworkCallback(networkCallback)
        screen?.shown()
    }

    override fun onStop() {
        getSystemService(ConnectivityManager::class.java).unregisterNetworkCallback(networkCallback)
        screen?.hidden()
        if (hub.listener === this) hub.listener = null
        hub.save()
        super.onStop()
    }

    fun show(next: Screen) {
        screen?.hidden()
        currentFocus?.let { getSystemService(InputMethodManager::class.java).hideSoftInputFromWindow(it.windowToken, 0) }
        screen = next
        root.removeAllViews()
        root.addView(next.view, FrameLayout.LayoutParams(MATCH, MATCH))
        if (hub.listener === this) next.shown()
        if (Build.VERSION.SDK_INT >= 33) {
            // Без зареєстрованого обробника система сама показує анімацію виходу.
            backCallback?.let(onBackInvokedDispatcher::unregisterOnBackInvokedCallback)
            backCallback = next.back?.let { back ->
                OnBackInvokedCallback { back() }.also {
                    onBackInvokedDispatcher.registerOnBackInvokedCallback(OnBackInvokedDispatcher.PRIORITY_DEFAULT, it)
                }
            }
        }
    }

    /** Android 12 і старіші; у новіших працює [backCallback]. */
    @Deprecated("Deprecated in Java")
    @SuppressLint("GestureBackNavigation")
    override fun onBackPressed() {
        screen?.back?.invoke() ?: @Suppress("DEPRECATION") super.onBackPressed()
    }

    override fun chatChanged(chat: Chat) { screen?.chatChanged(chat) }
    override fun progress(chat: Chat, message: Message) { screen?.progress(chat, message) }
    override fun infoChanged() { screen?.infoChanged() }
    override fun uploadsChanged() { screen?.uploadsChanged() }

    /** Системне вікно вибору. Дозвіл на сховище не потрібен: додаток бачить лише вибрані файли. */
    fun pickFiles() {
        val intent = Intent(Intent.ACTION_OPEN_DOCUMENT).addCategory(Intent.CATEGORY_OPENABLE).setType("*/*")
            .putExtra(Intent.EXTRA_ALLOW_MULTIPLE, true)
        try {
            @Suppress("DEPRECATION")
            startActivityForResult(intent, PICK_FILES)
        } catch (e: ActivityNotFoundException) {
            toast("На телефоні немає програми для вибору файлів")
        }
    }

    @Deprecated("Deprecated in Java")
    override fun onActivityResult(request: Int, result: Int, data: Intent?) {
        if (request != PICK_FILES || result != RESULT_OK || data == null) return
        val several = data.clipData?.let { clip -> (0 until clip.itemCount).mapNotNull { clip.getItemAt(it).uri } }
        hub.sendFiles(several ?: listOfNotNull(data.data))
    }

    private var permitted: (() -> Unit)? = null
    private var refused: (() -> Unit)? = null

    fun withPermission(name: String, no: () -> Unit, yes: () -> Unit) {
        if (checkSelfPermission(name) == PackageManager.PERMISSION_GRANTED) return yes()
        permitted = yes
        refused = no
        requestPermissions(arrayOf(name), ASK_PERMISSION)
    }

    override fun onRequestPermissionsResult(request: Int, names: Array<out String>, results: IntArray) {
        super.onRequestPermissionsResult(request, names, results)
        // Порожня відповідь — запит перервано, а не відхилено.
        if (request != ASK_PERMISSION || results.isEmpty()) return
        val next = if (results[0] == PackageManager.PERMISSION_GRANTED) permitted else refused
        permitted = null
        refused = null
        next?.invoke()
    }

    /** Власник міг змінити код на комп'ютері. */
    override fun codeRejected(error: String) {
        val server = hub.server ?: return
        askCode(server.base, server.name, error) { hub.refresh() }
    }

    fun askCode(base: String, name: String, error: String?, connected: () -> Unit) {
        if (codeDialog || isFinishing) return
        codeDialog = true
        val input = field("XXXX-XXXX").apply {
            inputType = android.text.InputType.TYPE_CLASS_TEXT or android.text.InputType.TYPE_TEXT_FLAG_CAP_CHARACTERS or
                android.text.InputType.TYPE_TEXT_FLAG_NO_SUGGESTIONS
            typeface = android.graphics.Typeface.MONOSPACE
        }
        val content = column {
            put(label("Код доступу показує Kerno на комп'ютері «$name» поруч з адресою.", 15, R.color.muted))
            put(input, top = 12)
            if (!error.isNullOrEmpty()) put(label(error, 14, R.color.error), top = 8)
        }
        dialog("Код доступу", content, "Підключитися") {
            val code = input.text.toString()
            hub.connect(base, code) { result ->
                result.onSuccess { connected() }.onFailure { e ->
                    if (e is ServerError && (e.code == 401 || e.code == 429)) askCode(base, name, e.message, connected)
                    else toast(e.message.orEmpty())
                }
            }
        }.setOnDismissListener { codeDialog = false }
        input.requestFocus()
    }

    private companion object {
        const val PICK_FILES = 1
        const val ASK_PERMISSION = 2
    }
}
