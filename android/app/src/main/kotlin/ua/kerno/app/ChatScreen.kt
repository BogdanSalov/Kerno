package ua.kerno.app

import android.content.res.ColorStateList
import android.text.Editable
import android.text.InputType
import android.text.TextUtils
import android.text.TextWatcher
import android.view.Gravity
import android.view.View
import android.view.inputmethod.InputMethodManager
import android.widget.HorizontalScrollView
import android.widget.LinearLayout
import android.widget.PopupMenu
import android.widget.ScrollView
import android.widget.TextView

class ChatScreen(activity: MainActivity, val chat: Chat) : Screen(activity), Dictation.Listener {
    private val title = activity.label("", 17, bold = true).apply {
        maxLines = 1
        ellipsize = TextUtils.TruncateAt.END
    }
    private val log: LinearLayout = activity.column { setPadding(context.dp(12), context.dp(4), context.dp(12), context.dp(12)) }
    private val scroll = ScrollView(activity).apply { addView(log) }
    private val chips = activity.row { setPadding(context.dp(12), context.dp(6), context.dp(12), context.dp(2)) }
    private val uploads = activity.column { setPadding(context.dp(16), 0, context.dp(8), 0) }
    private val input = activity.field("", chat.draft).apply {
        inputType = InputType.TYPE_CLASS_TEXT or InputType.TYPE_TEXT_FLAG_CAP_SENTENCES or InputType.TYPE_TEXT_FLAG_MULTI_LINE
        maxLines = 6
    }
    private val action = activity.iconButton(R.drawable.ic_send, "Надіслати", R.color.on_accent, R.color.accent) { act() }
    private val dictation = Dictation(activity, this)
    private val mic = activity.iconButton(R.drawable.ic_mic, "Диктувати") { dictation.toggle() }
    private val listening = activity.label("", 14, R.color.muted).apply {
        setPadding(context.dp(16), context.dp(4), context.dp(16), 0)
        visibility = View.GONE
        keepScreenOn = true
        accessibilityLiveRegion = View.ACCESSIBILITY_LIVE_REGION_POLITE
    }

    /** Текст до і після місця, куди диктують. */
    private var spokenAt = "" to ""
    private var dictating = false
    private var liveView: MessageView? = null

    /** Повідомлення, яке виправляють, і чернетка, що була в полі вводу до цього. */
    private var editing: Pair<Message, String>? = null
    private val editNote = activity.label("", 14, R.color.warn)
    private val editBar = activity.row {
        setPadding(context.dp(16), 0, context.dp(8), 0)
        visibility = View.GONE
        put(editNote, 0, weight = 1f)
        put(context.closeButton("Не виправляти") { stopEditing() }, WRAP)
    }
    private var shownMessages = PAGE

    override val back = { activity.show(ChatsScreen(activity)) }

    override val view: View = activity.column {
        put(context.topBar(title, back, context.iconButton(R.drawable.ic_more, "Меню чату", click = ::menu)))
        if (hub.demo) put(context.label("Демо: відповіді заготовлені, модель не працює", 13, R.color.warn).apply {
            gravity = Gravity.CENTER
            setPadding(context.dp(12), context.dp(6), context.dp(12), context.dp(6))
            setBackgroundColor(context.getColor(R.color.warn_bg))
        })
        put(scroll, height = 0, weight = 1f)
        // Багато файлів прокручуються, а не витісняють поле вводу.
        put(object : ScrollView(context) {
            override fun onMeasure(width: Int, height: Int) =
                super.onMeasure(width, MeasureSpec.makeMeasureSpec(context.dp(180), MeasureSpec.AT_MOST))
        }.apply { addView(uploads) })
        put(HorizontalScrollView(context).apply {
            isHorizontalScrollBarEnabled = false
            addView(chips)
        })
        put(listening)
        put(editBar)
        put(context.row {
            gravity = Gravity.BOTTOM
            setPadding(context.dp(4), context.dp(4), context.dp(12), context.dp(10))
            put(context.iconButton(R.drawable.ic_attach, "Додати файли") { activity.pickFiles() }, context.dp(48), context.dp(48))
            put(input, 0, weight = 1f)
            put(mic, context.dp(48), context.dp(48))
            put(action, context.dp(48), context.dp(48))
        })
    }

    init {
        // Правка руками важливіша за диктування: інакше наступні слова затерли б її.
        input.addTextChangedListener(object : TextWatcher {
            override fun afterTextChanged(s: Editable) { if (!dictating) dictation.cancel() }
            override fun beforeTextChanged(s: CharSequence, start: Int, count: Int, after: Int) {}
            override fun onTextChanged(s: CharSequence, start: Int, before: Int, count: Int) {}
        })
    }

    override fun shown() {
        hub.notices.hide(chat)
        render(true)
        options()
        uploadsChanged()
    }

    override fun hidden() {
        dictation.cancel()
        chat.draft = editing?.second ?: input.text.toString()
    }

    /** Додає до чернетки текст з іншого додатка. */
    fun add(text: String) {
        if (text.isEmpty()) return
        val draft = input.text.toString().trimEnd()
        input.setText(if (draft.isEmpty()) text else "$draft\n\n$text")
        input.setSelection(input.length())
        chat.draft = input.text.toString()
        hub.save()
    }

    override fun heard(text: String, final: Boolean) {
        val (before, after) = joinSpoken(spokenAt.first, text, spokenAt.second)
        dictating = true
        input.setText(before + after)
        dictating = false
        input.setSelection(before.length)
        if (final) spokenAt = before to after
    }

    override fun dictationChanged() {
        val on = dictation.active
        if (on) {
            val cursor = input.selectionEnd.coerceAtLeast(0)
            spokenAt = input.text.substring(0, cursor) to input.text.substring(cursor)
        }
        mic.imageTintList = ColorStateList.valueOf(activity.getColor(if (on) R.color.error else R.color.text))
        mic.contentDescription = if (on) "Закінчити диктування" else "Диктувати"
        mic.tooltipText = mic.contentDescription
        listening.text = if (dictation.online) "Слухаю. Звук отримує служба розпізнавання в інтернеті" else "Слухаю. Звук лишається на телефоні"
        listening.visibility = if (on) View.VISIBLE else View.GONE
    }

    override fun infoChanged() = options()

    override fun uploadsChanged() {
        uploads.removeAllViews()
        for (upload in hub.uploads) uploads.put(activity.row {
            put(context.label(upload.text, 14, if (upload.error) R.color.error else R.color.muted), 0, weight = 1f)
            put(context.closeButton(if (upload.running || upload.photo != null) "Не надсилати" else "Сховати") { hub.dismiss(upload) }, WRAP)
        })
    }

    override fun chatChanged(chat: Chat) {
        if (chat === this.chat) render(atEnd())
    }

    override fun progress(chat: Chat, message: Message) {
        val live = liveView?.takeIf { chat === this.chat && it.message === message } ?: return
        val follow = atEnd()
        live.progress()
        if (follow) toEnd()
    }

    private fun edit(message: Message) {
        if (chat.busy) return
        dictation.cancel()
        editing = message to (editing?.second ?: input.text.toString())
        val after = chat.messages.drop(chat.messages.indexOf(message) + 1)
        editNote.text = (if (after.any { it.mine }) "Виправляєте повідомлення: відповідь і вся розмова після нього зникнуть."
        else "Виправляєте повідомлення: відповідь на нього зміниться.") + if (after.any { it.changed.length() > 0 }) " Зміни у файлах лишаться." else ""
        editBar.visibility = View.VISIBLE
        input.setText(message.text)
        input.setSelection(input.length())
        input.requestFocus()
        activity.getSystemService(InputMethodManager::class.java).showSoftInput(input, 0)
    }

    /** Повертає в поле вводу чернетку. */
    private fun stopEditing() {
        val (_, draft) = editing ?: return
        dictation.cancel()
        editing = null
        editBar.visibility = View.GONE
        input.setText(draft)
        input.setSelection(input.length())
    }

    private fun atEnd() = log.height - scroll.height - scroll.scrollY < activity.dp(80)

    private fun toEnd() { scroll.post { scroll.scrollTo(0, log.height) } }

    private fun render(follow: Boolean) {
        title.text = chat.title
        log.removeAllViews()
        liveView = null
        val hidden = (chat.messages.size - shownMessages).coerceAtLeast(0)
        if (hidden > 0) log.put(activity.button("Показати раніші ($hidden)") {
            shownMessages += PAGE
            render(false)
        }, top = 8)
        if (chat.messages.isEmpty()) log.put(activity.label(empty(), 16, R.color.muted).apply {
            setPadding(context.dp(8), context.dp(24), context.dp(8), 0)
        })
        for (message in chat.messages.drop(hidden)) {
            val v = MessageView(activity, chat, message, message === chat.messages.last(), ::edit)
            if (message.live) liveView = v
            log.put(v.view, top = 12)
        }
        val busy = chat.busy
        action.setImageResource(if (busy) R.drawable.ic_stop else R.drawable.ic_send)
        action.contentDescription = if (busy) "Зупинити" else "Надіслати"
        action.tooltipText = action.contentDescription
        if (follow) toEnd()
    }

    private fun empty() =
        "Напишіть запитання або завдання: Kerno сам вирішить, чи досить відповіді, чи треба попрацювати з файлами, задачами або пошуком. Перед змінами у файлах він питає дозволу."

    private fun act() {
        val last = chat.messages.lastOrNull()
        if (last?.live == true) {
            hub.stop(chat, last, activity::toast)
            return
        }
        dictation.cancel()
        if (hub.photosOnTheWay) {
            activity.toast("Фото ще надсилається на комп'ютер")
            return
        }
        val text = input.text.toString().trim().ifEmpty { if (hub.hasPhotos) "Що на фото?" else return }
        if (text.length > Hub.MAX_MESSAGE) {
            activity.toast("Сервер приймає до ${Hub.MAX_MESSAGE} символів, а тут ${text.length}")
            return
        }
        val edited = editing?.first
        stopEditing()
        if (edited != null) hub.edit(chat, edited, text)
        else {
            input.setText("")
            hub.send(chat, text, hub.takePhotos())
        }
        toEnd()
        activity.askNotifications()
    }

    // ---------- Налаштування чату ----------

    private fun options() {
        chips.removeAllViews()
        chip("Інтернет", chat.web && hub.webAvailable, hub.webAvailable, "Пошук в інтернеті вимкнено на сервері: запустіть його з --web") { chat.web = !chat.web }
        val models = hub.modelNames()
        val model = models.firstOrNull { it.first == chat.model }?.second ?: chat.model
        pick("Модель: $model") { activity.choose("Модель", models, chat.model) { chat.model = it; optionsChanged() } }
        pick("Проєкт: " + chat.project.ifEmpty { "немає" }) { chooseProject() }
        input.hint = "Запитання або завдання…"
    }

    private fun optionsChanged() {
        hub.save()
        options()
    }

    private fun chipView(text: String, on: Boolean): TextView = activity.label(text, 14, if (on) R.color.on_accent else R.color.text).apply {
        gravity = Gravity.CENTER
        minHeight = context.dp(40)
        maxWidth = context.dp(240)
        maxLines = 1
        ellipsize = TextUtils.TruncateAt.END
        setPadding(context.dp(14), context.dp(6), context.dp(14), context.dp(6))
        background = context.pressable(if (on) context.shape(R.color.accent, 20) else context.shape(R.color.surface, 20, R.color.line), 20)
        asButton()
    }

    private fun chip(text: String, on: Boolean, available: Boolean, why: String, toggle: () -> Unit) {
        chips.put(chipView(text, on).apply {
            alpha = if (available) 1f else 0.5f
            isSelected = on
            setOnClickListener {
                if (available) {
                    toggle()
                    optionsChanged()
                } else context.toast(why)
            }
        }, WRAP, start = if (chips.childCount == 0) 0 else 8)
    }

    private fun pick(text: String, click: () -> Unit) {
        chips.put(chipView("$text ▾", false).apply { setOnClickListener { click() } }, WRAP, start = 8)
    }

    /** Проєкт вибирають за назвою: де він лежить на комп'ютері, знає сервер. */
    private fun chooseProject() {
        val client = hub.client(hub.server ?: return)
        hub.background({ client.projects() }) { result ->
            result.onSuccess { found ->
                val known = if (chat.workspace.isEmpty() || found.any { it.workspace == chat.workspace }) found else found + Project(chat.workspace, chat.project)
                val update = known.filter { it.github && it.workspace == chat.workspace }.map { UPDATE_PROJECT to "Оновити «${it.name}» з GitHub" }
                activity.choose("Проєкт", listOf("" to "Без проєкту") + known.map { it.workspace to it.name } + update + (NEW_PROJECT to "+ Новий проєкт…"), chat.workspace) {
                    when (it) {
                        NEW_PROJECT -> newProject()
                        UPDATE_PROJECT -> updateProject()
                        else -> setProject(it)
                    }
                }
            }.onFailure { activity.toast(it.message.orEmpty()) }
        }
    }

    private fun updateProject() {
        val client = hub.client(hub.server ?: return)
        val workspace = chat.workspace
        activity.toast("Звертаюся до GitHub…")
        hub.background({ client.updateProject(workspace) }) { result ->
            activity.toast(result.getOrElse { "Не вдалося оновити проєкт: " + it.message.orEmpty() })
        }
    }

    private fun newProject(typed: String = "") {
        val name = activity.field("Назва або посилання на GitHub", typed).apply {
            inputType = InputType.TYPE_CLASS_TEXT or InputType.TYPE_TEXT_FLAG_CAP_SENTENCES
        }
        activity.dialog("Новий проєкт", name, "Створити") {
            val text = name.text.toString()
            val client = hub.client(hub.server ?: return@dialog)
            if ("github.com/" in text) activity.toast("Завантажую репозиторій…")
            hub.background({ client.createProject(text) }) { result ->
                result.onSuccess {
                    setProject(it.optString("workspace"))
                    activity.toast(it.text("message") ?: "Проєкт створено")
                }.onFailure {
                    activity.toast(it.message.orEmpty())
                    newProject(text)
                }
            }
        }
        name.requestFocus()
    }

    private fun setProject(workspace: String) {
        chat.workspace = workspace
        optionsChanged()
    }

    private fun menu(anchor: View) {
        PopupMenu(activity, anchor).apply {
            menu.add("Перейменувати").setOnMenuItemClickListener { renameChat(activity, chat) { title.text = chat.title }; true }
            menu.add("Файли").setOnMenuItemClickListener { showFiles(activity); true }
            if (hub.speechOnline) menu.add("Не надсилати звук в інтернет").setOnMenuItemClickListener {
                dictation.cancel()
                hub.speechOnline = false
                activity.toast("Перед диктуванням через інтернет Kerno знову спитає дозволу")
                true
            }
            menu.add("Завершити сесію").setOnMenuItemClickListener { endSession(); true }
            menu.add("Видалити").setOnMenuItemClickListener { deleteChat(activity, chat, back); true }
        }.show()
    }

    private fun endSession() {
        activity.dialog("Завершити сесію?", activity.label("Kerno перенесе важливе в довготривалу пам'ять і забуде хід цієї розмови. Текст чату лишиться на телефоні.", 15, R.color.muted), "Завершити") {
            hub.endSession(chat) { result ->
                result.onSuccess { r ->
                    activity.toast("Сесію завершено. Фактів у пам'яті: ${r.optJSONObject("consolidation")?.optInt("total") ?: 0}")
                }.onFailure { activity.toast(it.message.orEmpty()) }
            }
        }
    }

    private companion object {
        const val PAGE = 40
        const val NEW_PROJECT = "+"
        const val UPDATE_PROJECT = "+github"
    }
}
