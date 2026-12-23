package ua.kerno.app

import android.app.AlertDialog
import android.text.TextUtils
import android.text.format.DateUtils
import android.view.Gravity
import android.view.View
import android.widget.LinearLayout
import android.widget.PopupMenu
import android.widget.ScrollView

/** Чати з підключеним комп'ютером. */
class ChatsScreen(activity: MainActivity) : Screen(activity) {
    private val list: LinearLayout = activity.column { setPadding(context.dp(16), context.dp(4), context.dp(16), context.dp(16)) }

    override val view: View = activity.column {
        val server = hub.server
        val title = context.column {
            put(context.label(server?.name.orEmpty(), 20, bold = true).apply {
                maxLines = 1
                ellipsize = TextUtils.TruncateAt.END
            })
            put(context.label(if (hub.demo) "Заготовлені відповіді, без моделі" else server?.base?.substringAfter("://").orEmpty(), 13, R.color.muted))
        }
        put(context.topBar(title, null, context.iconButton(R.drawable.ic_more, "Меню", click = ::menu)))
        put(ScrollView(context).apply { addView(list) }, height = 0, weight = 1f)
        put(context.row {
            gravity = Gravity.CENTER
            setPadding(context.dp(16), context.dp(8), context.dp(16), context.dp(12))
            put(context.button("Новий чат", primary = true) { open(hub.newChat()) })
        })
    }

    override fun shown() = render()
    override fun chatChanged(chat: Chat) = render()

    private fun open(chat: Chat) = activity.show(ChatScreen(activity, chat))

    private fun render() {
        list.removeAllViews()
        val chats = hub.serverChats()
        if (chats.isEmpty()) {
            list.put(activity.label(if (hub.demo) "Почніть чат, щоб подивитися, як працює додаток. Комп'ютер для цього не потрібен."
                else "Тут будуть ваші чати. Почніть перший: Kerno відповідатиме з комп'ютера.", 16, R.color.muted).apply {
                setPadding(context.dp(4), context.dp(24), context.dp(4), 0)
            })
        }
        for (chat in chats) list.put(item(chat), top = 8)
    }

    private fun item(chat: Chat) = activity.column {
        setPadding(context.dp(16), context.dp(12), context.dp(16), context.dp(12))
        minimumHeight = context.dp(64)
        background = context.pressable(context.shape(R.color.surface, 14, R.color.line), 14)
        val last = chat.messages.lastOrNull()
        val waiting = last?.pending != null && last.live.not()
        put(context.row {
            put(context.label(chat.title, 16, bold = true).apply {
                maxLines = 1
                ellipsize = TextUtils.TruncateAt.END
            }, 0, weight = 1f)
            put(context.label(DateUtils.getRelativeTimeSpanString(chat.updated, System.currentTimeMillis(), DateUtils.MINUTE_IN_MILLIS, DateUtils.FORMAT_ABBREV_RELATIVE), 12, R.color.muted), WRAP, start = 8)
        })
        val (text, color) = when {
            chat.busy -> (if (last?.agent == true) "Агент працює…" else "Відповідає…") to R.color.accent
            waiting -> "Чекає вашого підтвердження" to R.color.warn
            last?.error != null -> last.error.orEmpty() to R.color.error
            else -> (last?.text?.replace('\n', ' ')?.trim().orEmpty().ifEmpty { "Повідомлень ще немає" }) to R.color.muted
        }
        put(context.label(text, 14, color).apply {
            maxLines = 1
            ellipsize = TextUtils.TruncateAt.END
        }, top = 2)
        asButton()
        setOnClickListener { open(chat) }
        setOnLongClickListener { actions(chat); true }
    }

    private fun actions(chat: Chat) {
        AlertDialog.Builder(activity).setTitle(chat.title)
            .setItems(arrayOf("Перейменувати", "Видалити")) { _, i -> if (i == 0) renameChat(activity, chat) { render() } else deleteChat(activity, chat) { render() } }
            .show()
    }

    private fun menu(anchor: View) {
        PopupMenu(activity, anchor).apply {
            menu.add("Користувач: ${hub.user}").setOnMenuItemClickListener { editUser(); true }
            if (!hub.demo) menu.add("Стан сервера").setOnMenuItemClickListener { activity.show(ServerScreen(activity)); true }
            menu.add(if (hub.demo) "Підключити комп'ютер" else "Інший комп'ютер").setOnMenuItemClickListener {
                hub.disconnect()
                activity.show(ConnectScreen(activity))
                true
            }
        }.show()
    }

    private fun editUser() {
        val input = activity.field("default", hub.user)
        activity.dialog("Користувач", activity.column {
            put(context.label("Пам'ять Kerno спільна для всіх програм з тим самим ім'ям користувача. Латинські літери, цифри, - та _.", 14, R.color.muted))
            put(input, top = 12)
        }, "Зберегти") { hub.user = input.text.toString() }
    }
}

fun renameChat(activity: MainActivity, chat: Chat, done: () -> Unit) {
    val input = activity.field("Назва", chat.title)
    activity.dialog("Перейменувати чат", input, "Зберегти") {
        chat.title = input.text.toString().trim().ifEmpty { chat.title }
        activity.hub.save()
        done()
    }
}

fun deleteChat(activity: MainActivity, chat: Chat, done: () -> Unit) {
    activity.dialog("Видалити «${chat.title}»?", activity.label("Чат зникне з телефона, а завдання агента в ньому зупиниться. Пам'ять Kerno на комп'ютері лишиться.", 15, R.color.muted), "Видалити") {
        activity.hub.delete(chat)
        done()
    }
}
