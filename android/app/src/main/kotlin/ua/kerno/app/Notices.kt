package ua.kerno.app

import android.app.Notification
import android.app.NotificationChannel
import android.app.NotificationManager
import android.app.PendingIntent
import android.content.Context
import android.content.Intent

/** Що показати про завершений запит, поки додаток згорнуто. */
data class Notice(val title: String, val text: String)

/** null — сповіщати нема про що: роботу зупинив користувач. */
fun notice(message: Message): Notice? {
    val pending = message.pending
    val text = plain(message.text)
    return when {
        pending != null -> Notice("Kerno просить дозволу", pending.optString("description").trim())
        message.detached -> Notice("Немає зв'язку з комп'ютером", "Відкрийте чат, щоб приєднатися знову")
        message.error == "Зупинено" || message.status == "Stopped" -> null
        message.error != null -> Notice("Не вдалося отримати відповідь", message.error.orEmpty())
        message.agent && message.status != "Answered" ->
            Notice("Агент зупинився", text.ifEmpty { MessageView.STATUS[message.status].orEmpty() })
        message.agent -> Notice("Агент завершив роботу", text)
        else -> Notice("Відповідь готова", text)
    }
}

/** Початок відповіді без позначок Markdown. */
fun plain(markdown: String): String = markdown.lineSequence()
    .filterNot { it.trimStart().startsWith("```") }
    .map { it.replace(Regex("^\\s*#{1,6}\\s+"), "").replace("**", "").replace("`", "").trimEnd() }
    .filter { it.isNotBlank() }
    .joinToString("\n").trim()
    .let { if (it.length > 400) it.take(400).trimEnd() + "…" else it }

class Notices(private val context: Context) {
    private val manager = context.getSystemService(NotificationManager::class.java)

    init {
        manager.createNotificationChannel(NotificationChannel(READY, "Готові відповіді", NotificationManager.IMPORTANCE_HIGH).apply {
            description = "Відповідь готова або агент просить дозволу, а додаток згорнуто"
        })
        manager.createNotificationChannel(NotificationChannel(WORKING, "Очікування відповіді", NotificationManager.IMPORTANCE_LOW).apply {
            description = "Видно, поки Kerno працює над відповіддю"
            setShowBadge(false)
        })
    }

    val allowed get() = manager.areNotificationsEnabled()

    fun show(chat: Chat, notice: Notice) = manager.notify(chat.id, REPLY, builder(READY, notice.title, chat)
        .setContentText(notice.text)
        .setSubText(chat.title)
        .setStyle(Notification.BigTextStyle().bigText(notice.text))
        .setAutoCancel(true)
        // На заблокованому екрані з прихованим вмістом видно лише сам факт.
        .setPublicVersion(builder(READY, notice.title, chat).build())
        .build())

    fun hide(chat: Chat) = manager.cancel(chat.id, REPLY)

    /** Постійне сповіщення [ReplyService]. */
    fun working(chats: List<Chat>): Notification =
        builder(WORKING, if (chats.size > 1) "Kerno працює в чатах: ${chats.size}" else "Kerno працює над відповіддю", chats.singleOrNull())
            .setContentText(chats.joinToString { it.title })
            .setOngoing(true)
            .setPublicVersion(builder(WORKING, "Kerno працює над відповіддю", null).build())
            .build()

    private fun builder(channel: String, title: String, chat: Chat?): Notification.Builder {
        val intent = Intent(context, MainActivity::class.java).putExtra(MainActivity.CHAT, chat?.id)
        return Notification.Builder(context, channel)
            .setSmallIcon(R.drawable.ic_notice)
            .setColor(context.getColor(R.color.accent))
            .setContentTitle(title)
            .setContentIntent(PendingIntent.getActivity(
                context, chat?.id.hashCode(), intent, PendingIntent.FLAG_UPDATE_CURRENT or PendingIntent.FLAG_IMMUTABLE,
            ))
    }

    companion object {
        private const val READY = "ready"
        private const val WORKING = "working"
        private const val REPLY = 2
    }
}
