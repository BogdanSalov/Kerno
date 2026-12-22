package ua.kerno.app

import android.content.ContentResolver
import android.content.Intent
import android.net.Uri

/** Те, чим поділилися з іншого додатка. */
class Shared(val text: String, val files: List<Uri>)

/** null, якщо додаток відкрили не через «Поділитися» або ділитися нічим. */
fun shared(intent: Intent): Shared? {
    if (intent.action != Intent.ACTION_SEND && intent.action != Intent.ACTION_SEND_MULTIPLE) return null
    // З «Останніх» система відкриває додаток із тим самим наміром, а його вже оброблено.
    if (intent.flags and Intent.FLAG_ACTIVITY_LAUNCHED_FROM_HISTORY != 0) return null
    // Вміст наміру складає чужий додаток, тож він може й не читатися.
    return runCatching {
        @Suppress("DEPRECATION")
        val streams = when (val extra = intent.extras?.get(Intent.EXTRA_STREAM)) {
            is List<*> -> extra.filterIsInstance<Uri>()
            is Uri -> listOf(extra)
            else -> emptyList()
        }
        // file:// міг би вказати на власні файли Kerno: чати й коди доступу.
        val files = streams.filter { it.scheme == ContentResolver.SCHEME_CONTENT }
        val text = sharedText(
            intent.getCharSequenceExtra(Intent.EXTRA_SUBJECT)?.toString().orEmpty(),
            intent.getCharSequenceExtra(Intent.EXTRA_TEXT)?.toString().orEmpty(),
        )
        Shared(text, files)
    }.getOrNull()?.takeIf { it.text.isNotEmpty() || it.files.isNotEmpty() }
}

/** Браузер передає назву сторінки темою, а посилання текстом: потрібні обидва. */
fun sharedText(subject: String, text: String): String {
    val title = subject.trim()
    val body = text.trim()
    return if (body.isEmpty() || title.isEmpty() || title in body) body else "$title\n$body"
}

/** Назва файлу для тексту, задовгого для повідомлення. Сервер приймає до 200 байтів. */
fun textFileName(text: String): String {
    val line = text.trim().lineSequence().first()
        .map { if (it.isLetterOrDigit() || it in " -_,") it else ' ' }.joinToString("")
        .replace(Regex(" +"), " ").trim().take(40).trim()
    return line.ifEmpty { "Текст" } + ".txt"
}
