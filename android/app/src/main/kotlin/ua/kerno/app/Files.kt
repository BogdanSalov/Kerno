package ua.kerno.app

import android.content.ContentResolver
import android.net.Uri
import android.provider.OpenableColumns
import android.text.TextUtils
import android.view.View
import android.widget.ScrollView
import java.io.InputStream
import java.util.Locale

/** Файл, який надсилається на комп'ютер, або підсумок надсилання. Змінює його лише головний потік. */
class Upload(val call: Call = Call()) {
    var text = "Готую файл…"
    var running = true
    var error = false
}

/** Вибраний на телефоні файл; розмір знають не всі програми, що віддають файли. */
class Picked(val name: String, val size: Long?, val open: () -> InputStream)

/** Викликати не з головного потоку: файл може лежати в хмарі. */
fun picked(resolver: ContentResolver, uri: Uri): Picked {
    var name: String? = null
    var size: Long? = null
    runCatching {
        resolver.query(uri, arrayOf(OpenableColumns.DISPLAY_NAME, OpenableColumns.SIZE), null, null, null)?.use { c ->
            if (c.moveToFirst()) {
                name = c.getString(0)
                if (!c.isNull(1)) size = c.getLong(1)
            }
        }
    }
    return Picked(name?.ifBlank { null } ?: uri.lastPathSegment?.substringAfterLast('/') ?: "файл", size) {
        resolver.openInputStream(uri) ?: throw ServerError("Файл не відкривається")
    }
}

fun fileSize(bytes: Long): String = when {
    bytes < 1024 -> "$bytes Б"
    bytes < 1024 * 1024 -> "${bytes / 1024} КБ"
    else -> String.format(Locale.forLanguageTag("uk"), "%.1f МБ", bytes / 1024.0 / 1024.0)
}

/** Перелік файлів, які вже є в Kerno, з видаленням. */
fun showFiles(activity: MainActivity) {
    val hub = activity.hub
    val list = activity.column()
    val load = {
        hub.files { result ->
            list.removeAllViews()
            result.onFailure { list.put(activity.label(it.message.orEmpty(), 15, R.color.error)) }
            result.onSuccess { files ->
                if (files.isEmpty()) list.put(activity.label("Файлів ще немає. Додайте їх скріпкою біля поля вводу.", 15, R.color.muted))
                for (file in files) list.put(row(activity, file.optString("name"), file.optLong("size")) { removed ->
                    list.removeView(removed)
                    if (list.childCount == 0) list.put(activity.label("Файлів більше немає.", 15, R.color.muted))
                }, top = 4)
            }
        }
    }
    list.put(activity.label("Завантажую список…", 15, R.color.muted))
    android.app.AlertDialog.Builder(activity).setTitle("Файли в Kerno")
        .setView(ScrollView(activity).apply {
            setPadding(context.dp(24), context.dp(12), context.dp(12), 0)
            addView(list)
        })
        .setPositiveButton("Додати") { _, _ -> activity.pickFiles() }
        .setNegativeButton("Закрити", null)
        .show()
    load()
}

private fun row(activity: MainActivity, name: String, size: Long, removed: (View) -> Unit): View {
    lateinit var view: View
    view = activity.row {
        put(context.column {
            put(context.label(name, 15).apply {
                maxLines = 2
                ellipsize = TextUtils.TruncateAt.MIDDLE
            })
            put(context.label(fileSize(size), 13, R.color.muted))
        }, 0, weight = 1f)
        put(context.closeButton("Прибрати $name") {
            activity.dialog("Прибрати «$name»?", activity.label("Зникне лише копія на комп'ютері з Kerno. Файл на телефоні лишиться.", 15, R.color.muted), "Прибрати") {
                activity.hub.removeFile(name) { result ->
                    result.onSuccess { removed(view) }.onFailure { activity.toast(it.message.orEmpty()) }
                }
            }
        }, WRAP)
    }
    return view
}

fun android.content.Context.closeButton(description: String, click: () -> Unit) = label("✕", 16, R.color.muted).apply {
    gravity = android.view.Gravity.CENTER
    minWidth = dp(48)
    minHeight = dp(48)
    contentDescription = description
    background = pressable(shape(R.color.bg, 24).apply { alpha = 0 }, 24)
    setOnClickListener { click() }
    asButton()
}
